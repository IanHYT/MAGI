"""Runs one task end to end: claim -> worktree -> agent -> (human decisions) -> review -> human-approved merge."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Awaitable, Callable

from mcp_server.db import MAX_TURNS, Store
from runners.base import RunResult, Runner, mcp_servers_json
from worktree.manager import WorktreeManager

LIMIT_MARKERS = ("rate limit", "rate_limit", "429", "quota", "usage limit", "limit reached", "overloaded")


def _hit_limit(res: RunResult) -> bool:
    haystack = (res.stderr + "\n" + res.text).lower()
    return any(marker in haystack for marker in LIMIT_MARKERS)

SRC_DIR = Path(__file__).resolve().parents[1]
MAX_ROUNDS = 5  # resume cycles per task (each follows a user decision), circuit breaker on top of MAX_TURNS

PROMPT = """You are agent "{agent}" working on task #{task_id}: {title}

{description}

Rules:
- Work ONLY inside the current directory (your private git worktree on branch {branch}). Never touch other paths.
- Use the `harness` MCP tools. Always pass task_id={task_id} and agent_id="{agent}".
- Call post_update(stage=...) when you start each stage (plan, code, test). You have at most {max_turns} updates.
- If you need approval or a decision from the human, call request_input and STOP.
- If something fails and you cannot fix it, call block_task and STOP.
- When finished: `git add -A && git commit -m "<message>"`, then call mark_done with branch_name="{branch}" and a short summary.
- If you get an error saying a cap was reached, stop immediately and wait for the user.
"""

Ask = Callable[[str], Awaitable[str]]
Say = Callable[[str, str], None]  # (level, message)


class Orchestrator:
    def __init__(self, repo: Path, db_path: Path, runners: dict[str, Runner], say: Say, ask: Ask,
                 timeout: float = 900, test_cmd: str | None = None):
        self.repo, self.db_path, self.runners = Path(repo).resolve(), Path(db_path), runners
        self.say, self.ask, self.timeout, self.test_cmd = say, ask, timeout, test_cmd
        self.store, self.wt = Store(str(db_path)), WorktreeManager(self.repo)

    async def start(self) -> None:
        await self.store.init()
        for p in await self.wt.prune_stale():
            self.say("warn", f"removed stale worktree dir {p}")

    async def run_task(self, task_id: int, agent: str) -> dict:
        if agent in ("claude", "antigravity") and await self.store.get_power_mode() == "low_power":
            raise RuntimeError(
                "LOW POWER MODE active: paid runners (claude, antigravity) are locked. "
                "Run 'harness power normal' to unlock."
            )
        runner = self.runners[agent]
        claimed = await self.store.claim_task(task_id, agent)
        if not claimed["ok"]:
            raise RuntimeError(claimed["error"])
        task = claimed["task"]
        wt = await self.wt.create(agent, task_id)
        self.say("info", f"task #{task_id} claimed by {agent}; worktree {wt.path} on {wt.branch}")
        cfg = self.repo / ".harness" / "mcp" / f"{agent}-{task_id}.json"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(json.dumps(mcp_servers_json(self.db_path.resolve(), SRC_DIR)))

        prompt = PROMPT.format(agent=agent, task_id=task_id, title=task["title"], branch=wt.branch,
                               description=task["description"], max_turns=MAX_TURNS)
        session = None
        for round_no in range(MAX_ROUNDS):
            res = await runner.run(prompt, wt.path, cfg, lambda ev: self._event(agent, runner, ev),
                                   resume=session, timeout=self.timeout)
            session = res.session_id or session
            task = await self.store.get_task(task_id)
            if not res.ok and _hit_limit(res):
                await self.store.set_power_mode("low_power")
                self.say("warn", f"ROUTING TO BACKUP POWER: {agent} hit quota/rate limit — switched to low_power mode")
                if task["status"] == "in_progress":
                    await self.store.block_task(task_id, agent, f"{agent} hit limit; routed to backup power")
                break
            if task["status"] == "in_progress":  # agent stopped without reporting: don't leave it dangling
                why = "timed out" if res.timed_out else f"exited without finishing (code {res.returncode}) {res.stderr[-300:]}"
                await self.store.block_task(task_id, agent, why)
                task = await self.store.get_task(task_id)
            if task["status"] in ("done", "cancelled"):
                break
            decision, note = await self._ask_decision(task)
            await self.store.decide(task_id, decision, note)
            task = await self.store.get_task(task_id)
            if task["status"] in ("done", "cancelled"):
                break
            prompt = f"The user decided: {decision}." + (f" Note: {note}" if note else "") + \
                     " Call read_messages for details, then continue the task."
        else:
            self.say("err", f"task #{task_id}: stopped after {MAX_ROUNDS} rounds (circuit breaker)")

        task = await self.store.get_task(task_id)
        if task["status"] == "done" and task["branch_name"]:
            await self._review_and_merge(task, agent)
        else:
            self.say("warn", f"task #{task_id} ended as {task['status']}; worktree kept at {wt.path}")
        return task

    def _event(self, agent: str, runner: Runner, ev: dict) -> None:
        describe = getattr(__import__(f"runners.{runner.name}", fromlist=["describe"]), "describe", None)
        line = describe(ev) if describe else None
        if line:
            self.say("agent", f"{agent}> {line}")

    async def _ask_decision(self, task: dict) -> tuple[str, str | None]:
        options = json.loads(task["pending_options"] or "[]")
        level = "warn" if task["status"] == "needs_input" else "err"
        self.say(level, f"task #{task['id']} is {task['status']}: {task['pending_question']}")
        while True:
            raw = (await self.ask(f"decision {options} [optional note after ':'] > ")).strip()
            decision, _, note = raw.partition(":")
            if decision.strip() in options:
                return decision.strip(), note.strip() or None
            self.say("warn", f"choose one of {options}")

    async def _review_and_merge(self, task: dict, agent: str) -> None:
        branch = task["branch_name"]
        stat, patch = await self.wt.diff(branch)
        self.say("info", f"review: {task['summary']}\n{stat or '(no changes)'}")
        if not patch.strip():
            self.say("warn", "branch has no changes; nothing to merge")
            return
        if self.test_cmd:
            wt = self.wt.root / self.wt.name(agent, task["id"])[0]
            proc = await asyncio.create_subprocess_shell(self.test_cmd, cwd=str(wt),
                                                         stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            out = (await proc.communicate())[0].decode(errors="replace")
            self.say("info" if proc.returncode == 0 else "err", f"tests ({self.test_cmd}) exit {proc.returncode}\n{out[-800:]}")
        if (await self.ask(f"merge {branch} into the current branch? [y/N] > ")).strip().lower() != "y":
            self.say("warn", f"not merged. Branch {branch} kept.")
            return
        ok, out = await self.wt.merge(branch)
        if ok:
            await self.wt.remove(agent, task["id"], delete_branch=True)
            self.say("info", f"merged and cleaned up {branch}")
        else:
            self.say("err", f"merge conflict, aborted cleanly. Branch kept.\n{out[-500:]}")
