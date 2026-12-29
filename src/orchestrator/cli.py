"""harness CLI. Usage (repo = cwd by default):
  harness add "title" -d "description"
  harness list
  harness run <task_id> --agent claude [--timeout 900] [--test-cmd "pytest -q"]
  harness decide <task_id> <decision> [note]
  harness cleanup
"""
from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from mcp_server.db import Store
from runners.antigravity import AntigravityRunner
from runners.claude import ClaudeRunner

from .orchestrator import Orchestrator

console = Console()
STYLES = {"info": "cyan", "warn": "yellow", "err": "bold red", "agent": "green"}


def say(level: str, msg: str) -> None:
    console.print(f"[dim]{time.strftime('%H:%M:%S')}[/dim] [{STYLES.get(level, 'white')}]{msg}[/]", highlight=False)


async def ask(prompt: str) -> str:
    try:
        return await asyncio.get_running_loop().run_in_executor(None, input, prompt)
    except EOFError:  # no human attached: the safe answer to every gate is "abort"/"no"
        return "abort"


async def amain(args) -> None:
    repo = Path(args.repo).resolve()
    db_path = Path(args.db) if args.db else repo / ".harness" / "harness.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    runners = {"claude": ClaudeRunner(), "antigravity": AntigravityRunner()}
    orch = Orchestrator(repo, db_path, runners, say, ask, timeout=getattr(args, "timeout", 900),
                        test_cmd=getattr(args, "test_cmd", None))
    await orch.start()
    store = orch.store

    if args.cmd == "add":
        say("info", f"created task #{(await store.create_task(args.title, args.description))['task']['id']}")
    elif args.cmd == "list":
        t = Table("id", "parent", "status", "owner", "title")
        for x in await store.list_tasks():
            t.add_row(str(x["id"]), str(x["parent_id"] or ""), x["status"], x["owner_agent"] or "", x["title"])
        console.print(t)
    elif args.cmd == "run":
        if args.agent == "antigravity" and not runners["antigravity"].available():
            raise SystemExit("`agy` is not on PATH. Install the Antigravity CLI first.")
        await orch.run_task(args.task_id, args.agent)
    elif args.cmd == "decide":
        r = await store.decide(args.task_id, args.decision, args.note)
        say("info" if r["ok"] else "err", str(r.get("error") or f"task #{args.task_id} -> {r['task']['status']}"))
    elif args.cmd == "cleanup":
        for x in await store.list_tasks():
            if x["status"] in ("done", "cancelled") and x["owner_agent"]:
                await orch.wt.remove(x["owner_agent"], x["id"])
        say("info", "cleaned worktrees of finished tasks")


def main() -> None:
    p = argparse.ArgumentParser(prog="harness")
    p.add_argument("--repo", default=".")
    p.add_argument("--db")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add"); a.add_argument("title"); a.add_argument("-d", "--description", default="")
    sub.add_parser("list")
    r = sub.add_parser("run"); r.add_argument("task_id", type=int); r.add_argument("--agent", default="claude", choices=["claude", "antigravity"])
    r.add_argument("--timeout", type=float, default=900); r.add_argument("--test-cmd")
    d = sub.add_parser("decide"); d.add_argument("task_id", type=int); d.add_argument("decision"); d.add_argument("note", nargs="?")
    sub.add_parser("cleanup")
    asyncio.run(amain(p.parse_args()))


if __name__ == "__main__":
    main()
