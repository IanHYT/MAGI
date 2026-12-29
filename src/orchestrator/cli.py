"""harness CLI. Usage (repo = cwd by default):
  harness add "title" -d "description"
  harness list
  harness run <task_id> --agent claude [--timeout 900] [--test-cmd "pytest -q"]
  harness decide <task_id> <decision> [note]
  harness cleanup
  harness power [normal|low_power]
  harness failover [on|off]
  harness backup-status
  harness plan "<goal>"
"""
from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from mcp_server.db import Store
from runners.antigravity import AntigravityRunner
from runners.backup_power import BackupPowerRouter, load_providers
from runners.claude import ClaudeRunner

from .orchestrator import Orchestrator

console = Console()
STYLES = {"info": "cyan", "warn": "yellow", "err": "bold red", "agent": "green"}


def say(level: str, msg: str) -> None:
    console.print(f"[dim]{time.strftime('%H:%M:%S')}[/dim] [{STYLES.get(level, 'white')}]{escape(msg)}[/]", highlight=False)


async def ask(prompt: str) -> str:
    try:
        return (await asyncio.get_running_loop().run_in_executor(None, input, prompt)).lstrip("\ufeff")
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
    elif args.cmd == "power":
        if args.mode:
            mode = await store.set_power_mode(args.mode)
            level = "warn" if mode == "low_power" else "info"
            say(level, f"power mode set to {mode}")
        else:
            mode = await store.get_power_mode()
            say("warn" if mode == "low_power" else "info", f"power mode: {mode}")
    elif args.cmd == "failover":
        if args.state == "on":
            await store.set_power_mode("low_power")
            say("warn", "ROUTING TO BACKUP POWER — paid runners (claude, antigravity) locked")
        else:
            await store.set_power_mode("normal")
            say("info", "PRIMARY POWER RESTORED — claude and antigravity unlocked")
    elif args.cmd == "backup-status":
        router = BackupPowerRouter(load_providers(repo))
        t = Table("provider", "model", "env var", "status")
        for p, configured, cd in router.available():
            if not p.api_key_env:
                status = "local"
            elif not configured:
                status = "missing key"
            elif cd > 0:
                status = f"cooldown ({cd:.0f}s)"
            else:
                status = "ready"
            t.add_row(p.name, p.model, p.api_key_env or "(local)", status)
        console.print(t)
    elif args.cmd == "plan":
        router = BackupPowerRouter(load_providers(repo))
        provider_name, subtasks = await router.decompose(args.goal)
        parent = (await store.create_task(args.goal, f"Decomposed by backup power ({provider_name})"))["task"]
        say("info", f"created parent task #{parent['id']} via {provider_name}: {args.goal}")
        t = Table("id", "parent", "title", "description")
        for sub in subtasks:
            child = (await store.create_task(sub["title"], sub["description"], parent_id=parent["id"]))["task"]
            t.add_row(str(child["id"]), str(parent["id"]), child["title"], child["description"])
        console.print(t)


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
    pw = sub.add_parser("power"); pw.add_argument("mode", nargs="?", choices=["normal", "low_power"])
    fo = sub.add_parser("failover"); fo.add_argument("state", nargs="?", default="on", choices=["on", "off"])
    sub.add_parser("backup-status")
    pl = sub.add_parser("plan"); pl.add_argument("goal")
    asyncio.run(amain(p.parse_args()))


if __name__ == "__main__":
    main()
