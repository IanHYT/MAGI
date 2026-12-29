"""Worktree manager + orchestrator loop against a throwaway git repo, with a fake agent instead of a real one.
Run: .venv\\Scripts\\python scripts\\test_mvp_flow.py
"""
import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from orchestrator.orchestrator import Orchestrator  # noqa: E402
from runners.base import RunResult, Runner  # noqa: E402
from worktree.manager import WorktreeManager  # noqa: E402


def git(repo, *a):
    return subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, text=True).stdout


async def test_worktrees(repo):
    wm = WorktreeManager(repo)
    a, b = await wm.create("claude", 1), await wm.create("antigravity", 2)
    (a.path / "a.txt").write_text("from claude"); git(a.path, "add", "-A"); git(a.path, "commit", "-m", "a")
    (b.path / "b.txt").write_text("from agy"); git(b.path, "add", "-A"); git(b.path, "commit", "-m", "b")
    assert not (repo / "a.txt").exists(), "worktree leaked into main checkout"
    assert {w.branch for w in await wm.list()} == {"agent/claude-1", "agent/antigravity-2"}
    stat, _ = await wm.diff("agent/claude-1")
    assert "a.txt" in stat and "b.txt" not in stat
    assert (await wm.merge("agent/claude-1"))[0] and (repo / "a.txt").exists()
    # conflict: both branches change README differently
    (a.path / "README.md").write_text("claude"); git(a.path, "commit", "-am", "x")
    (b.path / "README.md").write_text("agy"); git(b.path, "commit", "-am", "y")
    assert (await wm.merge("agent/claude-1"))[0]
    ok, _ = await wm.merge("agent/antigravity-2")
    assert not ok and git(repo, "status", "--porcelain").strip() == "", "failed merge left repo dirty"
    await wm.remove("claude", 1, delete_branch=True); await wm.remove("antigravity", 2, delete_branch=True)
    assert await wm.list() == []
    (wm.root / "orphan").mkdir(); assert len(await wm.prune_stale()) == 1
    print("worktree manager ok")


class FakeAgent(Runner):
    """Acts like Claude would: claims nothing, asks for approval once, then finishes."""
    name = "claude"

    def __init__(self, orch):
        self.orch, self.calls = orch, 0

    async def run(self, prompt, cwd, mcp_config, on_event, resume=None, timeout=900):
        self.calls += 1
        s = self.orch.store
        tid = self.tid = int(prompt.split("#")[1].split(":")[0]) if self.calls == 1 else self.tid
        if self.calls == 1:
            await s.post_update(tid, "claude", "planning", "plan")
            await s.request_input(tid, "claude", "approve plan?")
            return RunResult(ok=True, session_id="sess-1")
        assert resume == "sess-1" and "approve" in prompt, (resume, prompt)
        assert "approve" in (await s.read_messages("claude"))[0]["body"]
        (cwd / "feature.py").write_text("print('hi')\n"); git(cwd, "add", "-A"); git(cwd, "commit", "-m", "feat")
        await s.mark_done(tid, "claude", f"agent/claude-{tid}", "added feature.py")
        return RunResult(ok=True, session_id="sess-1")


async def test_orchestrator(repo, tmp):
    answers = iter(["approve: looks good", "y"])
    log = []

    async def ask(p):
        log.append(p); return next(answers)

    orch = Orchestrator(repo, tmp / "h.db", {}, lambda lvl, m: log.append(m), ask)
    orch.runners["claude"] = FakeAgent(orch)
    await orch.start()
    t = (await orch.store.create_task("add feature", "make feature.py"))["task"]
    done = await orch.run_task(t["id"], "claude")
    assert done["status"] == "done"
    assert (repo / "feature.py").exists(), "approved merge did not land on main"
    assert await orch.wt.list() == [], "worktree not cleaned after merge"
    print("orchestrator flow ok (gate -> decide -> resume -> done -> approved merge)")


async def main():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        repo = d / "repo"; repo.mkdir()
        git(repo, "init", "-b", "main"); git(repo, "config", "user.email", "t@t"); git(repo, "config", "user.name", "t")
        (repo / "README.md").write_text("base"); git(repo, "add", "-A"); git(repo, "commit", "-m", "init")
        await test_worktrees(repo)
        git(repo, "reset", "--hard", "main")
        await test_orchestrator(repo, d)
    print("MVP FLOW TEST PASSED")


asyncio.run(main())
