"""Backup power failover router, decompose(), and low_power lockdown tests.
Run: .venv\\Scripts\\python scripts\\test_backup_power.py
"""
import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import httpx2 as httpx
from openai import RateLimitError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from orchestrator.orchestrator import Orchestrator  # noqa: E402
from runners.backup_power import BackupPowerRouter, Provider  # noqa: E402
from runners.base import RunResult, Runner  # noqa: E402


class FakeCompletions:
    def __init__(self, fn):
        self._fn = fn

    async def create(self, **kwargs):
        return await self._fn(**kwargs)


class FakeClient:
    def __init__(self, fn):
        self.chat = SimpleNamespace(completions=FakeCompletions(fn))

    async def close(self):
        pass


def make_429(retry_after="30"):
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    resp = httpx.Response(429, headers={"retry-after": retry_after}, request=req)
    return RateLimitError("rate limited", response=resp, body=None)


def make_reply(text: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


async def test_failover_and_cooldown():
    calls = []
    p1 = Provider("p1", "https://p1.invalid/v1", "", "m1")
    p2 = Provider("p2", "https://p2.invalid/v1", "", "m2")

    def factory(p, timeout):
        async def handler(**kwargs):
            calls.append(p.name)
            if p.name == "p1":
                raise make_429("45")
            return make_reply("from p2")
        return FakeClient(handler)

    router = BackupPowerRouter([p1, p2], client_factory=factory)
    who, text = await router.chat([{"role": "user", "content": "hi"}])
    assert who == "p2" and text == "from p2", (who, text)
    assert calls == ["p1", "p2"], calls
    avail = {p.name: cd for p, _, cd in router.available()}
    assert avail["p1"] > 0 and avail["p2"] == 0, avail

    # Second call should skip p1 while it is in cooldown.
    calls.clear()
    who2, _ = await router.chat([{"role": "user", "content": "hi again"}])
    assert who2 == "p2" and calls == ["p2"], (who2, calls)
    print("failover + cooldown ok")


async def test_decompose_and_summary():
    p = Provider("p", "https://p.invalid/v1", "", "m")
    payload = (
        "```json\n"
        '[{"title":"t1","description":"d1"},{"title":"t2","description":"d2"},'
        '{"title":"t3","description":"d3"},{"title":"t4","description":"d4"},'
        '{"title":"t5","description":"d5"},{"title":"t6","description":"d6"}]\n'
        "```"
    )

    def factory(provider, timeout):
        async def handler(**kwargs):
            return make_reply(payload if "JSON array" in kwargs["messages"][0]["content"] else "short diff summary")
        return FakeClient(handler)

    router = BackupPowerRouter([p], client_factory=factory)
    who, tasks = await router.decompose("build feature")
    assert who == "p" and len(tasks) == 5, (who, tasks)
    assert tasks[0] == {"title": "t1", "description": "d1"}

    who_s, summary = await router.summarize_diff("a.py | 2 ++\n", "+x=1")
    assert who_s == "p" and summary == "short diff summary"
    print("decompose + summarize ok")


class NoopRunner(Runner):
    name = "claude"

    def __init__(self, store):
        self.store = store

    async def run(self, prompt, cwd, mcp_config, on_event, resume=None, timeout=900):
        tid = int(prompt.split("#")[1].split(":")[0])
        await self.store.mark_done(tid, "claude", "", "done")
        return RunResult(ok=True)


async def test_low_power_lockdown():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        repo = d / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
        (repo / "README.md").write_text("base")
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

        async def ask(p):
            return "n"

        orch = Orchestrator(repo, d / "h.db", {}, lambda l, m: None, ask)
        orch.runners["claude"] = NoopRunner(orch.store)
        await orch.start()

        assert await orch.store.get_power_mode() == "normal"
        t = (await orch.store.create_task("test lock"))["task"]

        await orch.store.set_power_mode("low_power")
        assert await orch.store.get_power_mode() == "low_power"
        blocked = False
        try:
            await orch.run_task(t["id"], "claude")
        except RuntimeError as e:
            blocked = "LOW POWER MODE" in str(e)
        assert blocked, "claude was not blocked in low_power mode"
        assert (await orch.store.get_task(t["id"]))["status"] == "open", "task should stay open when locked"

        await orch.store.set_power_mode("normal")
        done = await orch.run_task(t["id"], "claude")
        assert done["status"] == "done"
        print("low_power lockdown + unlock ok")


class LimitRunner(Runner):
    name = "claude"

    def __init__(self):
        self.calls = 0

    async def run(self, prompt, cwd, mcp_config, on_event, resume=None, timeout=900):
        self.calls += 1
        return RunResult(ok=False, returncode=1, stderr="Error 429: rate limit exceeded")


async def test_auto_failover_on_limit():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        repo = d / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
        (repo / "README.md").write_text("base")
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

        logs = []

        async def ask(p):
            raise AssertionError(f"should not prompt user on auto-failover: {p}")

        orch = Orchestrator(repo, d / "h.db", {}, lambda l, m: logs.append((l, m)), ask)
        runner = LimitRunner()
        orch.runners["claude"] = runner
        await orch.start()

        t = (await orch.store.create_task("limit task"))["task"]
        done = await orch.run_task(t["id"], "claude")
        assert runner.calls == 1, f"expected 1 call (no retry), got {runner.calls}"
        assert await orch.store.get_power_mode() == "low_power"
        assert done["status"] == "blocked"
        assert any("ROUTING TO BACKUP POWER" in m for _, m in logs), logs
        print("auto-failover on limit ok")


async def main():
    await test_failover_and_cooldown()
    await test_decompose_and_summary()
    await test_low_power_lockdown()
    await test_auto_failover_on_limit()
    print("BACKUP POWER TEST PASSED")


asyncio.run(main())
