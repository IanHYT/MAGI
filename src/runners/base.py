"""Runner interface plus the subprocess plumbing shared by CLI-based runners."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

OnEvent = Callable[[dict], None]


@dataclass
class RunResult:
    ok: bool = False
    timed_out: bool = False
    session_id: str | None = None
    num_turns: int | None = None
    cost_usd: float | None = None
    text: str = ""
    returncode: int | None = None
    stderr: str = ""
    events: list[dict] = field(default_factory=list)


class Runner:
    name = "base"

    async def run(self, prompt: str, cwd: Path, mcp_config: Path, on_event: OnEvent,
                  resume: str | None = None, timeout: float = 900) -> RunResult:
        raise NotImplementedError


def mcp_servers_json(db_path: Path, src_dir: Path) -> dict:
    """MCP config that makes an agent spawn our server (stdio) against the shared SQLite file."""
    return {"mcpServers": {"harness": {
        "command": sys.executable,
        "args": ["-m", "mcp_server.server"],
        "env": {"HARNESS_DB": str(db_path), "PYTHONPATH": str(src_dir)},
    }}}


async def stream_process(cmd: list[str], cwd: Path, stdin_text: str | None, timeout: float,
                         on_line: Callable[[str], None]) -> tuple[int | None, bool, str]:
    """Run cmd, feed stdin_text, call on_line per stdout line. Kills the whole tree on timeout."""
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=str(cwd), env=os.environ.copy(),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        limit=16 * 1024 * 1024)
    if stdin_text is not None:
        proc.stdin.write(stdin_text.encode())
    proc.stdin.close()
    err_task = asyncio.create_task(proc.stderr.read())

    async def pump():
        async for raw in proc.stdout:
            on_line(raw.decode(errors="replace").rstrip("\r\n"))

    timed_out = False
    try:
        await asyncio.wait_for(pump(), timeout)
        await asyncio.wait_for(proc.wait(), 30)
    except asyncio.TimeoutError:
        timed_out = True
        await kill_tree(proc)
    return proc.returncode, timed_out, (await err_task).decode(errors="replace")


async def kill_tree(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), 5)
    except asyncio.TimeoutError:
        if sys.platform == "win32":
            killer = await asyncio.create_subprocess_exec(
                "taskkill", "/PID", str(proc.pid), "/T", "/F",
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            await killer.wait()
        else:
            proc.kill()
        await proc.wait()


def parse_json_line(line: str) -> dict | None:
    try:
        obj = json.loads(line)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None
