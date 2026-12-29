"""Antigravity CLI runner. UNTESTED: `agy` is not installed on this machine yet.
Flags come from the public docs: `agy -p`, `--output-format`, `--print-timeout`; MCP via <workspace>/.agents/mcp_config.json.
Verify with `agy --help` and adjust build_cmd/event parsing once it is installed.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .base import OnEvent, RunResult, Runner, parse_json_line, stream_process


class AntigravityRunner(Runner):
    name = "antigravity"

    def __init__(self):
        self.exe = shutil.which("agy") or "agy"

    def available(self) -> bool:
        return shutil.which("agy") is not None

    async def run(self, prompt, cwd, mcp_config: Path, on_event: OnEvent, resume=None, timeout=900) -> RunResult:
        # Workspace-level MCP config: written into the agent's own worktree (see .agents/ in .gitignore).
        target = cwd / ".agents" / "mcp_config.json"
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps(json.loads(Path(mcp_config).read_text())))
        cmd = [self.exe, "-p", prompt, "--output-format", "stream-json", "--print-timeout", f"{int(timeout)}s"]
        res = RunResult()
        lines: list[str] = []

        def on_line(line: str) -> None:
            lines.append(line)
            ev = parse_json_line(line) or {"type": "text", "text": line}
            res.events.append(ev)
            on_event(ev)

        res.returncode, res.timed_out, res.stderr = await stream_process(cmd, cwd, None, timeout, on_line)
        res.ok = res.returncode == 0 and not res.timed_out
        res.text = "\n".join(lines[-20:])
        return res
