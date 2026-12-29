"""Claude Code in headless mode: `claude -p --output-format stream-json`, prompt on stdin."""
from __future__ import annotations

import shutil
from pathlib import Path

from .base import OnEvent, RunResult, Runner, parse_json_line, stream_process

# Whitelist instead of bypassing permissions: edits + git/test shells + our harness MCP tools only.
DEFAULT_ALLOWED = ["Read", "Edit", "Write", "Glob", "Grep", "Bash(git:*)", "Bash(python:*)", "Bash(py:*)", "Bash(pytest:*)", "mcp__harness"]


class ClaudeRunner(Runner):
    name = "claude"

    def __init__(self, model: str | None = None, max_turns: int = 30, allowed_tools: list[str] | None = None):
        self.exe = shutil.which("claude") or "claude"
        self.model, self.max_turns = model, max_turns
        self.allowed = allowed_tools or DEFAULT_ALLOWED

    def build_cmd(self, mcp_config: Path, resume: str | None) -> list[str]:
        cmd = [self.exe, "-p", "--output-format", "stream-json", "--verbose",
               "--mcp-config", str(mcp_config), "--strict-mcp-config",
               "--permission-mode", "acceptEdits",
               "--allowedTools", ",".join(self.allowed),
               "--max-turns", str(self.max_turns)]
        if self.model:
            cmd += ["--model", self.model]
        if resume:
            cmd += ["--resume", resume]
        return cmd

    async def run(self, prompt, cwd, mcp_config, on_event: OnEvent, resume=None, timeout=900) -> RunResult:
        res = RunResult()

        def on_line(line: str) -> None:
            ev = parse_json_line(line)
            if not ev:
                return
            res.events.append(ev)
            on_event(ev)
            if ev.get("session_id"):
                res.session_id = ev["session_id"]
            if ev.get("type") == "result":
                res.ok = not ev.get("is_error", False)
                res.num_turns, res.cost_usd, res.text = ev.get("num_turns"), ev.get("total_cost_usd"), ev.get("result", "")

        res.returncode, res.timed_out, res.stderr = await stream_process(
            self.build_cmd(mcp_config, resume), cwd, prompt, timeout, on_line)
        if res.timed_out:
            res.ok = False
        return res


def describe(ev: dict) -> str | None:
    """One human-readable line for an event, or None to skip it."""
    t = ev.get("type")
    if t == "assistant":
        parts = []
        for b in ev.get("message", {}).get("content", []):
            if b.get("type") == "text" and b["text"].strip():
                parts.append(b["text"].strip().replace("\n", " ")[:200])
            elif b.get("type") == "tool_use":
                arg = next(iter(b.get("input", {}).values()), "")
                parts.append(f"[{b['name']}] {str(arg)[:100]}")
        return " | ".join(parts) or None
    if t == "result":
        return f"finished: turns={ev.get('num_turns')} cost=${ev.get('total_cost_usd')} error={ev.get('is_error')}"
    return None
