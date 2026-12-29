"""FastMCP server exposing the shared coordination tools. Run: python -m mcp_server.server [--http PORT]"""
from __future__ import annotations

import os
import sys

from fastmcp import FastMCP

from .db import Store

DB_PATH = os.environ.get("HARNESS_DB", "harness.db")


def build_server(db_path: str = DB_PATH) -> FastMCP:
    store = Store(db_path)
    mcp = FastMCP("harness")
    inited = False

    async def ready() -> Store:
        nonlocal inited
        if not inited:
            await store.init()
            inited = True
        return store

    @mcp.tool
    async def create_task(title: str, description: str = "", parent_id: int | None = None) -> dict:
        """Add a new open task. Pass parent_id to make it a subtask (depth and fan-out are capped)."""
        return await (await ready()).create_task(title, description, parent_id)

    @mcp.tool
    async def list_tasks(status: str | None = None, parent_id: int | None = None) -> list[dict]:
        """List tasks; filter by status (open, in_progress, needs_input, blocked, done, cancelled) or parent_id."""
        return await (await ready()).list_tasks(status, parent_id)

    @mcp.tool
    async def claim_task(task_id: int, agent_id: str) -> dict:
        """Atomically claim an open task. Returns ok=false if someone else already has it."""
        return await (await ready()).claim_task(task_id, agent_id)

    @mcp.tool
    async def post_update(task_id: int, agent_id: str, summary: str, stage: str | None = None) -> dict:
        """Log progress on a task you own. stage is e.g. plan, code, test, review. Each call uses one turn."""
        return await (await ready()).post_update(task_id, agent_id, summary, stage)

    @mcp.tool
    async def request_input(task_id: int, agent_id: str, question: str, options: list[str] | None = None) -> dict:
        """Pause and ask the human a question or for approval. Stop working after calling this."""
        return await (await ready()).request_input(task_id, agent_id, question, options)

    @mcp.tool
    async def block_task(task_id: int, agent_id: str, reason: str) -> dict:
        """Mark your task blocked (failure you cannot fix). The human decides retry, skip or abort."""
        return await (await ready()).block_task(task_id, agent_id, reason)

    @mcp.tool
    async def send_message(from_agent: str, to_agent: str, message: str, task_id: int | None = None) -> dict:
        """Send a handoff or review request to another agent."""
        return await (await ready()).send_message(from_agent, to_agent, message, task_id)

    @mcp.tool
    async def read_messages(agent_id: str) -> list[dict]:
        """Fetch (and mark read) all unread messages addressed to agent_id."""
        return await (await ready()).read_messages(agent_id)

    @mcp.tool
    async def mark_done(task_id: int, agent_id: str, branch_name: str, summary: str) -> dict:
        """Mark your claimed task complete and flag its branch for review/merge."""
        return await (await ready()).mark_done(task_id, agent_id, branch_name, summary)

    return mcp


def main() -> None:
    server = build_server()
    if len(sys.argv) > 2 and sys.argv[1] == "--http":
        server.run(transport="http", host="127.0.0.1", port=int(sys.argv[2]))
    else:
        server.run()  # stdio


if __name__ == "__main__":
    main()
