"""Two simulated agents race to claim tasks and exchange messages through the MCP server.
Run: .venv\\Scripts\\python scripts\\smoke_test.py
"""
import asyncio
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fastmcp import Client  # noqa: E402

from mcp_server.server import build_server  # noqa: E402


async def call(client, tool, **args):
    return (await client.call_tool(tool, args)).data


async def agent(server, name, other, log):
    async with Client(server) as c:
        won = []
        for task in await call(c, "list_tasks", status="open"):
            r = await call(c, "claim_task", task_id=task["id"], agent_id=name)
            if r["ok"]:
                won.append(task["id"])
                await call(c, "post_update", task_id=task["id"], agent_id=name, summary=f"{name} started")
        log[name] = won
        await call(c, "send_message", from_agent=name, to_agent=other, message=f"hi from {name}, I own {won}")
        return won


async def main():
    with tempfile.TemporaryDirectory() as d:
        server = build_server(os.path.join(d, "t.db"))
        async with Client(server) as admin:
            for t in ("refactor parser", "write docs", "fix bug"):
                await call(admin, "create_task", title=t)

        log = {}
        await asyncio.gather(agent(server, "claude", "antigravity", log),
                             agent(server, "antigravity", "claude", log))
        a, b = set(log["claude"]), set(log["antigravity"])
        assert not (a & b), f"DOUBLE CLAIM: {a & b}"
        assert a | b == {1, 2, 3}, f"unclaimed tasks: {a | b}"
        print("claims ok:", log)

        async with Client(server) as c:
            for me, other in (("claude", "antigravity"), ("antigravity", "claude")):
                msgs = await call(c, "read_messages", agent_id=me)
                assert len(msgs) == 1 and msgs[0]["from_agent"] == other, msgs
                assert await call(c, "read_messages", agent_id=me) == [], "messages not marked read"
            print("messaging ok")

            tid = log["claude"][0]
            bad = await call(c, "mark_done", task_id=tid, agent_id="antigravity", branch_name="x", summary="x")
            assert not bad["ok"], "non-owner finished task"
            good = await call(c, "mark_done", task_id=tid, agent_id="claude",
                              branch_name=f"agent/claude-{tid}", summary="done")
            assert good["ok"] and good["task"]["status"] == "done"
            dup = await call(c, "claim_task", task_id=tid, agent_id="antigravity")
            assert not dup["ok"]
            print("mark_done ok")
    print("SMOKE TEST PASSED")


asyncio.run(main())
