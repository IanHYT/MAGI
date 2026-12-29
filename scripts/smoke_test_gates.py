"""Gates, failures, delegation tree and guardrails, tested against the Store directly.
Run: .venv\\Scripts\\python scripts\\smoke_test_gates.py
"""
import asyncio
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mcp_server import db  # noqa: E402


async def main():
    db.MAX_TURNS, db.MAX_PING_PONG, db.MAX_DEPTH, db.MAX_CHILDREN = 2, 2, 2, 2
    with tempfile.TemporaryDirectory() as d:
        s = db.Store(os.path.join(d, "t.db"))
        await s.init()

        # --- delegation tree + caps
        root = (await s.create_task("big goal"))["task"]
        kids = [(await s.create_task(f"sub{i}", parent_id=root["id"]))["task"] for i in range(2)]
        assert not (await s.create_task("sub3", parent_id=root["id"]))["ok"], "child cap not enforced"
        g1 = (await s.create_task("grandchild", parent_id=kids[0]["id"]))["task"]
        assert g1["depth"] == 2
        assert not (await s.create_task("too deep", parent_id=g1["id"]))["ok"], "depth cap not enforced"
        print("tree + caps ok")

        # --- needs_input gate
        await s.claim_task(root["id"], "claude")
        r = await s.request_input(root["id"], "claude", "approve plan?")
        assert r["ok"]
        assert not (await s.post_update(root["id"], "claude", "sneaky"))["ok"], "agent kept working while gated"
        assert not (await s.decide(root["id"], "retry"))["ok"], "wrong decision accepted"
        assert (await s.decide(root["id"], "approve", "go ahead"))["task"]["status"] == "in_progress"
        msgs = await s.read_messages("claude")
        assert len(msgs) == 1 and msgs[0]["from_agent"] == "user" and "approve" in msgs[0]["body"], msgs
        print("needs_input gate ok")

        # --- turn cap -> blocked -> retry resets budget
        assert (await s.post_update(root["id"], "claude", "a", "plan"))["ok"]
        assert (await s.post_update(root["id"], "claude", "b", "code"))["ok"]
        capped = await s.post_update(root["id"], "claude", "c")
        assert not capped["ok"] and (await s.list_tasks("blocked"))[0]["id"] == root["id"]
        assert (await s.decide(root["id"], "retry"))["task"]["status"] == "in_progress"
        assert (await s.post_update(root["id"], "claude", "again"))["ok"], "retry did not reset turns"
        print("turn cap + retry ok")

        # --- agent-reported failure, user aborts
        await s.claim_task(kids[1]["id"], "antigravity")
        assert (await s.block_task(kids[1]["id"], "antigravity", "tests failed"))["ok"]
        assert (await s.decide(kids[1]["id"], "abort"))["task"]["status"] == "cancelled"
        print("block + abort ok")

        # --- parent cannot finish with live children
        assert not (await s.mark_done(root["id"], "claude", "agent/claude-1", "x"))["ok"]
        await s.claim_task(kids[0]["id"], "claude")
        await s.claim_task(g1["id"], "local")
        assert (await s.mark_done(g1["id"], "local", "b", "x"))["ok"]
        assert (await s.mark_done(kids[0]["id"], "claude", "b", "x"))["ok"]
        assert (await s.mark_done(root["id"], "claude", "agent/claude-1", "x"))["ok"]
        print("parent/child completion ok")

        # --- ping-pong cap (agent <-> agent only)
        t = (await s.create_task("pp"))["task"]
        await s.claim_task(t["id"], "a")
        results = []
        for i in range(6):
            results.append((await s.send_message("a", "b", f"q{i}", t["id"]))["ok"])
            results.append((await s.send_message("b", "a", f"r{i}", t["id"]))["ok"])
        assert False in results, "ping-pong cap never triggered"
        assert (await s.send_message("user", "a", "still allowed", t["id"]))["ok"], "user blocked by ping-pong cap"
        print("ping-pong cap ok")
    print("GATES TEST PASSED")


asyncio.run(main())
