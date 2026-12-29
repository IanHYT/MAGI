"""SQLite state store shared by all agents. Every write runs in one BEGIN IMMEDIATE transaction."""
from __future__ import annotations

import json
import os

import aiosqlite

MAX_TURNS = int(os.environ.get("HARNESS_MAX_TURNS", 10))
MAX_PING_PONG = int(os.environ.get("HARNESS_MAX_PING_PONG", 3))
MAX_DEPTH = int(os.environ.get("HARNESS_MAX_DEPTH", 3))
MAX_CHILDREN = int(os.environ.get("HARNESS_MAX_CHILDREN", 6))

USER = "user"
TERMINAL = ("done", "cancelled")

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  parent_id INTEGER REFERENCES tasks(id),
  depth INTEGER NOT NULL DEFAULT 0,
  title TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'open'
    CHECK (status IN ('open','in_progress','needs_input','blocked','done','cancelled')),
  owner_agent TEXT,
  branch_name TEXT,
  summary TEXT,
  pending_question TEXT,
  pending_options TEXT,
  decision TEXT,
  decision_note TEXT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE IF NOT EXISTS task_updates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER NOT NULL REFERENCES tasks(id),
  agent_id TEXT NOT NULL,
  stage TEXT,
  summary TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  from_agent TEXT NOT NULL,
  to_agent TEXT NOT NULL,
  task_id INTEGER,
  body TEXT NOT NULL,
  read_at TEXT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_messages_inbox ON messages(to_agent, read_at);
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER REFERENCES tasks(id),
  agent_id TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'running',
  turns INTEGER NOT NULL DEFAULT 0,
  ping_pongs INTEGER NOT NULL DEFAULT 0,
  started_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  ended_at TEXT
);
"""

NOW = "strftime('%Y-%m-%dT%H:%M:%fZ','now')"

# status -> {decision: new status}. Only the user (via Store.decide) can use these; agents cannot.
DECISIONS = {
    "needs_input": {"approve": "in_progress", "changes": "in_progress", "reject": "cancelled"},
    "blocked": {"retry": "in_progress", "skip": "done", "abort": "cancelled"},
}


class Store:
    def __init__(self, path: str):
        self.path = path

    async def init(self) -> None:
        async with self._conn() as db:
            await db.execute("PRAGMA journal_mode=WAL")
            await db.executescript(SCHEMA)
            await db.commit()

    def _conn(self) -> aiosqlite.Connection:
        # isolation_level=None -> we manage transactions explicitly.
        return aiosqlite.connect(self.path, isolation_level=None, timeout=30)

    async def _tx(self, fn):
        async with self._conn() as db:
            db.row_factory = aiosqlite.Row
            await db.execute("PRAGMA busy_timeout=30000")
            await db.execute("BEGIN IMMEDIATE")
            try:
                result = await fn(db)
                await db.execute("COMMIT")
                return result
            except BaseException:
                await db.execute("ROLLBACK")
                raise

    async def create_task(self, title: str, description: str = "", parent_id: int | None = None) -> dict:
        async def fn(db):
            depth = 0
            if parent_id is not None:
                parent = await _task(db, parent_id)
                if parent is None:
                    return {"ok": False, "error": "parent task not found"}
                depth = parent["depth"] + 1
                if depth > MAX_DEPTH:
                    return {"ok": False, "error": f"depth cap {MAX_DEPTH} reached; do this subtask yourself"}
                cur = await db.execute("SELECT COUNT(*) FROM tasks WHERE parent_id=?", (parent_id,))
                if (await cur.fetchone())[0] >= MAX_CHILDREN:
                    return {"ok": False, "error": f"child cap {MAX_CHILDREN} reached for task {parent_id}"}
            cur = await db.execute("INSERT INTO tasks(title, description, parent_id, depth) VALUES (?,?,?,?)",
                                   (title, description, parent_id, depth))
            return {"ok": True, "task": await _task(db, cur.lastrowid)}
        return await self._tx(fn)

    async def list_tasks(self, status: str | None = None, parent_id: int | None = None) -> list[dict]:
        async def fn(db):
            where, args = [], []
            if status:
                where.append("status=?"); args.append(status)
            if parent_id is not None:
                where.append("parent_id=?"); args.append(parent_id)
            q = "SELECT * FROM tasks" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY id"
            cur = await db.execute(q, args)
            return [dict(r) for r in await cur.fetchall()]
        return await self._tx(fn)

    async def get_task(self, task_id: int) -> dict | None:
        async def fn(db):
            return await _task(db, task_id)
        return await self._tx(fn)

    async def get_power_mode(self) -> str:
        async def fn(db):
            cur = await db.execute("SELECT value FROM meta WHERE key='power_mode'")
            row = await cur.fetchone()
            return row[0] if row else "normal"
        return await self._tx(fn)

    async def set_power_mode(self, mode: str) -> str:
        if mode not in ("normal", "low_power"):
            raise ValueError("power mode must be 'normal' or 'low_power'")
        async def fn(db):
            await db.execute(
                "INSERT INTO meta(key, value) VALUES ('power_mode', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (mode,),
            )
            return mode
        return await self._tx(fn)

    async def claim_task(self, task_id: int, agent_id: str) -> dict:
        async def fn(db):
            cur = await db.execute(
                f"UPDATE tasks SET status='in_progress', owner_agent=?, updated_at={NOW} "
                "WHERE id=? AND status='open'", (agent_id, task_id))
            task = await _task(db, task_id)
            if task is None:
                return {"ok": False, "error": "task not found"}
            if cur.rowcount == 0:
                return {"ok": False, "error": f"task is {task['status']}, owned by {task['owner_agent']}", "task": task}
            await db.execute("INSERT INTO agent_runs(task_id, agent_id) VALUES (?,?)", (task_id, agent_id))
            return {"ok": True, "task": task}
        return await self._tx(fn)

    async def post_update(self, task_id: int, agent_id: str, summary: str, stage: str | None = None) -> dict:
        async def fn(db):
            task = await _task(db, task_id)
            if task is None:
                return {"ok": False, "error": "task not found"}
            if task["status"] != "in_progress" or task["owner_agent"] != agent_id:
                return {"ok": False, "error": f"task is {task['status']}; only the owner can post while in_progress"}
            run = await _running_run(db, task_id, agent_id)
            if run and run["turns"] >= MAX_TURNS:
                await _set_blocked(db, task_id, f"turn cap {MAX_TURNS} reached")
                return {"ok": False, "error": f"turn cap {MAX_TURNS} reached; task blocked, wait for the user"}
            await db.execute("INSERT INTO task_updates(task_id, agent_id, stage, summary) VALUES (?,?,?,?)",
                             (task_id, agent_id, stage, summary))
            await db.execute(f"UPDATE tasks SET updated_at={NOW} WHERE id=?", (task_id,))
            await db.execute("UPDATE agent_runs SET turns=turns+1 WHERE id=?", (run["id"],)) if run else None
            return {"ok": True, "turns": (run["turns"] + 1) if run else None, "max_turns": MAX_TURNS}
        return await self._tx(fn)

    async def request_input(self, task_id: int, agent_id: str, question: str, options: list[str] | None = None) -> dict:
        """Agent asks the user something and pauses (task -> needs_input) until Store.decide is called."""
        async def fn(db):
            cur = await db.execute(
                f"UPDATE tasks SET status='needs_input', pending_question=?, pending_options=?, "
                f"decision=NULL, decision_note=NULL, updated_at={NOW} "
                "WHERE id=? AND owner_agent=? AND status='in_progress'",
                (question, json.dumps(options or ["approve", "changes", "reject"]), task_id, agent_id))
            if cur.rowcount == 0:
                return {"ok": False, "error": "task not found, not in_progress, or not yours"}
            await db.execute("INSERT INTO task_updates(task_id, agent_id, stage, summary) VALUES (?,?,?,?)",
                             (task_id, agent_id, "needs_input", question))
            return {"ok": True, "status": "needs_input", "next": "stop working; the user's decision will arrive via read_messages"}
        return await self._tx(fn)

    async def block_task(self, task_id: int, agent_id: str, reason: str) -> dict:
        async def fn(db):
            task = await _task(db, task_id)
            if task is None or task["owner_agent"] != agent_id or task["status"] != "in_progress":
                return {"ok": False, "error": "task not found, not in_progress, or not yours"}
            await _set_blocked(db, task_id, reason, agent_id)
            return {"ok": True, "status": "blocked"}
        return await self._tx(fn)

    async def decide(self, task_id: int, decision: str, note: str | None = None) -> dict:
        """User-only. Resolves a needs_input/blocked task and notifies the owner. Not exposed over MCP."""
        async def fn(db):
            task = await _task(db, task_id)
            if task is None:
                return {"ok": False, "error": "task not found"}
            allowed = DECISIONS.get(task["status"])
            if not allowed or decision not in allowed:
                return {"ok": False, "error": f"task is {task['status']}; valid decisions: {sorted(allowed or [])}"}
            new = allowed[decision]
            summary = "skipped by user" if decision == "skip" else task["summary"]
            await db.execute(
                f"UPDATE tasks SET status=?, decision=?, decision_note=?, summary=?, pending_question=NULL, "
                f"pending_options=NULL, updated_at={NOW} WHERE id=?", (new, decision, note, summary, task_id))
            if decision == "retry":  # fresh turn budget
                await db.execute("UPDATE agent_runs SET turns=0, ping_pongs=0 WHERE task_id=? AND status='running'", (task_id,))
            if new in TERMINAL:
                await db.execute(f"UPDATE agent_runs SET status=?, ended_at={NOW} WHERE task_id=? AND status='running'",
                                 (new, task_id))
            if task["owner_agent"]:
                body = f"DECISION on task {task_id}: {decision}" + (f". Note: {note}" if note else "")
                await db.execute("INSERT INTO messages(from_agent, to_agent, task_id, body) VALUES (?,?,?,?)",
                                 (USER, task["owner_agent"], task_id, body))
            return {"ok": True, "task": await _task(db, task_id)}
        return await self._tx(fn)

    async def send_message(self, from_agent: str, to_agent: str, message: str, task_id: int | None = None) -> dict:
        async def fn(db):
            human = USER in (from_agent, to_agent)
            if task_id is not None and not human:
                cur = await db.execute("SELECT COALESCE(MAX(ping_pongs),0) FROM agent_runs WHERE task_id=? AND status='running'", (task_id,))
                if (await cur.fetchone())[0] >= MAX_PING_PONG:
                    return {"ok": False, "error": f"ping-pong cap {MAX_PING_PONG} reached; call request_input to ask the user"}
            cur = await db.execute("INSERT INTO messages(from_agent, to_agent, task_id, body) VALUES (?,?,?,?)",
                                   (from_agent, to_agent, task_id, message))
            if task_id is not None and not human:
                cur2 = await db.execute(
                    "SELECT 1 FROM messages WHERE task_id=? AND from_agent=? AND to_agent=? AND id<?",
                    (task_id, to_agent, from_agent, cur.lastrowid))
                if await cur2.fetchone():
                    await db.execute("UPDATE agent_runs SET ping_pongs=ping_pongs+1 WHERE task_id=? AND status='running'", (task_id,))
            return {"ok": True, "message_id": cur.lastrowid}
        return await self._tx(fn)

    async def read_messages(self, agent_id: str) -> list[dict]:
        """Returns unread messages and marks them read, atomically."""
        async def fn(db):
            cur = await db.execute("SELECT * FROM messages WHERE to_agent=? AND read_at IS NULL ORDER BY id", (agent_id,))
            rows = [dict(r) for r in await cur.fetchall()]
            if rows:
                await db.execute(
                    f"UPDATE messages SET read_at={NOW} WHERE to_agent=? AND read_at IS NULL AND id<=?",
                    (agent_id, rows[-1]["id"]))
            return rows
        return await self._tx(fn)

    async def mark_done(self, task_id: int, agent_id: str, branch_name: str, summary: str) -> dict:
        async def fn(db):
            cur = await db.execute(
                "SELECT COUNT(*) FROM tasks WHERE parent_id=? AND status NOT IN ('done','cancelled')", (task_id,))
            if (await cur.fetchone())[0]:
                return {"ok": False, "error": "subtasks are still unfinished"}
            cur = await db.execute(
                f"UPDATE tasks SET status='done', branch_name=?, summary=?, updated_at={NOW} "
                "WHERE id=? AND owner_agent=? AND status='in_progress'",
                (branch_name, summary, task_id, agent_id))
            if cur.rowcount == 0:
                return {"ok": False, "error": "task not found, not in_progress, or not owned by this agent"}
            await db.execute(
                f"UPDATE agent_runs SET status='done', ended_at={NOW} WHERE task_id=? AND agent_id=? AND status='running'",
                (task_id, agent_id))
            return {"ok": True, "task": await _task(db, task_id), "needs_review": True}
        return await self._tx(fn)


async def _task(db, task_id: int) -> dict | None:
    cur = await db.execute("SELECT * FROM tasks WHERE id=?", (task_id,))
    row = await cur.fetchone()
    return dict(row) if row else None


async def _running_run(db, task_id: int, agent_id: str) -> dict | None:
    cur = await db.execute("SELECT * FROM agent_runs WHERE task_id=? AND agent_id=? AND status='running'", (task_id, agent_id))
    row = await cur.fetchone()
    return dict(row) if row else None


async def _set_blocked(db, task_id: int, reason: str, agent_id: str = "system") -> None:
    await db.execute(f"UPDATE tasks SET status='blocked', pending_question=?, pending_options=?, updated_at={NOW} WHERE id=?",
                     (reason, json.dumps(["retry", "skip", "abort"]), task_id))
    await db.execute("INSERT INTO task_updates(task_id, agent_id, stage, summary) VALUES (?,?,?,?)",
                     (task_id, agent_id, "blocked", reason))
