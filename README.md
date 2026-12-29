# MAGI

A local **multi-agent meta-harness**. It lets **Antigravity**, **Claude Code** and a small **local LLM** work on the same codebase at the same time without colliding, and without burning paid quota on loops. The UI is styled after the MAGI terminals from Evangelion (orange on black, no Japanese).

> Status: MVP plumbing works and is tested with a fake agent. A real Claude run is pending a login, the Antigravity runner is untested (`agy` not installed), and the local-LLM coordinator and live dashboard are not built yet. The UI below is **static mockups** with simulated data.

## How it works

```
 you ──► orchestrator ──► runners ──► claude -p / agy -p / local LLM
              │                │
              │                └─ each agent edits only its own git worktree + branch
              ▼
      MCP server + SQLite  ◄── every agent connects (tasks, updates, messages, gates)
```

1. **Shared board (MCP server + SQLite).** Agents claim tasks atomically, post stage updates, message each other, ask you for input, or report that they are blocked.
2. **Isolation (git worktrees).** Each agent gets `../worktrees/<agent>-<task>` on branch `agent/<agent>-<task>`.
3. **Orchestrator.** Claims the task, creates the worktree, runs the agent, pauses at your gates, then shows the diff and asks before merging into `main`.

### Guardrails

| Guard | Default |
|---|---|
| Turns per task (`HARNESS_MAX_TURNS`) | 10, then the task is `blocked` |
| Agent-to-agent back-and-forth (`HARNESS_MAX_PING_PONG`) | 3, then agents must `request_input` |
| Delegation depth / children per task | 3 / 6 |
| Per-task timeout | 900 s, whole process tree killed |
| Merge into `main` | always needs your `y` |
| Approve / reject / retry decisions | human only, not exposed as MCP tools |

Task statuses: `open`, `in_progress`, `needs_input` (yellow), `blocked` (red), `done`, `cancelled`.

## Quick start (Windows)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install fastmcp aiosqlite openai rich pytest

.\.venv\Scripts\python scripts\smoke_test.py        # MCP tools, atomic claims, messaging
.\.venv\Scripts\python scripts\smoke_test_gates.py  # gates, caps, delegation tree
.\.venv\Scripts\python scripts\test_mvp_flow.py     # worktrees + orchestrator with a fake agent

claude auth login                                   # once, for real Claude runs
.\harness.cmd --repo C:\path\to\your\repo add "Create hello.py" -d "prints hello"
.\harness.cmd --repo C:\path\to\your\repo run 1 --agent claude
```

Other commands: `list`, `decide <id> <decision> [note]`, `cleanup`. Run the MCP server by itself with `python -m mcp_server.server` (stdio) or `--http 8765`.

## UI mockups

Open the files in `mockup/` in any browser. Everything is simulated; the live version would read the SQLite store.

### Verdict screen (`mockup/index.html`)
Three panels map to the agents: MELCHIOR = Claude Code, BALTHASAR = Antigravity, CASPER = local LLM. The verdict box follows the original MAGI rules: any error wins, then any veto, then any condition, otherwise approved. Click a panel for details.

![Verdict screen](docs/img/verdict.gif)

### Quota countdown (`mockup/timer.html`)
Reset countdowns for Antigravity and Claude with a usage bar each. It flickers red above 90% usage. Reset times are placeholders for now.

![Quota countdown](docs/img/timer.gif)

### Delegation trees (`mockup/trees.html`)
A large task starts as a root tree owned by the coordinator, branches into one tree per model, can nest further, and rejoins before the merge gate. Each stage bar fills as updates arrive and shows a timestamp. Logs live in the terminal at the bottom.

- **Yellow flashing:** waiting for your input.
- **Red flashing:** a stage failed, and the parent shows BLOCKED.
- **Click a tree:** a side panel opens with the options for that gate (Approve / Request changes / Reject, or Retry / Retry with hint / Skip / Abort), the agent's log, and a message box.

![Delegation trees](docs/img/trees.gif)

| Waiting on you | Failed branch |
|---|---|
| ![Gate](docs/img/trees-gate.png) | ![Failure](docs/img/trees-fail.png) |

Regenerate all images with `.\.venv\Scripts\python scripts\capture_mockups.py` (needs `pip install playwright pillow` and Microsoft Edge).

## Layout

```
src/mcp_server/   SQLite store + fastmcp server (the shared board)
src/worktree/     git worktree manager (create, diff, merge, prune)
src/runners/      Claude Code and Antigravity runners (async subprocess + stream parser)
src/orchestrator/ task loop, human gates, merge review, `harness` CLI
scripts/          smoke tests and the mockup capture script
mockup/           static UI mockups
```

## Not done yet

- Local LLM coordinator (goal decomposition, routing, diff summaries, command safety checks)
- Live dashboard wired to the database, with the in-panel chat
- Real quota readout for Claude and Antigravity
- Antigravity runner verification, and a first real Claude run

The MAGI visual style is recreated from [TomaszRewak/MAGI](https://github.com/TomaszRewak/MAGI) (MIT).
