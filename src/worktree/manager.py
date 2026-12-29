"""Thin async wrapper around `git worktree` so each agent edits in its own directory and branch."""
from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass
from pathlib import Path


class GitError(RuntimeError):
    pass


@dataclass
class Worktree:
    path: Path
    branch: str


class WorktreeManager:
    def __init__(self, repo: str | Path, root: str | Path | None = None):
        self.repo = Path(repo).resolve()
        self.root = Path(root).resolve() if root else self.repo.parent / "worktrees"

    async def _git(self, *args: str, cwd: Path | None = None, check: bool = True) -> str:
        proc = await asyncio.create_subprocess_exec(
            "git", *args, cwd=str(cwd or self.repo),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await proc.communicate()
        if check and proc.returncode:
            raise GitError(f"git {' '.join(args)}: {err.decode(errors='replace').strip()}")
        return out.decode(errors="replace")

    @staticmethod
    def name(agent: str, task_id: int) -> tuple[str, str]:
        return f"{agent}-{task_id}", f"agent/{agent}-{task_id}"

    async def create(self, agent: str, task_id: int, base: str = "HEAD") -> Worktree:
        dirname, branch = self.name(agent, task_id)
        path = self.root / dirname
        if path.exists():
            raise GitError(f"worktree already exists: {path}")
        self.root.mkdir(parents=True, exist_ok=True)
        await self._git("worktree", "add", str(path), "-b", branch, base)
        return Worktree(path, branch)

    async def list(self) -> list[Worktree]:
        out = await self._git("worktree", "list", "--porcelain")
        found, path = [], None
        for line in out.splitlines():
            if line.startswith("worktree "):
                path = Path(line[9:]).resolve()
            elif line.startswith("branch ") and path and self.root in path.parents:
                found.append(Worktree(path, line[7:].removeprefix("refs/heads/")))
        return found

    async def diff(self, branch: str, base: str = "HEAD") -> tuple[str, str]:
        """(stat, full patch) of what `branch` adds on top of where it diverged from `base`."""
        stat = await self._git("diff", "--stat", f"{base}...{branch}")
        patch = await self._git("diff", f"{base}...{branch}")
        return stat, patch

    async def merge(self, branch: str) -> tuple[bool, str]:
        """Merge into the repo's current branch. On conflict, aborts and leaves the repo clean."""
        proc = await asyncio.create_subprocess_exec(
            "git", "merge", "--no-ff", "-m", f"Merge {branch}", branch, cwd=str(self.repo),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        out = (await proc.communicate())[0].decode(errors="replace")
        if proc.returncode:
            await self._git("merge", "--abort", check=False)
            return False, out
        return True, out

    async def remove(self, agent: str, task_id: int, delete_branch: bool = False) -> None:
        dirname, branch = self.name(agent, task_id)
        path = self.root / dirname
        await self._git("worktree", "remove", "--force", str(path), check=False)
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
        await self._git("worktree", "prune")
        if delete_branch:
            await self._git("branch", "-D", branch, check=False)

    async def prune_stale(self) -> list[Path]:
        """Drop git's records of deleted worktrees and delete leftover unregistered dirs under root."""
        await self._git("worktree", "prune")
        registered = {w.path for w in await self.list()}
        stale = [p for p in self.root.iterdir() if p.is_dir() and p.resolve() not in registered] if self.root.exists() else []
        for p in stale:
            shutil.rmtree(p, ignore_errors=True)
        return stale
