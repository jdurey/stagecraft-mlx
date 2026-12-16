"""OS `flock`-backed cooperative pipeline lease for Unified-Memory Apple Silicon GPU hosts.

Prevents concurrent `38.6 GiB` 33B DiT processes or background batch workers from stealing Metal memory
bandwidth between a foreground pipeline's GPU render step, 60p post-bake, and FCPXML assembly.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from pathlib import Path
from typing import TextIO


def ancestor_pids(start_pid: int | None = None) -> set[int]:
    """Return `{pid, ppid, ...}` up to PID 1 so child tasks recognize their own parent orchestrator's lease."""
    cur = int(start_pid or os.getpid())
    visited: set[int] = {cur}
    try:
        raw = subprocess.check_output(["ps", "-eo", "pid,ppid"], text=True)
        parent_map: dict[int, int] = {}
        for line in raw.splitlines()[1:]:
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                parent_map[int(parts[0])] = int(parts[1])
        while cur in parent_map and parent_map[cur] > 1 and parent_map[cur] not in visited:
            cur = parent_map[cur]
            visited.add(cur)
    except Exception:
        pass
    return visited


class StudioPipelineLease:
    """Crash-safe `flock` context manager granting exclusive multi-stage pipeline priority."""

    def __init__(
        self,
        owner: str,
        lock_path: Path = Path("/tmp/stagecraft_priority_pipeline.lock"),
        meta_path: Path = Path("/tmp/stagecraft_priority_pipeline.json"),
    ) -> None:
        self.owner = owner
        self.lock_path = lock_path
        self.meta_path = meta_path
        self._fh: TextIO | None = None

    def __enter__(self) -> StudioPipelineLease:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.lock_path.open("a+", encoding="utf-8")
        fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
        self.meta_path.write_text(
            json.dumps(
                {
                    "owner": self.owner,
                    "pid": os.getpid(),
                    "acquired_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.meta_path.unlink(missing_ok=True)
        except OSError:
            pass
        if self._fh is not None:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None


def is_external_priority_lease_held(
    lock_path: Path = Path("/tmp/stagecraft_priority_pipeline.lock"),
    meta_path: Path = Path("/tmp/stagecraft_priority_pipeline.json"),
    my_ancestors: set[int] | None = None,
) -> tuple[bool, str]:
    """Non-blocking `flock` probe returning `(True, description)` iff an unrelated PID holds the lease."""
    ancestors = my_ancestors if my_ancestors is not None else ancestor_pids()
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if int(meta.get("pid") or -1) in ancestors:
                return False, ""
        except Exception:
            pass

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            desc = "StudioPipelineLease"
            if meta_path.is_file():
                try:
                    m = json.loads(meta_path.read_text(encoding="utf-8"))
                    desc = f"StudioPipelineLease(owner={m.get('owner')}, pid={m.get('pid')})"
                except Exception:
                    pass
            return True, desc
        else:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            return False, ""
