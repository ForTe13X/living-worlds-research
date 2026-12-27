"""Atomic cross-process RTX 4090 GPU lock for multi-agent Cycles OptiX rendering.

Acquires `$RTX4090_GPU_LOCK` (default `<temp>/rtx4090_gpu.lock`) via atomic `os.mkdir`
with 1s polling, breaking stale locks older than `stale_seconds` (default 600s), and
releases in `finally` via `os.rmdir`.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import time
from pathlib import Path
from typing import Iterator

DEFAULT_LOCK_PATH = Path(os.environ.get("RTX4090_GPU_LOCK", str(Path(tempfile.gettempdir()) / "rtx4090_gpu.lock")))


@contextlib.contextmanager
def acquire_rtx4090_lock(
    lock_path: Path = DEFAULT_LOCK_PATH,
    stale_seconds: float = 600.0,
    poll_seconds: float = 1.0,
    owner_tag: str = "keaton-director",
) -> Iterator[Path]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    acquired = False
    try:
        while not acquired:
            try:
                os.mkdir(lock_path)
                acquired = True
                # Best-effort owner stamp inside lock dir? No — keep lock dir empty
                # so os.rmdir succeeds cleanly across all swarm processes!
            except FileExistsError:
                try:
                    age = time.time() - os.path.getmtime(lock_path)
                    if age > stale_seconds:
                        try:
                            os.rmdir(lock_path)
                        except OSError:
                            pass
                except OSError:
                    pass
                time.sleep(poll_seconds)
        yield lock_path
    finally:
        if acquired:
            try:
                os.rmdir(lock_path)
            except OSError:
                pass
