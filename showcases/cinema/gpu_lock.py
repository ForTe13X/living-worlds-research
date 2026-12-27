# SPDX-License-Identifier: MIT
"""Atomic RTX 4090 GPU lock discipline shared across swarm tracks.

Acquires `$RTX4090_GPU_LOCK` (default `<temp>/rtx4090_gpu.lock`) via atomic `os.mkdir`,
retrying every 1.0 s, breaking stale locks older than 600 s, and releasing via `os.rmdir`.
"""

from __future__ import annotations

import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DEFAULT_LOCK_PATH = Path(os.environ.get("RTX4090_GPU_LOCK", str(Path(tempfile.gettempdir()) / "rtx4090_gpu.lock")))
STALE_LOCK_SECONDS = 600.0


@contextmanager
def rtx4090_gpu_lock(
    lock_path: Path = DEFAULT_LOCK_PATH,
    stale_seconds: float = STALE_LOCK_SECONDS,
    poll_interval: float = 1.0,
    owner_tag: str = "cinema-director",
) -> Iterator[Path]:
    """Acquire atomic directory lock before launching RTX 4090 GPU workloads."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    acquired = False
    wait_logged = False
    while not acquired:
        try:
            os.mkdir(lock_path)
            acquired = True
        except FileExistsError:
            try:
                age = time.time() - lock_path.stat().st_mtime
                if age > stale_seconds:
                    print(
                        f"[gpu_lock] Breaking stale GPU lock ({age:.1f}s > {stale_seconds:.0f}s): {lock_path}",
                        flush=True,
                    )
                    try:
                        # Remove any owner marker file inside before rmdir
                        for child in lock_path.iterdir():
                            child.unlink(missing_ok=True)
                        os.rmdir(lock_path)
                    except OSError:
                        pass
                    continue
            except FileNotFoundError:
                continue
            if not wait_logged:
                print(f"[gpu_lock] Waiting for {lock_path} (owner={owner_tag})...", flush=True)
                wait_logged = True
            time.sleep(poll_interval)
    try:
        try:
            (lock_path / "owner.txt").write_text(
                f"owner={owner_tag}\npid={os.getpid()}\ntime={time.time():.3f}\n",
                encoding="utf-8",
            )
        except OSError:
            pass
        yield lock_path
    finally:
        try:
            owner_file = lock_path / "owner.txt"
            if owner_file.exists():
                owner_file.unlink(missing_ok=True)
            os.rmdir(lock_path)
        except OSError as exc:
            print(f"[gpu_lock] Warning releasing {lock_path}: {exc}", flush=True)
