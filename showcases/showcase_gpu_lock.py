# SPDX-License-Identifier: MIT
"""Cooperate with other RTX jobs using the existing atomic directory lock."""

from __future__ import annotations

import os
import re
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def _recover_expired(path: Path, stale_seconds: float) -> bool:
    """Only reclaim empty directories or expired markers made by this protocol."""
    try:
        info = path.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Expected a GPU lock directory at {path}")
        cutoff = time.time() - stale_seconds
        if info.st_mtime > cutoff:
            return False
        files = list(path.iterdir())
        if files:
            if len(files) != 1 or not re.fullmatch(r"render-[0-9a-f]{32}\.lock", files[0].name):
                # Other GPU jobs may use their own owner markers. Never delete those.
                return False
            marker = files[0]
            if not stat.S_ISREG(marker.lstat().st_mode) or marker.stat().st_mtime > cutoff:
                return False
            marker.unlink()
        path.rmdir()
        return True
    except FileNotFoundError:
        return True  # The owner or another waiter already released the lock.
    except OSError:
        return False


def _first(ticket, prefix, stale_seconds):
    """Give the oldest waiting render the next chance to make the directory."""
    # NamedTemporaryFile is removed on process death on Windows. A POSIX
    # SIGKILL can leave a file, so ignore old tickets without deleting them.
    os.utime(ticket, None)
    with os.scandir(ticket.parent) as siblings:
        for entry in siblings:
            if entry.name >= ticket.name or not (
                entry.name.startswith(prefix) and entry.name.endswith(".wait")
            ):
                continue
            try:
                meta = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(meta.st_mode) and time.time() - meta.st_mtime < stale_seconds:
                return False
    return True


def _reserve(path, owner_tag, stale_seconds, poll_seconds, timeout):
    # Keep the queue outside the lock. Legacy jobs still see exactly the
    # same atomic directory and one heartbeat. No queue manager is needed.
    prefix = f".{path.name}-render-"
    started = time.monotonic()
    waiting = False
    with tempfile.NamedTemporaryFile(
        prefix=f"{prefix}{time.time_ns():020d}-{os.getpid()}-", suffix=".wait", dir=path.parent
    ) as request:
        ticket = Path(request.name)
        while True:
            if _first(ticket, prefix, stale_seconds):
                try:
                    path.mkdir()
                    return
                except FileExistsError:
                    if _recover_expired(path, stale_seconds):
                        continue
            if not waiting:
                print(f"[gpu] {owner_tag} waiting for {path}", flush=True)
                waiting = True
            remaining = poll_seconds if timeout is None else timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for {path}")
            time.sleep(min(poll_seconds, remaining, stale_seconds / 4))


@contextmanager
def acquire_rtx4090_lock(
    lock_path: Path | None = None,
    *,
    owner_tag: str = "showcase",
    stale_seconds: float = 600,
    poll_seconds: float = 1,
    timeout: float | None = None,
) -> Iterator[Path]:
    if stale_seconds <= 0 or poll_seconds <= 0:
        raise ValueError("GPU lease and poll intervals must be positive")
    path = Path(
        lock_path or os.environ.get("RTX4090_GPU_LOCK") or Path(tempfile.gettempdir()) / "rtx4090_gpu.lock"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    _reserve(path, owner_tag, stale_seconds, poll_seconds, timeout)

    # A unique filename prevents an old job from removing a replacement lease.
    marker = path / f"render-{uuid.uuid4().hex}.lock"
    stopped = threading.Event()

    def heartbeat():
        while not stopped.wait(min(30, stale_seconds / 4)):
            try:
                os.utime(marker, None)
                os.utime(path, None)  # Also visible to legacy directory-only waiters.
            except FileNotFoundError:
                return

    worker = threading.Thread(target=heartbeat, name="gpu-lease", daemon=True)
    try:
        marker.write_text(f"{owner_tag}\npid={os.getpid()}\n", encoding="utf-8")
        worker.start()
        yield path
    finally:
        stopped.set()
        if worker.ident is not None:
            worker.join()
        try:
            marker.unlink()
            path.rmdir()
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(f"[gpu] Failed to release {path}: {exc}", flush=True)
