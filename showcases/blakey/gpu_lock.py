"""Atomic directory lock for shared RTX 4090 GPU access across parallel showcase tracks."""

from __future__ import annotations

import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DEFAULT_LOCK_PATH = Path(os.environ.get("RTX4090_GPU_LOCK", str(Path(tempfile.gettempdir()) / "rtx4090_gpu.lock")))
STALE_LOCK_SECONDS = 600.0


@contextmanager
def acquire_rtx4090_lock(
    lock_path: Path = DEFAULT_LOCK_PATH,
    poll_seconds: float = 1.0,
    stale_seconds: float = STALE_LOCK_SECONDS,
    owner_tag: str = "blakey-director",
) -> Iterator[Path]:
    """Acquire atomic directory lock (`$RTX4090_GPU_LOCK` or `<temp>/rtx4090_gpu.lock`).

    Retries `os.mkdir` every `poll_seconds`, breaks a stale lock older than
    `stale_seconds`, and always releases via `os.rmdir` in `finally:`.
    """
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    acquired = False
    t_wait0 = time.monotonic()
    logged_wait = False

    while not acquired:
        try:
            os.mkdir(lock_path)
            acquired = True
        except FileExistsError:
            try:
                age = time.time() - lock_path.stat().st_mtime
                if age > stale_seconds:
                    print(
                        f"[gpu_lock] Breaking stale lock {lock_path} (age={age:.1f}s > {stale_seconds:.0f}s)",
                        flush=True,
                    )
                    try:
                        # Clean any accidental metadata file inside before rmdir
                        for child in lock_path.iterdir():
                            child.unlink(missing_ok=True)
                        os.rmdir(lock_path)
                    except OSError:
                        pass
                    continue
            except FileNotFoundError:
                continue
            if not logged_wait:
                print(
                    f"[gpu_lock] Waiting for RTX 4090 lock ({lock_path}) as {owner_tag}...",
                    flush=True,
                )
                logged_wait = True
            time.sleep(poll_seconds)

    waited = time.monotonic() - t_wait0
    if waited >= 0.5:
        print(f"[gpu_lock] Acquired RTX 4090 lock after {waited:.1f}s ({owner_tag})", flush=True)
    else:
        print(f"[gpu_lock] Acquired RTX 4090 lock ({owner_tag})", flush=True)

    stop_hb = threading.Event()

    def _heartbeat():
        while not stop_hb.wait(60.0):
            try:
                os.utime(lock_path, None)
            except OSError:
                break

    hb_thread = threading.Thread(target=_heartbeat, name="gpu-lock-heartbeat", daemon=True)
    hb_thread.start()

    try:
        yield lock_path
    finally:
        stop_hb.set()
        hb_thread.join(timeout=2.0)
        try:
            for child in lock_path.iterdir():
                child.unlink(missing_ok=True)
            os.rmdir(lock_path)
            print(f"[gpu_lock] Released RTX 4090 lock ({owner_tag})", flush=True)
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(f"[gpu_lock] Warning releasing lock {lock_path}: {exc}", flush=True)
