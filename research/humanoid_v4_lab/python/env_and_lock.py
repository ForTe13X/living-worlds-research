"""Shared off-C: path hygiene and atomic RTX 4090 GPU lock for Humanoid v4 Lab (MIT)."""

from __future__ import annotations

import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_SYS_TMP = Path(tempfile.gettempdir())
TEMP_ROOT = Path(os.environ.get("HUMANOID_V4_TEMP", str(_SYS_TMP / "humanoid_v4_lab")))
EXPORTS_DIR = TEMP_ROOT / "exports"
RENDERS_DIR = TEMP_ROOT / "renders"
BENCHMARKS_DIR = TEMP_ROOT / "benchmarks"
UPSTREAM_DIR = TEMP_ROOT / "upstream"
DEFAULT_LOCK_PATH = Path(os.environ.get("RTX4090_GPU_LOCK", str(_SYS_TMP / "rtx4090_gpu.lock")))
STALE_LOCK_SECONDS = 600.0


def configure_off_c_env(temp_root: Path = TEMP_ROOT) -> dict[str, str]:
    """Force all caches and scratch directories strictly into `temp_root` (`$HUMANOID_V4_TEMP`)."""
    subdirs = {
        "TEMP": temp_root / "tmp",
        "TMP": temp_root / "tmp",
        "PIP_CACHE_DIR": temp_root / "pip_cache",
        "UV_CACHE_DIR": temp_root / "uv_cache",
        "HF_HOME": temp_root / "hf_home",
        "TORCH_HOME": temp_root / "torch_home",
        "WARP_CACHE_PATH": temp_root / "warp_cache",
        "ANNY_CACHE_DIR": temp_root / "anny_cache",
        "MHR_ASSETS_DEST": temp_root / "mhr_assets",
        "CARGO_TARGET_DIR": temp_root / "cargo_target",
    }
    for sub in (EXPORTS_DIR, RENDERS_DIR, BENCHMARKS_DIR, *subdirs.values()):
        sub.mkdir(parents=True, exist_ok=True)
    applied: dict[str, str] = {}
    for key, val in subdirs.items():
        os.environ[key] = str(val)
        applied[key] = str(val)
    return applied


@contextmanager
def acquire_rtx4090_lock(
    lock_path: Path = DEFAULT_LOCK_PATH,
    poll_seconds: float = 1.0,
    stale_seconds: float = STALE_LOCK_SECONDS,
    owner_tag: str = "humanoid-v4-architect",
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

    def _heartbeat() -> None:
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
