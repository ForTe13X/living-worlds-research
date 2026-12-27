"""Shared Houdini 22 discovery, strict off-C: environment hygiene, and atomic RTX 4090 GPU lock (MIT).

Zero hardcoded drive letters for Houdini HFS installation: discovers Houdini via
explicit `--hfs`, `$HFS`, PATH (`hython`), or scanning standard Side Effects install roots.
"""

from __future__ import annotations

import os
import platform
import shutil
import string
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_SYS_TMP = Path(tempfile.gettempdir())
DEFAULT_TEMP_ROOT = Path(os.environ.get("HOUDINI_BRIDGE_TEMP", str(_SYS_TMP / "houdini_22_bridge")))
DEFAULT_HUMANOID_EXPORTS = Path(
    os.environ.get("HUMANOID_V4_EXPORTS", str(_SYS_TMP / "humanoid_v4_lab" / "exports"))
)
DEFAULT_RUST_VALIDATOR = Path(
    os.environ.get(
        "HUMANOID_V4_VALIDATOR",
        str(_SYS_TMP / "humanoid_v4_lab" / "cargo_target" / "release" / "bench_humanoid_v4.exe"),
    )
)
DEFAULT_GPU_LOCK_PATH = Path(os.environ.get("RTX4090_GPU_LOCK", str(_SYS_TMP / "rtx4090_gpu.lock")))
STALE_LOCK_SECONDS = 600.0


def discover_hfs(explicit_hfs: str | Path | None = None) -> Path:
    """Discover a Houdini installation root (`HFS`) without hardcoding drive letters."""
    candidates: list[Path] = []
    if explicit_hfs:
        candidates.append(Path(explicit_hfs))
    env_hfs = os.environ.get("HFS")
    if env_hfs:
        candidates.append(Path(env_hfs))

    hython_on_path = shutil.which("hython") or shutil.which("hython.exe")
    if hython_on_path:
        candidates.append(Path(hython_on_path).resolve().parent.parent)

    if platform.system() == "Windows":
        exe_name = "hython.exe"
        # Scan standard Side Effects Software install directories across available local drives.
        for drive in string.ascii_uppercase:
            base = Path(f"{drive}:/Program Files/Side Effects Software")
            if base.is_dir():
                matches = sorted(base.glob("Houdini 22.*"), reverse=True)
                if not matches:
                    matches = sorted(base.glob("Houdini *"), reverse=True)
                candidates.extend(matches)
    else:
        exe_name = "hython"
        for root in (Path("/opt"), Path("/Applications/Houdini")):
            if root.is_dir():
                candidates.extend(sorted(root.glob("hfs22.*"), reverse=True))
                candidates.extend(sorted(root.glob("Houdini*"), reverse=True))

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand).lower()
        if key in seen:
            continue
        seen.add(key)
        if (cand / "bin" / exe_name).is_file():
            return cand.resolve()

    raise FileNotFoundError(
        "Unable to locate Houdini installation. Pass `--hfs <path>` or set the `HFS` environment variable."
    )


def houdini_bin(hfs: Path, tool: str) -> Path:
    """Return path to a Houdini CLI binary (e.g., `hython`, `husk`, `usdcat`, `hoiiotool`)."""
    suffix = ".exe" if platform.system() == "Windows" and not tool.endswith(".exe") else ""
    p = hfs / "bin" / f"{tool}{suffix}"
    if not p.is_file():
        raise FileNotFoundError(f"Houdini binary not found: {p}")
    return p


def build_off_c_env(
    temp_root: Path = DEFAULT_TEMP_ROOT,
    hfs: Path | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build environment dict isolating ALL Houdini/OpenCL/OptiX/CUDA/temp caches off `C:`."""
    temp_root = Path(temp_root)
    dirs = {
        "tmp": temp_root / "tmp",
        "prefs": temp_root / "prefs",
        "home": temp_root / "home",
        "ocl_cache": temp_root / "ocl_cache",
        "optix_cache": temp_root / "optix_cache",
        "cuda_cache": temp_root / "cuda_cache",
        "cache": temp_root / "cache",
        "benchmarks": temp_root / "benchmarks",
        "exports": temp_root / "exports",
        "renders": temp_root / "renders",
        "textures": temp_root / "textures",
        "hip": temp_root / "hip",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ if base_env is None else base_env)
    # Note: Houdini 22 requires `__HVER__` inside HOUDINI_USER_PREF_DIR or it ignores the override!
    updates = {
        "HOUDINI_TEMP_DIR": str(dirs["tmp"]),
        "HOUDINI_USER_PREF_DIR": str(dirs["prefs"] / "houdini__HVER__"),
        "HOME": str(dirs["home"]),
        "TEMP": str(dirs["tmp"]),
        "TMP": str(dirs["tmp"]),
        "OCL_CACHE_DIR": str(dirs["ocl_cache"]),
        "HOUDINI_OCL_CACHE_DIR": str(dirs["ocl_cache"]),
        "OPTIX_CACHE_PATH": str(dirs["optix_cache"]),
        "CUDA_CACHE_PATH": str(dirs["cuda_cache"]),
        "XDG_CACHE_HOME": str(dirs["cache"]),
        "HOUDINI_ANONYMOUS_STATISTICS": "0",
        "HOUDINI_DISABLE_CONSOLE": "1",
    }
    if hfs is not None:
        updates["HFS"] = str(hfs)
    env.update(updates)
    return env


def apply_off_c_env(temp_root: Path = DEFAULT_TEMP_ROOT, hfs: Path | None = None) -> dict[str, str]:
    """Apply strict off-C: env vars directly into `os.environ`."""
    env = build_off_c_env(temp_root=temp_root, hfs=hfs)
    for k in (
        "HOUDINI_TEMP_DIR",
        "HOUDINI_USER_PREF_DIR",
        "HOME",
        "TEMP",
        "TMP",
        "OCL_CACHE_DIR",
        "HOUDINI_OCL_CACHE_DIR",
        "OPTIX_CACHE_PATH",
        "CUDA_CACHE_PATH",
        "XDG_CACHE_HOME",
        "HOUDINI_ANONYMOUS_STATISTICS",
        "HOUDINI_DISABLE_CONSOLE",
    ):
        os.environ[k] = env[k]
    if hfs is not None:
        os.environ["HFS"] = str(hfs)
    return env


@contextmanager
def acquire_rtx4090_lock(
    lock_path: Path = DEFAULT_GPU_LOCK_PATH,
    poll_seconds: float = 1.0,
    stale_seconds: float = STALE_LOCK_SECONDS,
    owner_tag: str = "houdini-foundry",
) -> Iterator[Path]:
    """Acquire atomic directory lock (`$RTX4090_GPU_LOCK` or `<temp>/rtx4090_gpu.lock`).

    Retries `os.mkdir` every `poll_seconds`, breaks a stale lock older than
    `stale_seconds` (600s), maintains a 60s mtime heartbeat while held, and
    always releases via `os.rmdir` in `finally:`.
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
