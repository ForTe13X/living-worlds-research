# SPDX-License-Identifier: MIT
"""Off-system-drive temp/cache isolation and unified RTX 4090 GPU lock for Kinetic Action Lab v7.

Zero hardcoded drive paths: resolves the repository's unified `showcases/showcase_gpu_lock.py`
BEFORE overriding `TEMP`/`TMP` so Newton GPU runs cooperate on the exact same physical GPU
lease as Houdini Karma XPU and Bevy headless capture workers.
"""

from __future__ import annotations

import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

# Anchor repo root and import the unified GPU lock BEFORE mutating TEMP/TMP.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from showcases.showcase_gpu_lock import (  # noqa: E402
    acquire_rtx4090_lock as _unified_gpu_lock,
    resolve_lock_path,
)

_INITIAL_SYS_TMP = Path(tempfile.gettempdir())
DEFAULT_GPU_LOCK_PATH = resolve_lock_path()
DEFAULT_TEMP_ROOT = Path(
    os.environ.get("KINETIC_ACTION_TEMP", str(_INITIAL_SYS_TMP / "kinetic_action_lab"))
)
STALE_LOCK_SECONDS = 600.0


def resolve_lab_paths(temp_root: Path | str | None = None) -> dict[str, Path]:
    """Return standard Kinetic Action v7 temp subdirectories without drive literals."""
    root = (
        Path(temp_root)
        if temp_root is not None
        else Path(os.environ.get("KINETIC_ACTION_TEMP", str(DEFAULT_TEMP_ROOT)))
    )
    return {
        "temp_root": root,
        "trajectories": root / "trajectories",
        "benchmarks": root / "benchmarks",
        "plates": root / "plates",
        "tmp": root / "tmp",
        "warp_cache": root / "warp_cache",
        "cuda_cache": root / "cuda_cache",
        "mpl_config": root / "mpl_config",
    }


def configure_isolated_env(temp_root: Path | str | None = None) -> dict[str, str]:
    """Route Warp JIT cache, CUDA cache, Matplotlib config, and temp files inside `temp_root`.

    Preserves the unified `RTX4090_GPU_LOCK` path resolved before overriding `TEMP`/`TMP`.
    """
    paths = resolve_lab_paths(temp_root)
    for d in paths.values():
        d.mkdir(parents=True, exist_ok=True)

    # Pin the resolved GPU lock path in os.environ BEFORE changing TEMP/TMP.
    gpu_lock = resolve_lock_path()
    updates = {
        "RTX4090_GPU_LOCK": str(gpu_lock),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TEMP": str(paths["tmp"]),
        "TMP": str(paths["tmp"]),
        "WARP_CACHE_PATH": str(paths["warp_cache"]),
        "CUDA_CACHE_PATH": str(paths["cuda_cache"]),
        "MPLCONFIGDIR": str(paths["mpl_config"]),
    }
    for key, val in updates.items():
        os.environ[key] = val
    return updates


@contextmanager
def acquire_rtx4090_lock(
    owner_tag: str = "kinetic-physics-newton",
    lock_path: Path | str | None = None,
    stale_seconds: float = STALE_LOCK_SECONDS,
    poll_seconds: float = 1.0,
    timeout: float | None = None,
) -> Iterator[Path]:
    """Acquire the shared atomic RTX 4090 GPU lease via `showcases/showcase_gpu_lock.py`."""
    resolved = resolve_lock_path(lock_path)
    with _unified_gpu_lock(
        resolved,
        owner_tag=owner_tag,
        stale_seconds=stale_seconds,
        poll_seconds=poll_seconds,
        timeout=timeout,
    ) as lease:
        yield lease
