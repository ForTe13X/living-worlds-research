# SPDX-License-Identifier: MIT
"""Shared Houdini 22 discovery, strict off-system-drive environment hygiene, and unified RTX 4090 GPU lock.

Delegates Houdini discovery, cache isolation, and GPU lock mechanics directly to
`research/houdini_22_bridge/env_and_lock.py` (which delegates to the canonical unified
`showcases/showcase_gpu_lock.py`), ensuring zero lock divergence across all concurrent GPU jobs.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path


def _load_bridge_env():
    module_name = "_houdini_22_bridge_env_and_lock"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    bridge_path = Path(__file__).resolve().parents[2] / "houdini_22_bridge" / "env_and_lock.py"
    spec = importlib.util.spec_from_file_location(module_name, bridge_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load shared Houdini env module at {bridge_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_bridge = _load_bridge_env()

_SYS_TMP = Path(tempfile.gettempdir())
DEFAULT_KINEFX_V7_TEMP_ROOT = Path(
    os.environ.get("KINETIC_V7_KINEFX_TEMP", str(_SYS_TMP / "kinetic_action_lab" / "houdini_kinefx"))
)
DEFAULT_V7_TRAJECTORIES_DIR = Path(
    os.environ.get("KINETIC_V7_TRAJECTORIES", str(_SYS_TMP / "kinetic_action_lab" / "trajectories"))
)
DEFAULT_HUMANOID_EXPORTS = Path(
    os.environ.get("HUMANOID_V4_EXPORTS", str(_SYS_TMP / "humanoid_v4_lab" / "exports"))
)
DEFAULT_COPERNICUS_TEXTURES = Path(
    os.environ.get("HOUDINI_BRIDGE_TEXTURES", str(_SYS_TMP / "houdini_22_bridge" / "textures"))
)
DEFAULT_GPU_LOCK_PATH = _bridge.DEFAULT_GPU_LOCK_PATH
STALE_LOCK_SECONDS = _bridge.STALE_LOCK_SECONDS
_KINEFX_V7_EXTRA_SUBDIRS = ("hip", "exports", "renders", "frames", "benchmarks", "plates", "vdb")

discover_hfs = _bridge.discover_hfs
houdini_bin = _bridge.houdini_bin
acquire_rtx4090_lock = _bridge.acquire_rtx4090_lock


def build_off_c_env(
    temp_root: Path = DEFAULT_KINEFX_V7_TEMP_ROOT,
    hfs: Path | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build environment dict isolating Houdini/OpenCL/OptiX/CUDA/temp caches under `temp_root`."""
    return _bridge.build_off_c_env(
        temp_root=temp_root,
        hfs=hfs,
        base_env=base_env,
        extra_subdirs=_KINEFX_V7_EXTRA_SUBDIRS,
    )


def apply_off_c_env(
    temp_root: Path = DEFAULT_KINEFX_V7_TEMP_ROOT,
    hfs: Path | None = None,
) -> dict[str, str]:
    """Apply off-system-drive cache isolation directly into `os.environ`."""
    return _bridge.apply_off_c_env(
        temp_root=temp_root,
        hfs=hfs,
        extra_subdirs=_KINEFX_V7_EXTRA_SUBDIRS,
    )
