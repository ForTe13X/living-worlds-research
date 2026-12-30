# SPDX-License-Identifier: MIT
"""Off-system-drive Houdini 22 environment, workspace layout and RTX 4090 GPU lease for the portrait twin.

Mirrors the proven `research/houdini_22_bridge/env_and_lock.py` pattern (Houdini discovery without
hardcoded drive letters, every Houdini/OpenCL/OptiX/CUDA cache redirected under the work root) and
reuses the shared atomic directory lease in `showcases/showcase_gpu_lock.py` so Karma XPU never
contends with other RTX jobs.

Layout (all derived, never hardcoded):
  REPO        = <this file>/../../..          (living-worlds-research checkout)
  DEV_ROOT    = REPO/..                       (sibling `temp/` holds every licensed/binary artefact)
  WORK_ROOT   = $PORTRAIT_SURVEY_ROOT or DEV_ROOT/temp/portrait_survey_hg
  VERSION     = $PORTRAIT_SURVEY_VERSION ("v2" default; "v1" for legacy R1)
  HOU_ROOT    = WORK_ROOT/houdini22_v2        (hip, usd, renders, Copernicus maps, passes, plates, prints)
  RIG_DIR     = WORK_ROOT/rig_export_v2       (with read-only fallback to rig_export for unchanged base files)
  SURVEY_DIR  = WORK_ROOT/survey_out_v2       (with read-only fallback to survey_out for unchanged base files)
  GPU lock    = $RTX4090_GPU_LOCK or DEV_ROOT/temp/rtx4090_gpu.lock
"""

from __future__ import annotations

import os
import platform
import shutil
import string
import sys
sys.dont_write_bytecode = True
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEV_ROOT = REPO.parent

sys.path.insert(0, str(REPO / "showcases"))
from showcase_gpu_lock import acquire_rtx4090_lock as _lease  # noqa: E402

WORK_ROOT = Path(os.environ.get("PORTRAIT_SURVEY_ROOT", str(DEV_ROOT / "temp" / "portrait_survey_hg")))
SURVEY_VERSION = os.environ.get("PORTRAIT_SURVEY_VERSION", "v2").strip().lower()
_IS_V2 = SURVEY_VERSION != "v1"

HOU_ROOT = Path(os.environ.get(
    "PORTRAIT_HOU_ROOT",
    str(WORK_ROOT / ("houdini22_v2" if _IS_V2 else "houdini22")),
))
RIG_DIR_V1 = WORK_ROOT / "rig_export"
SURVEY_DIR_V1 = WORK_ROOT / "survey_out"
RIG_DIR = Path(os.environ.get(
    "PORTRAIT_RIG_DIR",
    str(WORK_ROOT / ("rig_export_v2" if _IS_V2 else "rig_export")),
))
SURVEY_DIR = Path(os.environ.get(
    "PORTRAIT_SURVEY_DIR",
    str(WORK_ROOT / ("survey_out_v2" if _IS_V2 else "survey_out")),
))
ANCHOR_DIR = WORK_ROOT / "anchor"
GPU_LOCK = Path(os.environ.get("RTX4090_GPU_LOCK", str(DEV_ROOT / "temp" / "rtx4090_gpu.lock")))
HUMGEN_CONTENT = Path(os.environ.get("HUMGEN_V4_CONTENT", str(DEV_ROOT / "humgen_v4" / "content")))
VENV_PY = Path(os.environ.get(
    "PORTRAIT_VENV_PY",
    str(DEV_ROOT / "temp" / "humanoid_v4_lab" / "venv" / "Scripts" / "python.exe"),
))

SUBDIRS = (
    "tmp", "prefs", "home", "ocl_cache", "optix_cache", "cuda_cache", "cache",
    "hip", "usd", "renders", "tex", "passes", "plates", "geo", "prints",
)


def hou_dir(name: str) -> Path:
    p = HOU_ROOT / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_rig_file(*names: str) -> Path | None:
    """Resolve a rig file preferring RIG_DIR (v2), falling back cleanly to RIG_DIR_V1."""
    for name in names:
        if not name:
            continue
        p = Path(name)
        if p.is_absolute() and p.exists():
            return p
        for base in (RIG_DIR, SURVEY_DIR, RIG_DIR_V1, SURVEY_DIR_V1, WORK_ROOT):
            cand = base / name
            if cand.exists():
                return cand
    return None


def resolve_survey_file(*relpaths: str) -> Path | None:
    """Resolve a survey artifact preferring SURVEY_DIR (v2), falling back to SURVEY_DIR_V1."""
    for rel in relpaths:
        if not rel:
            continue
        p = Path(rel)
        if p.is_absolute() and p.exists():
            return p
        for base in (SURVEY_DIR, RIG_DIR, SURVEY_DIR_V1, RIG_DIR_V1, WORK_ROOT):
            cand = base / rel
            if cand.exists():
                return cand
    return None


def discover_hfs(explicit: str | Path | None = None) -> Path:
    """Locate Houdini 22 (explicit arg, $HFS, hython on PATH, or Side Effects install roots)."""
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    if os.environ.get("HFS"):
        cands.append(Path(os.environ["HFS"]))
    hy = shutil.which("hython")
    if hy:
        cands.append(Path(hy).resolve().parent.parent)
    exe = "hython.exe" if platform.system() == "Windows" else "hython"
    if platform.system() == "Windows":
        for drive in string.ascii_uppercase:
            base = Path(f"{drive}:/Program Files/Side Effects Software")
            if base.is_dir():
                cands.extend(sorted(base.glob("Houdini 22.*"), reverse=True))
    else:
        for root in (Path("/opt"), Path("/Applications/Houdini")):
            if root.is_dir():
                cands.extend(sorted(root.glob("hfs22.*"), reverse=True))
    for c in cands:
        if (c / "bin" / exe).is_file():
            return c.resolve()
    raise FileNotFoundError("Houdini 22 not found: pass --hfs or set $HFS")


def houdini_bin(hfs: Path, tool: str) -> Path:
    suffix = ".exe" if platform.system() == "Windows" else ""
    p = Path(hfs) / "bin" / f"{tool}{suffix}"
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def build_env(hfs: Path | None = None, base: dict | None = None) -> dict[str, str]:
    """Environment dict with ALL Houdini/OpenCL/OptiX/CUDA/temp state under HOU_ROOT."""
    d = {k: hou_dir(k) for k in SUBDIRS}
    env = dict(os.environ if base is None else base)
    env.update({
        "HOUDINI_TEMP_DIR": str(d["tmp"]),
        # Houdini 22 ignores a pref-dir override that lacks the __HVER__ token.
        "HOUDINI_USER_PREF_DIR": str(d["prefs"] / "houdini__HVER__"),
        "HOME": str(d["home"]),
        "TEMP": str(d["tmp"]),
        "TMP": str(d["tmp"]),
        "OCL_CACHE_DIR": str(d["ocl_cache"]),
        "HOUDINI_OCL_CACHE_DIR": str(d["ocl_cache"]),
        "OPTIX_CACHE_PATH": str(d["optix_cache"]),
        "CUDA_CACHE_PATH": str(d["cuda_cache"]),
        "XDG_CACHE_HOME": str(d["cache"]),
        "PYTHONPYCACHEPREFIX": str(d["cache"] / "pycache"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOUDINI_ANONYMOUS_STATISTICS": "0",
        "HOUDINI_DISABLE_CONSOLE": "1",
        "RTX4090_GPU_LOCK": str(GPU_LOCK),
        "PORTRAIT_SURVEY_VERSION": SURVEY_VERSION,
        "PORTRAIT_HOU_ROOT": str(HOU_ROOT),
        "PORTRAIT_RIG_DIR": str(RIG_DIR),
        "PORTRAIT_SURVEY_DIR": str(SURVEY_DIR),
    })
    if hfs is not None:
        env["HFS"] = str(hfs)
    return env


def apply_env(hfs: Path | None = None) -> dict[str, str]:
    env = build_env(hfs)
    for k, v in env.items():
        if k.startswith(("HOUDINI_", "OCL_", "OPTIX_", "CUDA_", "XDG_", "PYTHON", "RTX4090", "PORTRAIT_")) or k in (
            "HOME", "TEMP", "TMP", "HFS",
        ):
            os.environ[k] = v
    return env


def gpu_lease(owner_tag: str = "portrait-twin-v2"):
    """Context manager: atomic RTX 4090 lease (wrap every `husk --engine xpu`)."""
    return _lease(GPU_LOCK, owner_tag=owner_tag, stale_seconds=600, poll_seconds=1.0)
