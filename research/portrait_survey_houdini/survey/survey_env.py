# SPDX-License-Identifier: MIT
"""Shared environment, path, lock and I/O helpers for the portrait survey.

No drive letters are hardcoded here. The local (licence-firewalled) data root
is taken from ``--root`` or the ``PORTRAIT_SURVEY_ROOT`` environment variable;
all caches/temp dirs are redirected beneath it before heavy imports.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

ENV_ROOT = "PORTRAIT_SURVEY_ROOT"
ENV_RIG_DIR = "PORTRAIT_SURVEY_RIG_DIR"
ENV_OUT_DIR = "PORTRAIT_SURVEY_OUT_DIR"
ENV_LOCK = "RTX4090_GPU_LOCK"
_INIT_TEMP = Path(tempfile.gettempdir())

# Delegate GPU locking to the repository's canonical atomic lock (`showcases/showcase_gpu_lock.py`).
_SHOWCASES_DIR = Path(__file__).resolve().parents[3] / "showcases"
if _SHOWCASES_DIR.is_dir() and str(_SHOWCASES_DIR) not in sys.path:
    sys.path.insert(0, str(_SHOWCASES_DIR))
try:
    from showcase_gpu_lock import acquire_rtx4090_lock as _canonical_gpu_lock
except ImportError:
    _canonical_gpu_lock = None

VIEWS = {
    "A": "anchor_viewA_neutral_front.png",
    "B": "anchor_viewB_34_smile_hat.png",
}


def resolve_root(cli_root: str | None = None) -> Path:
    root = cli_root or os.environ.get(ENV_ROOT)
    if not root:
        raise SystemExit(
            f"Set --root or the {ENV_ROOT} environment variable to the local survey data root."
        )
    return Path(root).resolve()


def setup_env(
    root: Path,
    rig_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Redirect every temp/cache dir under ``root`` and preserve ``RTX4090_GPU_LOCK``."""
    lay = layout(root, rig_dir=rig_dir, out_dir=out_dir)
    for key in ("tmp", "hf_cache", "torch_home", "pip_cache", "warp_cache", "models", "survey_out"):
        lay[key].mkdir(parents=True, exist_ok=True)
    # Anchor RTX4090_GPU_LOCK BEFORE overriding TEMP/TMP so child processes share the same lock!
    os.environ.setdefault(ENV_LOCK, str(gpu_lock_path(root)))
    os.environ["TEMP"] = str(lay["tmp"])
    os.environ["TMP"] = str(lay["tmp"])
    os.environ["HF_HOME"] = str(lay["hf_cache"])
    os.environ["TORCH_HOME"] = str(lay["torch_home"])
    os.environ["PIP_CACHE_DIR"] = str(lay["pip_cache"])
    os.environ["WARP_CACHE_PATH"] = str(lay["warp_cache"])
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.setdefault("MPLCONFIGDIR", str(lay["tmp"] / "mpl"))
    return lay


def _resolve_subdir(root: Path, override: str | Path | None, env_key: str, default_name: str) -> Path:
    val = override if override is not None else os.environ.get(env_key)
    if not val:
        return root / default_name
    p = Path(val)
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def layout(
    root: Path,
    rig_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Path]:
    rig = _resolve_subdir(root, rig_dir, ENV_RIG_DIR, "rig_export")
    out = _resolve_subdir(root, out_dir, ENV_OUT_DIR, "survey_out")
    return {
        "root": root,
        "anchor": root / "anchor",
        "rig": rig,
        "models": root / "models",
        "tmp": root / "tmp",
        "hf_cache": root / "hf_cache",
        "torch_home": root / "torch_home",
        "pip_cache": root / "pip_cache",
        "warp_cache": root / "warp_cache",
        "survey_out": out,
        "maps": out / "maps",
        "layer1": out / "layer1",
        "layer2": out / "layer2",
        "layer3": out / "layer3",
        "layer4": out / "layer4",
    }


def gpu_lock_path(root: Path | None = None) -> Path:
    env = os.environ.get(ENV_LOCK)
    if env:
        return Path(env)
    return (root.parent / "rtx4090_gpu.lock") if root is not None else (_INIT_TEMP / "rtx4090_gpu.lock")


@contextlib.contextmanager
def acquire_gpu_lock(
    root: Path | None = None,
    retry_sec: float = 1.0,
    stale_sec: float = 600.0,
    timeout_sec: float = 3600.0,
    *,
    label: str = "portrait-survey-solver",
    lock_path: Path | None = None,
) -> Iterator[Path]:
    """Acquire the unified RTX 4090 lock via ``showcases/showcase_gpu_lock.py``."""
    lp = Path(lock_path) if lock_path is not None else gpu_lock_path(root)
    if _canonical_gpu_lock is None:
        raise ImportError(
            "Unable to import showcases/showcase_gpu_lock.py; ensure repository showcases/ is reachable."
        )
    with _canonical_gpu_lock(
        lp,
        owner_tag=label,
        stale_seconds=stale_sec,
        poll_seconds=retry_sec,
        timeout=timeout_sec,
    ) as acquired:
        yield acquired


def gpu_lock(
    label: str = "portrait-survey-solver",
    lock_path: Path | None = None,
    *,
    root: Path | None = None,
    stale_sec: float = 600.0,
    timeout_sec: float = 3600.0,
):
    """Alias matching ``env_and_lock.gpu_lock(label=..., lock_path=...)``."""
    return acquire_gpu_lock(
        root=root,
        stale_sec=stale_sec,
        timeout_sec=timeout_sec,
        label=label,
        lock_path=lock_path,
    )


def load_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def save_png(path: Path, arr: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(arr)).save(path)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(type(o))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rel(path: Path, root: Path) -> str:
    """Root-relative POSIX path for manifests (keeps drive letters out of bundles)."""
    try:
        return Path(path).resolve().relative_to(root).as_posix()
    except ValueError:
        return Path(path).as_posix()


# ---------------------------------------------------------------- colour science
def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, None)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


_M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]])
_D65 = np.array([0.95047, 1.0, 1.08883])


def linear_rgb_to_xyz(lin: np.ndarray) -> np.ndarray:
    return lin @ _M_RGB2XYZ.T


def srgb8_to_lab(rgb8: np.ndarray) -> np.ndarray:
    xyz = linear_rgb_to_xyz(srgb_to_linear(np.asarray(rgb8, np.float64) / 255.0)) / _D65
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4 / 29)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def xy_to_cct(x: float, y: float) -> float:
    """McCamy's approximation of correlated colour temperature (K)."""
    n = (x - 0.3320) / (0.1858 - y)
    return float(449.0 * n ** 3 + 3525.0 * n ** 2 + 6823.3 * n + 5520.33)


def linear_rgb_to_cct(lin_rgb: np.ndarray) -> float:
    X, Y, Z = linear_rgb_to_xyz(np.asarray(lin_rgb, np.float64))
    s = X + Y + Z
    if s <= 1e-9:
        return float("nan")
    return xy_to_cct(X / s, Y / s)


def kelvin_to_linear_rgb(k: float) -> np.ndarray:
    """Tanner Helland blackbody fit, returned as normalised linear sRGB."""
    t = k / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * ((t - 60) ** -0.1332047592)
    g = (99.4708025861 * np.log(t) - 161.1195681661) if t <= 66 else 288.1221695283 * ((t - 60) ** -0.0755148492)
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * np.log(t - 10) - 305.0447927307)
    rgb = np.clip(np.array([r, g, b]) / 255.0, 0, 1)
    lin = srgb_to_linear(rgb)
    return lin / max(lin.max(), 1e-9)
