"""Measure the painted luminance response to the studio lights.

Each exposure is a Karma render with its own Copernicus finish. Central differences span a
visible lighting adjustment to reduce the influence of Monte Carlo noise.
A separate combination tests superposition before trusting the gradient.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from . import take
from .sitting import HEIGHT, WIDTH

# Pose name, light name, minimum probe, upper bound
LIGHTS = (
    ("key", "Key", 0.75, 12.0),
    ("rim", "Rim", 16.0, 175.0),
    ("bounce", "Book", 3.9, 55.0),
    ("rake", "Rake", 4.05, 66.0),
    ("cheek", "Apricot", 3.9, 28.0),
    ("pearl", "Pearl", 32.0, 385.0),
)
# Pose name, OpenPBR material, input, range, one-sided step
FINISHES = (
    ("skin", "Skin", "base_weight", 0.45, 1.0, 0.097),
    ("oil", "Skin", "specular_roughness", 0.21, 0.80, 0.168),
    ("linen", "Linen", "base_weight", 0.45, 1.0, 0.146),
    ("lustre", "Chestnut", "specular_weight", 0.0, 1.0, 0.22),
    ("felt", "Felt", "specular_roughness", 0.35, 0.99, 0.185),
)

BINDINGS = {k: "/Lights/" + name + ".inputs:intensity" for k, name, _, _ in LIGHTS}
BINDINGS.update({k: f"/Looks/{mat}/surface.inputs:{prop}" for k, mat, prop, *_ in FINISHES})


def exposures(params):
    base = np.array([params[k] for k in BINDINGS])
    delta = np.r_[[max(0.26 * params[k], d) for k, _, d, _ in LIGHTS], [r[-1] for r in FINISHES]]
    low = np.r_[np.zeros(len(LIGHTS)), [r[3] for r in FINISHES]]
    high = np.r_[[r[-1] for r in LIGHTS], [r[4] for r in FINISHES]]
    # A new combined exposure reserved for this edition. The earlier
    # sitting's combined exposure was used to develop the estimator.
    test = np.array([-0.28, -0.21, 0.33, 0.47, -0.24, 0.219, -0.29, 0.19, -0.22, 0.27, -0.39])
    return np.clip(
        base + delta * np.vstack((np.zeros(len(delta)), np.eye(len(delta)), -np.eye(len(delta)), test)),
        low,
        high,
    )


def read(path):
    with Image.open(path) as image:
        image.load()
        if image.size != (WIDTH, HEIGHT):
            raise ValueError(path)
        return np.asarray(image, dtype=np.float32)[:, :, :3]


def recipe(study, version, samples, levels):
    """Identify the sealed scene separately from the paint on its exposures."""
    root = Path(__file__).parent
    lighting = {
        "study": take.digest(study / "manifest.json"),
        "view": study.name,
        "houdini": version,
        "resolution": [WIDTH, HEIGHT],
        "samples": samples,
        "levels": levels.tolist(),
        "code": {p.name: take.digest(p) for p in (Path(__file__), root / "solaris.py", root / "plates.py")},
    }
    brushes = [root / "copernicus.py", *sorted((root / "brushes").glob("*.cl"))]
    return lighting, {p.name: take.digest(p) for p in brushes}


def restore(output, archives, lighting, paint, raw_names, swatches):
    """Prefer a finished set. A brush change can still reuse the raw light."""
    choice = None
    for archive in archives:
        folder = archive.parent
        try:
            data = json.loads(archive.read_text(encoding="utf8"))
            if data["lighting"] != lighting:
                continue
            raw = {name: data["files"][name] for name in raw_names}
            if choice and data.get("paint") != paint:
                continue
            if not take.match(folder, raw):
                continue
            choice = folder, raw, "light"
            if data.get("paint") == paint:
                prints = {name: data["files"][name] for name in swatches}
                if take.match(folder, prints):
                    choice = folder, raw | prints, "finished"
                    break
        except (KeyError, TypeError, ValueError, OSError):
            continue
    if choice:
        folder, files, stage = choice
        take.copy_verified(folder, output, files)
        return stage
    return "none"


def sample(husk, study, output, samples=64, *, archives=()):
    import hou
    from env_and_lock import acquire_rtx4090_lock
    from pxr import Usd

    from .copernicus import make_painting, paint
    from .solaris import render

    controls = json.loads((study / "manifest.json").read_text(encoding="utf8"))["controls"]
    levels = exposures(controls)
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    usd = output / "Exposures.usdc"
    stage = Usd.Stage.CreateNew(usd.as_posix())
    source = (study / "Portrait.usdc").resolve()
    try:
        reference = Path(os.path.relpath(source, output)).as_posix()
    except ValueError:  # On Windows the two folders can be on separate drives.
        reference = source.as_posix()
    stage.GetRootLayer().subLayerPaths = [reference]
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(len(levels))
    for col, (key, path) in enumerate(BINDINGS.items()):
        attrs = [stage.GetAttributeAtPath(path)]
        if key == "cheek" and stage.GetPrimAtPath("/Lights/Linen"):
            attrs.append(stage.GetAttributeAtPath("/Lights/Linen.inputs:intensity"))
        for attr in attrs:
            if not attr or not np.isclose(attr.Get(1), controls[key]):
                raise ValueError(f"Studio parameter mismatch for {key} at {attr}")
            for j, row in enumerate(levels, 1):
                attr.Set(float(row[col]), j)
    stage.GetRootLayer().Save()
    del stage
    hou.hipFile.clear(suppress_save_prompt=True)
    bristles = (study / "underpainting.exr").is_file()
    ext = "exr" if bristles else "png"
    lighting, finish = recipe(study, hou.applicationVersionString(), samples, levels)
    frames = list(range(1, len(levels) + 1))
    raw_names = [f"exposure.{i:04}.{ext}" for i in frames]
    swatches = [f"swatch.{i:04}.png" for i in frames]
    reused = restore(output, archives, lighting, finish, raw_names, swatches)
    elapsed = 0.0
    if reused != "finished":
        with acquire_rtx4090_lock(owner_tag="Atelier:photometry"):
            if reused == "none":
                elapsed = render(
                    husk,
                    usd,
                    "/Cameras/Portrait",
                    output / f"exposure.$F4.{ext}",
                    WIDTH,
                    HEIGHT,
                    samples,
                    frames,
                    bristles=bristles,
                )
            rop = make_painting((output / f"exposure.0001.{ext}").as_posix(), turn=study.name == "turn")
            file = rop.parent().node("Karma")
            for index in range(1, len(levels) + 1):
                file.parm("filename").set((output / f"exposure.{index:04}.{ext}").as_posix())
                rop.parm("copoutput").set((output / f"swatch.{index:04}.png").as_posix())
                paint(rop)
    print(
        f"{study.name}: {len(levels)} exposures, reused {reused}, {elapsed:.1f}s new rendering", flush=True
    )
    files = {name: take.digest(output / name) for name in raw_names + swatches}
    take.write(
        output / "levels.json",
        {
            "samples": samples,
            "husk_seconds": elapsed,
            "dials": list(BINDINGS),
            "levels": levels.tolist(),
            "lighting": lighting,
            "paint": finish,
            "files": files,
            "reused": reused,
        },
    )


def stats(array):
    return {
        "mae": float(np.mean(abs(array))),
        "rms": float(np.sqrt(np.mean(array**2))),
        "p95": float(np.percentile(abs(array), 95.0)),
    }


TILE = 32


def cells(data, size=TILE):
    h, w = data.shape[:2]
    if h % size or w % size:
        raise ValueError("Meter cells must tile the complete picture")
    return data.reshape(h // size, size, w // size, size, *data.shape[2:]).mean(axis=(1, 3))


def meter(anchor, base, gain, audit, region):
    """Estimate a small relight from mostly interior cells with a soft L1 loss.

    The instruments operate on final display RGB values, not radiance.
    Restrict large regions so that hair and paper cannot swamp the eyes and
    face. The estimate is never applied automatically.
    """
    from .regions import ID

    level = np.asarray(audit["levels"])
    n = len(LIGHTS)
    from .measure import LUMA

    start = level[0]
    start = start[:n]
    scale = 0.93 * (level[1 : 1 + n, :n] - start).diagonal()
    # Avoid hunting for a lighting solution in a hand-positioned paper edge.
    face = np.isin(
        region, [ID[k] for k in ("Cheek", "Nose", "Forehead", "Orbit", "Jaw", "Lip", "Iris", "Lid")]
    )
    hair = region == ID["Hair"]
    other = ~(hair | face | (region == 0))
    focus = cells(face) * 1.8 + cells(hair) * 0.53 + cells(other) * 0.37
    valid = (cells(region > 0) > 0.935) & (focus > 0.26)
    des = (cells(anchor - base) @ LUMA)[valid]
    a = np.column_stack([(cells(a) @ LUMA)[valid] for a in gain[:n]]) * scale
    # Increase the penalty on extremely weak, noise-dominated cells.
    amp = np.linalg.norm(a, axis=1)
    wt = focus[valid] * np.minimum(1.0, amp / 1.4)
    x = np.zeros(n)
    norm = np.asarray(wt)
    for _ in range(14):
        w2 = norm / np.sqrt(1.0 + ((a @ x - des) / 8.0) ** 2)
        x = np.linalg.solve(a.T @ (a * w2[:, None]) + np.eye(n) * 155.0, a.T @ (des * w2))
        x = np.clip(x, -1.0, 1.0)
        x = np.maximum(x, -start / scale)
    target = np.maximum(0.0, start + scale * x)
    w = wt / wt.sum()
    return {
        "cell_px": TILE,
        "count": int(valid.sum()),
        "levels": target.tolist(),
        "weighted_luma_mae_before": float(np.dot(w, np.abs(des))),
        "weighted_luma_mae_predicted": float(np.dot(w, np.abs(des - a @ x))),
    }


def local_mean(a, radius):
    """Box average with reflected borders and float64 prefix sums."""
    for axis in [0, 1]:
        w = 2 * radius + 1
        n = a.shape[axis]
        idx = np.pad(np.arange(n), (radius + 1, radius), mode="reflect")
        run = np.cumsum(np.take(a, idx, axis=axis), axis=axis, dtype="f8")
        a = (
            (np.take(run, np.arange(w, n + w), axis=axis) - np.take(run, np.arange(n), axis=axis)) / w
        ).astype("f4")
    return a


def exposure_model(swatches, levels, radius=4, epsilon=22.0):
    """Estimate the intercept and local, edge-aware RGB slopes.

    Interpolate back to the actual base on both sides of each dial,
    including a shorter side near a control limit. Each pair is an
    independent observation of approximately the same colours. Average
    the intercepts, then use that image to guide a small local regression
    of each slope on brightness. Do not supply the combined test exposure.
    """
    count = levels.shape[1]
    if len(swatches) != 1 + 2 * count or len(levels) != len(swatches):
        raise ValueError("Expected a baseline and paired exposures only")
    plus = swatches[1 : count + 1].astype("f4", copy=False)
    minus = swatches[1 + count :].astype("f4", copy=False)
    lo = np.diag(levels[1 + count :] - levels[0])
    hi = np.diag(levels[1 : count + 1] - levels[0])
    if np.min(hi - lo) <= 0.0 or np.min(hi) < 0.0 or np.max(lo) > 0.0:
        raise ValueError("Probes do not bracket the base")
    raw = (plus - minus) / (hi - lo).astype("f4")[:, None, None, None]
    intercept = swatches[0].astype("f4", copy=True)
    for row in range(count):
        intercept += minus[row] - raw[row] * np.float32(lo[row])
    intercept /= count + 1
    guide = (intercept @ np.array([0.299, 0.587, 0.114], "f4"))[..., None]

    def box(x):
        return local_mean(x, radius)

    mean = box(guide)
    denom = box(guide**2) - mean**2 + epsilon**2
    fitted = np.empty_like(raw)
    for i, signal in enumerate(raw):
        center = box(signal)
        scale = (box(guide * signal) - mean * center) / denom
        fitted[i] = box(scale) * guide + box(center - scale * mean)
    return intercept, raw, fitted


def response(output):
    meta = json.loads((output / "levels.json").read_text(encoding="utf8"))
    levels = np.array(meta["levels"])
    n = len(BINDINGS)
    if meta.get("dials") != list(BINDINGS) or levels.shape != (2 * n + 2, n):
        raise ValueError("Unexpected set of exposure dials")

    def swatch(i):
        return read(output / f"swatch.{i:04}.png")

    # Open the combined test only after the model is fitted.
    train = np.array([swatch(i) for i in range(1, 2 * n + 2)])
    model, raw, gain = exposure_model(train, levels[:-1])
    held = swatch(len(levels))
    dials = levels[-1] - levels[0]
    fixed = model - held
    error = fixed + np.tensordot(dials, gain, axes=1)
    single = train[0] - held
    gradient = np.tensordot(dials, raw, axes=1)
    if (output / "exposure.0001.exr").is_file():
        from . import plates

        mask = plates.coverage(output / "exposure.0001.exr")[:, :, 0] > 0.5
    else:
        with Image.open(output / "exposure.0001.png") as image:
            mask = np.asarray(image)[:, :, 3] > 127
    luma = gain @ np.array([0.299, 0.587, 0.114], np.float32)
    variants = {
        "prediction": error,
        "unchanged": fixed,
        "raw_prediction": single + gradient,
        "raw_unchanged": single,
        "raw_from_intercept": fixed + gradient,
    }
    audit = {
        "samples": meta["samples"],
        "husk_seconds": meta["husk_seconds"],
        "studio_dials": meta["dials"],
        "levels": levels.tolist(),
        "model": "paired intercept, locally affine luminance guide, radius 4, epsilon 22",
        **{k: stats(v[mask]) for k, v in variants.items()},
    }
    for size in (4, 8, 16, TILE, 64):
        audit[f"cells_{size}"] = {k: stats(cells(v, size)) for k, v in variants.items()}
    return model, gain, raw, luma, audit


def field_report(levels, gain, labels):
    """Contrast across each measured interval, for each populated region."""
    from .measure import LUMA
    from .regions import NAMES

    n = len(BINDINGS)
    rows = []
    values = np.array(levels)
    spans = (values[1 : 1 + n] - values[n + 1 : 1 + 2 * n]).diagonal()
    for i, key in enumerate(BINDINGS):
        value = gain[i] @ LUMA
        for j, name in enumerate(NAMES[1:], 1):
            selected = labels == j
            if not selected.any():
                continue
            mean = float(value[selected].mean())
            rows.append(
                {
                    "dial": key,
                    "region": name,
                    "mean_luma_per_unit": mean,
                    "span": float(spans[i]),
                    "delta_luma": mean * float(spans[i]),
                }
            )
    return rows


def appearance_observations(anchor, base, gain, levels, labels):
    """Meter colour differences in the interiors of independently lit surfaces.

    Every observation is averaged within a 32px square then masked to one
    projected material region. Reject tiny slivers and cells straddling a
    silhouette. Ignore weak indirect material cross-talk in the fit. The
    original unfiltered responses are retained for independent analysis.
    """
    from .regions import ID, NAMES

    blocks = []
    area = {
        "Cheek": 1.52,
        "Nose": 0.92,
        "Forehead": 1.38,
        "Orbit": 1.04,
        "Jaw": 1.44,
        "Lip": 1.39,
        "Iris": 1.12,
        "Brows": 0.4,
        "Ear": 0.74,
        "Neck": 0.65,
        "Hair": 0.41,
        "Felt": 0.33,
        "Tweed": 0.24,
        "Shirt": 0.45,
        "Collar": 0.67,
        "Knot": 0.18,
    }
    support = {
        "skin": ("Cheek", "Nose", "Forehead", "Orbit", "Jaw", "Lip", "Ear", "Neck"),
        "linen": ("Collar", "Shirt"),
        "lustre": ("Hair",),
        "felt": ("Felt",),
    }
    support["oil"] = support["skin"]
    # Avoid strong stylised edges. At small sites such as the iris, require
    # enough samples for a mean rather than a whole foreground cell.
    near = cells(labels > 0) > 0.955
    levels = np.array(levels)
    n = len(BINDINGS)
    span = (levels[1 : 1 + n] - levels[n + 1 : 1 + 2 * n]).diagonal()
    for label in NAMES:
        if label not in area:
            continue
        take = labels == ID[label]
        if not take.any():
            continue
        f = cells(take)
        ok = (f > (0.146 if label in ("Iris", "Ear") else 0.47)) & near
        if not ok.any():
            continue

        def read(x, take=take, ok=ok, f=f):
            return cells(np.where(take[..., None], x, 0.0))[ok] / f[ok, None]

        b = read(anchor - base)
        a = np.stack(
            [
                read(x) if label in support.get(k, (label,)) else np.zeros_like(b)
                for k, x in zip(BINDINGS, gain)
            ],
            axis=-1,
        )
        # Half a code value of total effect over the entire probe is
        # indistinguishable from brush/Monte-Carlo noise for fitting here.
        a *= np.linalg.norm(a * span, axis=1, keepdims=True) > 0.91
        blocks.append((label, a, b, f[ok] * area[label]))
    return levels, blocks


def recommend(observations):
    """Joint bounded fit. Share material weights and allow separate light levels."""
    nl = len(LIGHTS)
    n = len(BINDINGS)
    count = len(observations)
    width = count * nl + n - nl

    def columns(t):
        return np.r_[t * nl : (t + 1) * nl, count * nl : width]

    base = np.zeros(width)
    lo = base.copy()
    hi = base.copy()
    prior = base.copy()
    factors = []
    for t, (levels, blocks) in enumerate(observations):
        idx = columns(t)
        if t and not np.allclose(base[count * nl :], levels[0, nl:]):
            raise ValueError("Material controls differ across sittings")
        base[idx] = levels[0]
        lo[idx] = levels[1 + n : 1 + n * 2].diagonal()
        hi[idx] = levels[1 : 1 + n].diagonal()
        prior[idx] = (hi[idx] - lo[idx]) * 0.5
        for label, a, b, w in blocks:
            mat = np.zeros((*a.shape[:2], width))
            mat[:, :, idx] = a
            factors.append((mat, b, w))
    a, b, w = (np.concatenate(z) for z in zip(*factors))
    # Projected coordinate descent solves the bounded problem at each
    # reweighting, including controls that start at an endpoint.
    x = np.zeros(width)
    for _ in range(12):
        err = np.linalg.norm(a @ x - b, axis=1)
        weight = np.repeat(w / np.sqrt(1.0 + (err / 14.0) ** 2), 3)
        design = a.reshape(-1, width)
        gram = design.T @ (weight[:, None] * design) + np.diag(720.0 / prior**2)
        rhs = design.T @ (b.ravel() * weight)
        for _ in range(18):
            for j in range(width):
                step = (rhs[j] - gram[j] @ x) / gram[j, j]
                x[j] = np.clip(x[j] + step, lo[j] - base[j], hi[j] - base[j])

    def score(r):
        return float(np.average(np.mean(abs(r), axis=1), weights=w))

    recommendation = [dict(zip(BINDINGS, map(float, (base + x)[columns(t)]))) for t in range(count)]
    return {
        "observations": len(a),
        "weighted_rgb_mae": score(b),
        "predicted_rgb_mae": score(b - a @ x),
        "candidate": recommendation,
    }
