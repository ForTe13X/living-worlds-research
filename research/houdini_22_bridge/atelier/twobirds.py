"""Measure framing and the two representations of the bird on the saved stage.

Use the surface address at the pivot of the pattern, independently of
where the camera was intended to point. Units here are metres and pixels.
"""

from __future__ import annotations

import csv

import numpy as np
from pxr import Usd, UsdGeom

from . import clearance, enamel, expose, lotus
from .matchcut import at_uv


def project(camera, t, points, width):
    matrix = np.asarray(camera.GetLocalTransformation(t))
    aspect = camera.GetHorizontalApertureAttr().Get(t) / camera.GetVerticalApertureAttr().Get(t)
    focus, diameter, scale = expose.lens(camera, t)
    q = (points - matrix[3, :3]) @ matrix[:3, :3].T
    depth = -q[:, 2]
    if (depth <= 0.0).any() or abs(aspect - expose.ASPECT) > 0.0001:
        raise ValueError("Check camera clipping and gate")
    uv = q[:, :2] * [1.0, -1.0] * scale / depth[:, None]
    uv += np.array([0.5, 0.5 / aspect])
    blur = diameter * abs(1.0 - focus / depth)
    return uv * width, blur * width


def dressing(stage):
    """Plan-view limits of the dressed stone, including the radii of the curves."""
    ground = stage.GetPrimAtPath("/Set/Stone")
    if not ground:
        raise ValueError("The shot has no slate")
    leaves = {}
    stone = None
    for part in ground.GetChildren():
        name = part.GetName()
        if name == "Top":
            stone = np.asarray(UsdGeom.Mesh(part).GetPointsAttr().Get())[:, ::2]
            continue
        if not name.startswith(("Ginkgo_", "Stem_", "Veins_")):
            continue
        geom = UsdGeom.PointBased(part)
        points = np.asarray(geom.GetPointsAttr().Get())[:, ::2]
        pad = 0.0
        if part.IsA(UsdGeom.BasisCurves):
            pad = 0.5 * max(UsdGeom.BasisCurves(part).GetWidthsAttr().Get())
        leaves[name] = (points.min(0) - pad, points.max(0) + pad)
    if not leaves or stone is None:
        raise ValueError("Incomplete stone layer")
    return stone.min(0), stone.max(0), leaves


def clearance_stone(stage, film):
    """Conservative plan-view distance from moving ceramic to set dressing."""
    lo, hi = film.envelope()
    return dict(intervals=len(lo), **ground_gaps(dressing(stage), lo, hi))


def ground_gaps(table, lo, hi):
    lower, upper, leaves = table
    limits = np.minimum(lo.reshape(-1, 2).min(0) - lower, upper - hi.reshape(-1, 2).max(0))
    nearest = {}
    for name, (a, b) in leaves.items():
        separation = np.maximum(0.0, np.maximum(a - hi, lo - b))
        nearest[name] = float(np.linalg.norm(separation, axis=-1).min())
    key = min(nearest, key=nearest.get)
    if limits.min() <= 0.0 or nearest[key] <= 0.0:
        raise ValueError(f"Inspect shard clearance at {key} and the edge of the stone")
    return {
        "ground_edge_mm": float(limits.min() * 1000.0),
        "nearest": key,
        "leaf_gap_mm": nearest[key] * 1000.0,
    }


def edge_chips(stage, folder, film, camera, times, width):
    """Read back every contact, including the first and last shutter samples."""
    from . import porcelain_sound, spall

    contacts, _ = porcelain_sound.events(folder / "Kiln")
    onset = {(film.surface.names[j], tick): seconds * 24.0 + 0.5 for seconds, tick, j, *_ in contacts}
    owner = {name: j for j, name in enumerate(film.surface.names)}
    lo, hi = [], []
    first = np.inf
    floor = np.inf
    peak = 0.0
    margin = np.inf
    for child in stage.GetPrimAtPath(spall.ROOT).GetChildren():
        mesh = UsdGeom.Mesh(child)
        tick = child.GetCustomDataByKey("contactTick")
        birth = onset[(child.GetName(), tick)]
        visible = mesh.GetVisibilityAttr()
        if (
            tick < film.hit
            or visible.GetTimeSamples() != [1.0, birth]
            or visible.Get(1.0) != "invisible"
            or visible.Get(birth) != "inherited"
        ):
            raise ValueError(f"Incorrect edge chip release at {child.GetPath()}")
        first = min(first, birth)
        attr = mesh.GetPointsAttr()
        keys = attr.GetTimeSamples()
        if len(keys) < 2 or keys != [birth] + [t for t in times if birth < t <= keys[-1]]:
            raise ValueError(f"Missing chip exposure at {child.GetPath()}")
        p = np.array([np.asarray(attr.Get(t)) for t in keys]).reshape(len(keys), -1, len(spall.PATTERN), 3)
        points = film.world(tick)
        source = film.fit.owner == owner[child.GetName()]
        edge = points[source & (points[:, 1] < 0.00065), ::2]
        start = p[0, ..., ::2]
        distance = np.linalg.norm(start.mean(1)[:, None] - edge, axis=-1)
        if not len(edge) or (distance.min(1) > np.linalg.norm(np.ptp(start, axis=1), axis=-1)).any():
            raise ValueError(f"Detached chip origin at {child.GetPath()}")
        bottom = p[..., 1].min(2)
        if not np.isfinite(p).all() or bottom.min() < 0.0 or bottom[[0, -1]].max() > spall.FLOOR + 1.0e-7:
            raise ValueError(f"Check chip seating at {child.GetPath()}")
        floor = min(floor, float(bottom.min()))
        peak = max(peak, float(bottom.max()))
        # Linear point interpolation remains inside these swept bounds.
        lo.append(p[..., ::2].min((0, 2)))
        hi.append(p[..., ::2].max((0, 2)))
        for t in times:
            if t < birth:
                continue
            uv, _ = project(camera, t, np.asarray(attr.Get(t)) + lotus.CENTRE, width)
            margin = min(margin, uv.min(), ([width, width * 5 // 12] - uv).min())
    lower, upper = np.vstack(lo), np.vstack(hi)
    return dict(
        grains=len(lower),
        contacts=len(lo),
        first_frame=first,
        floor_mm=floor * 1000.0,
        peak_mm=peak * 1000.0,
        margin_px=float(margin),
        **ground_gaps(dressing(stage), lower, upper),
    )


def survey(folder, width, shutter):
    from . import seating, spall

    stage = Usd.Stage.Open(str(folder / "Theatre.usdc"))
    camera = UsdGeom.Camera.Get(stage, lotus.CAMERA)
    film = expose.Flight(folder / "Kiln")
    cloth = expose.Silk(folder / "Brocade")
    silk = UsdGeom.Mesh.Get(stage, "/Set/Sash")
    centre = np.asarray(UsdGeom.Xform.Get(stage, "/Set").GetLocalTransformation())[3, :3]
    wing, thread = at_uv(silk, enamel.WING, enamel.SELVEDGE)
    a, b = cloth.poses.shape[1:3]
    before = UsdGeom.Xform.Get(stage, "/Set/Before")
    after = UsdGeom.Xform.Get(stage, "/Set/After")
    whole = UsdGeom.Xform.Get(stage, "/Set/Before/Whole")
    jar = UsdGeom.Mesh.Get(stage, "/Set/Before/Whole/Celadon")
    pivot, ink = at_uv(jar, 0.5, enamel.SHOULDER / enamel.HEIGHT)
    bird = ink @ np.asarray(jar.GetPointsAttr().Get())[pivot]
    shell = np.vstack(
        [np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get()) for p in whole.GetPrim().GetChildren()]
    )
    pieces = [UsdGeom.Xform.Get(stage, "/Set/After/" + name) for name in film.surface.names]
    if not np.allclose(centre, lotus.CENTRE, rtol=0.0, atol=1.0e-6):
        raise ValueError("Invalid shooting origin")
    cut = {}
    rows = []
    error = 0.0
    times = expose.exposures(shutter)
    poses = iter(seating.poses(film, times))
    peak_lift = 0.0
    floor_bound = np.inf
    previous = None
    for t in times:
        first = t < expose.FIRST_DROP - 0.5
        intact = t < 79.5
        whole_visible = before.GetVisibilityAttr().Get(t) == "inherited"
        shards_visible = after.GetVisibilityAttr().Get(t) == "inherited"
        if whole_visible != (not first and intact) or shards_visible == intact:
            raise ValueError(f"Double exposure or missing piece at {t}")
        p = np.asarray(silk.GetPointsAttr().Get(t))
        grid = p.reshape(2 * a - 1, 2 * b - 1, 3)
        shift = np.max(abs(grid[::2, ::2] - cloth.sample(t)))
        slope, _ = clearance.grid(grid)
        if shift > 1.5e-7 or p[:, 1].min() < 0.0:
            raise ValueError(f"Incorrect silk motion at {t}")
        row = {
            "frame": t,
            "tick": None if first else float(expose.tick(t)),
            "silk_cosine": slope,
            "knot_error_um": shift * 1.0e6,
            "gap_mm": None,
            "floor_mm": None,
            "margin_px": None,
            "bird_x_px": None,
            "bird_y_px": None,
            "blur_px": None,
        }
        if first:
            motif = thread @ p[wing]
        else:
            if intact:
                m = np.asarray(whole.GetLocalTransformation(t))
                motion = m[:3, :3]
                offset = m[3, :3]
                i, u = expose.indices(row["tick"], len(film.path))
                target = (1.0 - u) * film.path[i] + u * film.path[i + 1]
                error = max(error, np.max(abs(motion - film.whole)), np.max(abs(offset - target)))
                q = shell @ motion + offset
                motif = bird @ motion + offset
            else:
                m = np.array([np.asarray(xf.GetLocalTransformation(t)) for xf in pieces])
                key, offset, rotation, _, lift = next(poses)
                if key != t:
                    raise ValueError("Shutter and fracture clocks disagree")
                peak_lift = max(peak_lift, float(lift.max()))
                error = max(error, np.max(abs(m[:, :3, :3] - rotation)), np.max(abs(m[:, 3, :3] - offset)))
                actual = (m[:, 3, :3], m[:, :3, :3])
                if previous is not None and round(previous[0]) == round(t):
                    mid = 0.5 * (previous[0] + t)
                    sample = np.array([np.asarray(xf.GetLocalTransformation(mid)) for xf in pieces])
                    middle = (sample[:, 3, :3], sample[:, :3, :3])
                    bound = seating.lowest(film.fit, previous[1], actual, middle)
                    floor_bound = min(floor_bound, float(bound.min()))
                    if floor_bound < 0.0:
                        raise ValueError(f"Shard passes through the slate near {mid}")
                previous = (t, actual)
                q = film.fit.points(*actual)
            uv, _ = project(camera, t, q + centre, width)
            row.update(
                floor_mm=1000.0 * q[:, 1].min(),
                gap_mm=1000.0 * (q[:, 2].min() - p[:, 2].max()),
                margin_px=min(uv.min(), ([width, width * 5 // 12] - uv).min()),
            )
            if row["margin_px"] <= 0.0 or row["floor_mm"] < 0.0 or row["gap_mm"] <= 0.0:
                raise ValueError(f"Bad pose {row}")
        if intact:
            uv, blur = project(camera, t, motif[None] + centre, width)
            row.update(bird_x_px=uv[0, 0], bird_y_px=uv[0, 1], blur_px=blur[0])
            if t in (48, 49):
                cut[t] = uv[0]
        rows.append(row)
    miss = np.linalg.norm(cut[48] - cut[49])
    if error > 1.0e-8 or miss > width * 0.002:
        raise ValueError(f"Incorrect shard transforms ({error}) or cut ({miss} pixels)")
    with (folder / "Exposure.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {
        "stone": clearance_stone(stage, film),
        "count": len(rows),
        "match_px": float(miss),
        "max_transform_error": float(error),
        "shutter_lift_mm": peak_lift * 1000.0,
    }
    if stage.GetPrimAtPath(spall.ROOT):
        metrics["spall"] = edge_chips(stage, folder, film, camera, times, width)
    for key in ("silk_cosine", "knot_error_um", "gap_mm", "floor_mm", "margin_px", "blur_px"):
        data = [r[key] for r in rows if r[key] is not None]
        metrics[key] = [float(min(data)), float(max(data))]
    metrics["shutter_floor_mm"] = min(metrics["floor_mm"][0], floor_bound * 1000.0)
    return metrics
