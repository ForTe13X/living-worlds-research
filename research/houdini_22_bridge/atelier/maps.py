"""Write named numerical fields and verify every channel after EXR reordering."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import sitting
from .sensitivity import Sites, positions


def exr(file, channels):
    import OpenImageIO as oi

    file = Path(file)
    file.parent.mkdir(exist_ok=True, parents=True)
    grid = np.ascontiguousarray(np.stack(list(channels.values()), axis=-1), dtype=np.float32)
    if not np.isfinite(grid).all():
        raise ValueError(f"Invalid values for {file}")
    h, w, n = grid.shape
    spec = oi.ImageSpec(w, h, n, oi.FLOAT)
    spec.channelnames = tuple(channels)
    spec.attribute("compression", "zip")
    spec.attribute("ImageDescription", "Rebel Muse numerical fields. See survey_manifest.json for units.")
    writer = oi.ImageOutput.create(file.as_posix())
    if not writer or not writer.open(file.as_posix(), spec):
        raise OSError(file)
    try:
        if not writer.write_image(grid):
            raise OSError(writer.geterror())
    finally:
        writer.close()
    reader = oi.ImageInput.open(file.as_posix())
    if not reader:
        raise OSError(file)
    try:
        names = list(reader.spec().channelnames)
        verify = reader.read_image()
        for i, name in enumerate(channels):
            if not np.array_equal(verify[:, :, names.index(name)], grid[:, :, i]):
                raise ValueError(f"EXR verification failed for {file.name} {name}")
    finally:
        reader.close()
    return names


def components(prefix, data, keys):
    if data.shape[-1] != len(keys):
        raise ValueError(prefix)
    return {prefix + k: data[..., i] for i, k in enumerate(keys)}


def geometry(folder, stage, data, lens, coverage, labels):
    row, col, uv, world = positions(data, lens)
    sites = Sites(stage, data, row, col)
    n = sites.normals(stage, world)
    depth = data["depth_mm"]
    curve = np.zeros_like(depth, bool)
    curve[row, col] = ~sites.mesh
    good = data["object_id"] > 0
    normals = np.zeros((*good.shape, 3), np.float32)
    normals[row, col] = n
    coverage = coverage.astype("f4")
    grid = folder / "maps"
    shapes = exr(
        grid / "surface.exr",
        {
            "object_id": data["object_id"],
            "element": data["element"],
            "u": data["weights"][:, :, 0],
            "v": data["weights"][:, :, 1],
            "curve": curve,
            "depth_mm": depth,
            "hit": good,
        },
    )
    axes = exr(grid / "normal.exr", components("N.", normals, "xyz"))
    regions = exr(grid / "regions.exr", {"region": labels, "hit": good, "coverage": coverage})
    np.savez_compressed(
        folder / "Projection.npz", **data, curve=curve, normal=normals, coverage=coverage, region=labels
    )
    # A useful visibility cross-check against the actual antialiased opacity.
    covered = coverage > 0.5
    key = covered | good
    proj = sitting.project(world, lens)[0] - uv
    tri = sites.mesh
    gap = (world - sites.usd(stage))[tri]
    check = {
        "rays": int(good.size),
        "hits": int(good.sum()),
        "curves": int(curve.sum()),
        "meshes": int(tri.sum()),
        "alpha_covered": int(covered.sum()),
        "alpha_agreement": float((covered == good).mean()),
        "alpha_iou": float((good & covered).sum() / key.sum()),
        "backprojection_max_px": float(np.linalg.norm(proj, axis=1).max()),
        "mesh_interpolation_max_mm": float(np.linalg.norm(gap, axis=1).max()),
    }
    index = []
    for j, path in enumerate(data["paths"]):
        obj = {"id": j, "path": str(path), "pixels": int((data["object_id"] == j).sum())}
        if j:
            prim = stage.GetPrimAtPath(str(path))
            link = prim.GetRelationship("material:binding").GetTargets()
            obj.update(type=str(prim.GetTypeName()), material=str(link[0]) if link else "")
        index.append(obj)
    (folder / "Objects.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf8")
    return check, {"surface": shapes, "normal": axes, "regions": regions}


def optical(
    folder, delta, reference, render, trace, groom, first, second, gap, tracks, errors, **directions
):
    fields = {}

    def save(name, channels):
        fields[name] = exr(folder / "maps" / (name + ".exr"), channels)

    flow_names = ("cos2", "sin2", "coherence", "wavelength_px", "strength")
    save(
        "flow",
        dict(
            **components("anchor.", first, flow_names),
            **components("render.", second, flow_names),
            trace=trace,
            groom=groom,
            angle_deg=gap,
        ),
    )
    save(
        "comparison",
        dict(deltaE00=delta, **components("diff.", render - reference, "rgb"), held_motion_error_px=errors),
    )
    if directions:
        save(
            "fibres",
            dict(
                **components(
                    "fibre.", directions["tangent_flow"], ["cos2", "sin2", "coherence", "coverage"]
                ),
                angle_deg=directions["tangent_deg"],
            ),
        )
    nearest = tracks["nearest_px"]
    save(
        "registration",
        dict(
            **components("shift.", tracks["anchor_to_render_px"], "xy"),
            support=tracks["support"],
            nearest_px=np.where(np.isfinite(nearest), nearest, -1.0),
            scatter_px=tracks["scatter_px"],
        ),
    )
    np.savez_compressed(
        folder / "Comparison.npz",
        **tracks,
        **directions,
        deltaE00=delta,
        trace=trace,
        anchor_flow=first,
        render_flow=second,
        angle_deg=gap,
        held_error_px=errors,
    )
    return fields
