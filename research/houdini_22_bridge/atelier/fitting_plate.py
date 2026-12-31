# SPDX-License-Identifier: MIT
"""Expose and measure the full figure through one camera on a 1024 by 1536 grid."""

from __future__ import annotations

import shutil
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import fittings
from .forms import project

GRID = (1024, 1536)
SECTIONS = {"Standing": {"waist": 542, "hip": 745}, "Walking": {"waist": 558, "hip": 758}}


def crossings(vertices, counts, indices, y):
    """Intersect a scan line with the projected garment. Close each face separately."""
    corners = vertices[indices, :2]
    after = np.roll(corners, -1, axis=0)
    end = np.cumsum(counts)
    after[end - 1] = corners[end - counts]
    cut = (corners[:, 1] > y) != (after[:, 1] > y)
    a = corners[cut]
    b = after[cut]
    return a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])


def dressed(prim, skin, query, weights, time=1.0):
    """Apply all active dense and sparse offsets before skinning, as in the film."""
    from pxr import UsdSkel, Vt

    points = prim.GetAttribute("points").Get()
    api = UsdSkel.BindingAPI(prim)
    targets = api.GetBlendShapeTargetsRel().GetTargets()
    if targets:
        deformed = np.array(points)
        for key, path in zip(api.GetBlendShapesAttr().Get(), targets, strict=True):
            weight = weights[key]
            if not weight:
                continue
            shape = UsdSkel.BlendShape.Get(prim.GetStage(), path)
            indices = shape.GetPointIndicesAttr().Get()
            selected = slice(None) if indices is None else np.asarray(indices)
            deformed[selected] += weight * np.asarray(shape.GetOffsetsAttr().Get())
        points = Vt.Vec3fArray.FromNumpy(deformed)
    if not query.ComputeSkinnedPoints(skin, points, time):
        raise ValueError(f"Unbound geometry at {prim.GetPath()}")
    return np.asarray(points)


def measure(stage, path, view, projection):
    from pxr import Usd, UsdGeom, UsdSkel

    actor = stage.GetPrimAtPath(path)
    rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
    query = cache.GetSkelQuery(rig)
    anim = query.GetAnimQuery()
    weights = dict(zip(anim.GetBlendShapeOrder(), anim.ComputeBlendShapeWeights(1.0), strict=True))
    skin = query.ComputeSkinningTransforms(1.0)
    world = np.asarray(rig.ComputeLocalToWorldTransform(1.0))
    names = rig.GetJointNamesAttr().Get()
    positions = np.asarray(query.ComputeJointSkelTransforms(1.0))[:, 3, :]
    joints = project(positions @ world, view, projection, GRID)
    clip = world @ view @ projection
    low = np.full(2, np.inf)
    high = -low
    floor = {}
    chin = None
    rows = SECTIONS[actor.GetName()]
    extents = {y: [] for y in rows.values()}
    for prim in Usd.PrimRange(actor):
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.BasisCurves)):
            continue
        points = dressed(prim, skin, cache.GetSkinningQuery(prim), weights)
        # Same convention as continuity.project, without a padded array or
        # intermediate camera-space copy for each large mesh.
        v = points @ clip[:3] + clip[3]
        if np.any(v[:, 3] <= 0):
            raise ValueError("Geometry passed behind the lens")
        xy = (0.5 + v[:, :2] / v[:, 3:] * [0.5, -0.5]) * GRID
        low = np.minimum(low, xy.min(0))
        high = np.maximum(high, xy.max(0))
        name = prim.GetName()
        if name == "Mask":
            chin = round(float(xy[:, 1].max()), 3)
        if name.startswith(("StackedHeel", "Outsole")):
            floor[name] = round(float(1000 * (points @ world[:3, 1] + world[3, 1]).min()), 6)
        if name.startswith(("Waistcoat", "Blouse", "TailoredSerge")):
            mesh = UsdGeom.Mesh(prim)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            for y, edges in extents.items():
                edges.extend(crossings(xy, counts, indices, y))
    if len(names) != 104 or not (np.all(low > 0) and np.all(high < GRID)):
        raise ValueError(f"Incomplete figure at {path}")
    for side in "RL":
        if abs(min(floor[part + side] for part in ("Outsole", "StackedHeel"))) > 0.1:
            raise ValueError(f"Boot missed its mark at {path}")
    if chin is None:
        raise ValueError(f"Missing face in {path}")
    if not all(extents.values()):
        raise ValueError(f"Missing garment across a measuring line on {path}")
    return {
        "bounds": np.round(np.r_[low, high], 3).tolist(),
        "chin": chin,
        "waist_to_hip": round(float(np.ptp(extents[rows["waist"]]) / np.ptp(extents[rows["hip"]])), 6),
        "soles_mm": floor,
        "joints": dict(zip(names, np.round(joints, 4).tolist(), strict=True)),
        "garment": {
            label: {
                "row": y,
                "edges": np.round([min(extents[y]), max(extents[y])], 3).tolist(),
                "width": round(float(np.ptp(extents[y])), 3),
            }
            for label, y in rows.items()
        },
    }


def registration(stage):
    from pxr import UsdGeom

    lens = UsdGeom.Camera.Get(stage, fittings.CAMERA).GetCamera(1.0)
    view = np.asarray(lens.frustum.ComputeViewMatrix())
    projection = np.asarray(lens.frustum.ComputeProjectionMatrix())
    return {
        "grid": GRID,
        "view": view.tolist(),
        "projection": projection.tolist(),
        "figures": {
            path.split("/")[-1]: measure(stage, path, view, projection)
            for path in (fittings.STILL, fittings.STRIDE)
        },
    }


def readout(stage):
    """Houdini button callback. Always measure the currently displayed geometry."""
    data = registration(stage)
    lines = ["Studio camera on the 1024 × 1536 study grid"]
    for label, item in data["figures"].items():
        m = item["garment"]
        cranial = "Hat" if label == "Walking" else "Crown"
        lines.extend(
            [
                "",
                label,
                f"{cranial} at {item['bounds'][1]:.1f} px    Chin at {item['chin']:.1f} px",
                f"Waist {m['waist']['width']:.1f} px    Hip {m['hip']['width']:.1f} px",
                f"Waist across {item['waist_to_hip']:.1%} of hip width",
            ]
        )
    return "\n".join(lines)


def publish(folder, args, husk, lock):
    import hou
    from PIL import Image

    from . import copernicus, live, muse_balance, passante, plates, solaris, take

    actor = passante.using(folder, args.avatar)
    if args.painting is not None:
        expected = actor.get("study_sha256")
        with Image.open(args.painting) as study:
            if study.format != "PNG" or study.size != GRID or study.n_frames != 1:
                raise ValueError("Use the original 1024 by 1536 figure study")
        if expected != take.digest(args.painting):
            raise ValueError("Painting and fitting room use different figure studies")
        shutil.copyfile(args.painting, folder / "Study.png")
        if take.digest(folder / "Study.png") != expected:
            raise ValueError("Figure study changed during publication")
    fit = muse_balance.published(actor) | fittings.for_view(args.view, args.adjustments)
    from . import muse_ink

    live.package_sources(
        folder,
        [
            *muse_ink.SOURCES,
            "portrait_lamps",
            "fittings",
            "fitting_plate",
            "mannequin",
            "muse_motion",
            "muse_fit",
            "muse_performance",
            "muse_balance",
        ],
    )
    shutil.copyfile(Path(__file__).with_name("Fittings.md"), folder / "Notes.md")
    camera = fittings.CAMERAS[args.view]
    width, height = args.width, fittings.print_height(args.width, args.view)
    node = fittings.graph(
        folder, width, args.samples, not args.stage, cpu=args.cpu, adjustments=fit, view=args.view
    )
    solaris.save_stage(node, folder / "Room.usdc")
    data = registration(node.stage())
    take.write(folder / "Registration.json", data)
    hou.hipFile.save(save_to_recent_files=False)
    print("Two wardrobe and camera checks passed", flush=True)
    with nullcontext() if args.cpu else lock(owner_tag="Fittings"):
        solaris.render(
            husk,
            folder / "Room.usdc",
            camera,
            folder / "Exposure.exr",
            width,
            height,
            args.samples,
            threads=args.threads,
            cpu=args.cpu,
        )
        for layer in take.painted_fields()[1:]:
            plates.read(folder / "Exposure.exr", layer, width, height)
        dest = copernicus.make_painting(
            "$HIP/Exposure.exr",
            "$HIP/Tailoring.png",
            film=args.view == "full",
            turn=args.view == "turn",
            brush_rows=args.brush_rows,
        )
        copernicus.paint(dest)
    hou.hipFile.save(save_to_recent_files=False)
    with Image.open(folder / "Tailoring.png") as im:
        if im.size != (width, height) or np.std(np.asarray(im)[..., :3]) < 1:
            raise ValueError("Empty or incorrectly sized garment print")
    return {
        "study": "fittings",
        "width": width,
        "height": height,
        "camera": camera,
        "scene": "Fittings.hiplc",
        "detail": "Stage" if args.stage else "Hero",
        "engine": "cpu" if args.cpu else "xpu",
        "samples": args.samples,
        "brush_rows": args.brush_rows,
        "cast": take.digest(args.avatar / "manifest.json"),
        "fit": fit,
    }
