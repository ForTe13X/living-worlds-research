# SPDX-License-Identifier: MIT
"""Read the posed Muse directly from a Solaris take without lighting or a GPU.

Use the same eight garment IDs as the full-figure survey. The pinhole model
measures visible geometry on the performer. It deliberately ignores the set,
paint, material opacity, motion blur and depth of field.
"""

from __future__ import annotations

import numpy as np

from . import fitting_plate, rays, sitting

REGIONS = (
    "warm_backdrop",
    "skin",
    "hair",
    "fedora",
    "linen_shirt",
    "tweed_vest",
    "polka_tie",
    "tweed_trousers",
    "oxblood_brogues",
)


def region(group, part):
    """Only the component's own names are accepted. A new prop needs a decision."""
    heads = {"Face": 1, "Hair": 2, "Fedora": 3, "Necktie": 6}
    if group in heads:
        return heads[group]
    if group == "Wardrobe":
        if part.startswith(("Left", "Right", "Neck")):
            return 1
        if part.startswith(("Blouse", "Lawn", "Fell", "Cuff", "Sleeve", "Collar", "PointStitch", "Yoke")):
            return 4
        if part.startswith(("Silk", "FourInHand")):
            return 6
        if part.startswith(
            (
                "HemFacing",
                "Tailored",
                "WaistExtension",
                "BrassTab",
                "Fly",
                "Fork",
                "Pocket",
                "Jetting",
                "HornButtons",
                "BeltCarrier",
            )
        ):
            return 7
        if part.startswith(
            (
                "Outsole",
                "Shank",
                "WeltStitches",
                "Stacked",
                "Heel",
                "Balmoral",
                "Throat",
                "Binding",
                "TopStitch",
                "Stocking",
                "Wing",
                "Quarter",
                "Counter",
                "Brogue",
                "Eye",
                "Facing",
                "CrossLacing",
                "Bow",
                "Ends",
                "Aglets",
            )
        ):
            return 8
        if part.startswith(
            (
                "Armscye",
                "Waistcoat",
                "Opening",
                "Wool",
                "Point",
                "RearHem",
                "SideSeam",
                "Welt",
                "WaistTab",
                "TabEdge",
                "Cinch",
                "Horn",
            )
        ):
            return 5
    raise ValueError(f"Unmapped Muse surface {group}/{part}")


def capture(stage, camera_path, actors, time, size):
    """Resolve the selected clothing, morphs and binding, then shoot both figures together."""
    from pxr import Usd, UsdGeom, UsdSkel

    lens = UsdGeom.Camera.Get(stage, camera_path).GetCamera(time).frustum
    optics = sitting.Pinhole.from_usd(lens.ComputeViewMatrix(), lens.ComputeProjectionMatrix(), size)
    atlas = rays.SurfaceMap(optics)
    categories = [0]
    owners = [0]
    for index, path in enumerate(actors, 1):
        actor = stage.GetPrimAtPath(path)
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
        rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
        query = cache.GetSkelQuery(rig)
        anim = query.GetAnimQuery()
        weights = dict(zip(anim.GetBlendShapeOrder(), anim.ComputeBlendShapeWeights(time), strict=True))
        skin = query.ComputeSkinningTransforms(time)
        world = np.asarray(rig.ComputeLocalToWorldTransform(time))
        for prim in Usd.PrimRange(actor):
            if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.BasisCurves)):
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility(time) == UsdGeom.Tokens.invisible:
                continue
            points = fitting_plate.dressed(prim, skin, cache.GetSkinningQuery(prim), weights, time)
            world_mm = 1000.0 * (points @ world[:3, :3] + world[3, :3])
            name = str(prim.GetPath())
            owners.append(index)
            categories.append(region(prim.GetParent().GetName(), prim.GetName()))

            def data(key, source=prim):
                return np.asarray(source.GetAttribute(key).Get(time))

            if prim.IsA(UsdGeom.Mesh):
                tris = rays.triangles(data("faceVertexIndices"), data("faceVertexCounts"))
                atlas.mesh(name, world_mm, tris)
            else:
                if prim.GetAttribute("type").Get(time) != "linear":
                    raise ValueError(f"Expected linear groom curves at {name}")
                atlas.curves(name, world_mm, data("curveVertexCounts"), 1000.0 * data("widths"))
    obj = atlas.object.reshape(size[::-1])
    return atlas, np.asarray(categories, np.uint8)[obj], np.asarray(owners, np.uint8)[obj]


def reference(archive):
    """Read semantic IDs only. No RGB, colour fitting or imputed correspondences."""
    planes = np.stack([archive[k] for k in REGIONS])
    if planes.ndim != 3 or not np.isin(planes, (0, 1)).all() or not np.all(planes.sum(axis=0) == 1):
        raise ValueError("Expected disjoint binary garment masks including background")
    return planes.argmax(axis=0).astype(np.uint8)


def coverage(a, b):
    """Count missed and excess pixels independently, retaining occlusions."""
    if a.shape != b.shape:
        raise ValueError("Unequal survey grids")
    area = int(np.count_nonzero(a | b))
    common = int(np.count_nonzero(a & b))
    return {
        "iou": round(common / area, 6) if area else None,
        "miss": int((a & ~b).sum()),
        "excess": int((b & ~a).sum()),
    }


def overlap(target, actual):
    """Intersection and union on the original survey grid, without crops."""
    return {"silhouette": coverage(target > 0, actual > 0)} | {
        name: coverage(target == i, actual == i) for i, name in enumerate(REGIONS) if i
    }


def portrait(fields, labels, masks=None):
    """Keep the portrait survey's overlapping regions independent.

    A painted lash, an iris or a glint can share a semantic mask in the
    study. The geometry survey always records the surface nearest the lens.
    """
    paths = [path.rsplit("/", 1)[-1] for path in fields["paths"]]
    hits = fields["object_id"]

    def visible(*parts):
        return np.isin(paths, parts)[hits]

    upper = visible(*(name for name in paths if name.startswith(("RTooth", "LTooth"))))
    lower = visible(*(name for name in paths if name.startswith(("RLowerTooth", "LLowerTooth"))))
    cavity = visible("Mouth", "Tongue", "LeftBuccal", "RightBuccal", "UpperGingiva", "LowerGingiva")
    eye_left = visible("LeftEye")
    eye_right = visible("RightEye")
    planes = {
        "hair": labels == 2,
        "hat": labels == 3,
        "eyes": eye_left | eye_right,
        "mouth_interior": cavity | upper | lower,
    }
    readout = {
        "visible_px": {
            key: int(a.sum())
            for key, a in dict(
                planes,
                left_eye=eye_left,
                right_eye=eye_right,
                left_ear=visible("LeftEar"),
                right_ear=visible("RightEar"),
                upper_teeth=upper,
                lower_teeth=lower,
            ).items()
        }
    }
    if masks is not None:
        result = {}
        for key, region in planes.items():
            if key not in masks:
                raise ValueError(f"Missing portrait mask {key}")
            target = masks[key]
            if target.shape != region.shape or not np.isin(target, (0, 1)).all():
                raise ValueError(
                    f"Expected a binary {sitting.WIDTH} by {sitting.HEIGHT} portrait mask for {key}"
                )
            result[key] = coverage(target.astype(bool), region)
        readout["comparison"] = result
    return readout


def fitting(component, fit, marks, hero):
    """Apply the actual studio layers without stage dressing, HIP construction or husk."""
    from types import SimpleNamespace

    from pxr import Usd, UsdGeom

    from . import fittings, muse_balance

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    for path in (fittings.STILL, fittings.STRIDE):
        actor = stage.DefinePrim(path)
        if not actor.GetReferences().AddReference(component.as_posix()):
            raise ValueError("Could not reference the Muse")
    direction = SimpleNamespace(**(fittings.VALUES | fit | marks | {"hero": hero}))
    fittings.marks(stage, direction)
    muse_balance.studio(stage, SimpleNamespace(**fit))
    fittings.photograph(stage, direction)
    return stage


def read_stage(args):
    """Authorize only the inputs that are about to be measured, even during a shoot."""
    import json

    from pxr import Usd

    from . import fittings, muse_balance, passante, take

    source = args.source
    record = source / ("shoot.json" if (source / "shoot.json").is_file() else "manifest.json")
    data = json.loads(record.read_text(encoding="utf8"))
    study = data.get("study")
    if study not in ("fittings", "avatar", "passante"):
        raise ValueError("Measure a published avatar, fitting or La passante take")
    info = {"study": "measure", "source": study, "source_sha256": take.digest(record)}
    if study == "avatar":
        files = data["files"]
        required = passante.cast_files(files)
    else:
        if args.adjustments or args.stage:
            raise ValueError("Change the fit or detail on an avatar. A saved scene has fixed geometry.")
        files = data["inputs"] if study == "passante" else data["files"]
        scene = "Theatre.usdc" if study == "passante" else "Room.usdc"
        required = {scene, *("Cast/" + key for key in passante.cast_files(files, "Cast/"))}
    if not all(take.local_entry(source, source, k) and k in files for k in required) or not take.match(
        source, {k: files[k] for k in required}
    ):
        raise ValueError("Missing or changed Muse inputs")
    if study == "avatar":
        fit = muse_balance.published(data)
        fit.update({k: v for k, v in args.adjustments.items() if k in fit})
        marks = {k: v for k, v in args.adjustments.items() if k not in fit}
        marks = fittings.for_view(args.view, marks)
        stage = fitting(source / "Rebel-Muse.usda", fit, marks, not args.stage)
        info.update(fit=fit, marks=marks, detail="Stage" if args.stage else "Hero")
    else:
        stage = Usd.Stage.Open(str(source / scene))
    return stage, info, data


def publish(folder, args):
    from . import fittings, passante, take

    stage, info, source = read_stage(args)
    film = info["source"] == "passante"
    target = None
    view = args.view
    if view is None and info["source"] == "fittings":
        view = next((k for k, path in fittings.CAMERAS.items() if path == source.get("camera")), "full")
    close = view in ("front", "turn")
    if film:
        if view is not None:
            raise ValueError("A moving shot uses its own camera")
        if args.masks:
            raise ValueError("Use the two-pose masks only in the studio camera")
        camera, actors = passante.CAMERA, [passante.ACTOR]
        time = args.frame if args.frame is not None else 61.0
        size = source["width"], source["height"]
    else:
        if args.frame is not None:
            raise ValueError("Only a moving shot takes --frame")
        camera, time = fittings.CAMERAS[view or "full"], 1.0
        if not stage.GetPrimAtPath(camera):
            raise ValueError(
                "This fitting predates the close lenses. Measure its published avatar instead."
            )
        if close:
            size = sitting.WIDTH, sitting.HEIGHT
            actors = [fittings.STILL if view == "front" else fittings.STRIDE]
        else:
            actors, size = [fittings.STILL, fittings.STRIDE], fitting_plate.GRID
        if args.masks:
            info["masks_sha256"] = take.digest(args.masks)
        if args.masks and not close:
            with np.load(args.masks, allow_pickle=False) as fields:
                target = reference(fields)
            size = target.shape[::-1]
            if size[0] * 3 != size[1] * 2:
                raise ValueError("Full-figure masks must have a 2:3 aspect ratio")
        if not close:
            take.write(folder / "Registration.json", fitting_plate.registration(stage))
    atlas, labels, owners = capture(stage, camera, actors, time, size)
    fields = atlas.arrays()
    if close:
        if args.masks:
            with np.load(args.masks, allow_pickle=False) as fields_ref:
                info.update(portrait(fields, labels, fields_ref))
        else:
            info.update(portrait(fields, labels))
        if view == "turn":
            from . import felt_survey

            rows, info["felt"] = felt_survey.report(fields)
            take.write(folder / "Fedora.json", rows)
    if target is not None:
        info["comparison"] = overlap(target, labels)
        fields["target_id"] = target
    occupied = int((labels > 0).sum())
    info.update(
        width=size[0],
        height=size[1],
        camera=camera,
        actors=actors,
        frame=time,
        regions=REGIONS,
        occupied=occupied,
        surfaces=len(atlas.paths) - 1,
    )
    np.savez_compressed(folder / "Survey.npz", **fields, region_id=labels, actor_id=owners)
    return info
