"""Build the versioned survey from a pair of independently rendered sittings."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from . import (
    adjust,
    brow_survey,
    brush_survey,
    correspondence,
    felt_survey,
    fit_freckles,
    fit_fringe,
    fit_lash_fan,
    flow,
    maps,
    measure,
    occlusion,
    ocular_survey,
    oral_survey,
    photometry,
    pigment,
    pigment_survey,
    rays,
    regions,
    registration,
    sections,
    sensitivity,
    sitting,
    spark,
    strand_map,
    surveyor,
    verification,
)
from .sitting import HEIGHT, WIDTH

# Targets and traced regions describe these specific pixels. Re-annotate if
# the reference is replaced. PNG encoding and metadata may change freely.
REFERENCE_RGB = "707c9a1393743ce6c421b3cf5d24caa9d4157e3b728b5b5cd4667d106e9f9c8f"
VIEWS = ("front", "turn")


def reference(path):
    with Image.open(path) as image:
        if image.size != (2 * WIDTH, HEIGHT):
            raise ValueError("Expected a 1536 x 1024 diptych")
        rgb = np.asarray(image.convert("RGB"))
    if hashlib.sha256(rgb.tobytes()).hexdigest() != REFERENCE_RGB:
        raise ValueError("These marks and outlines require the original Rebel Muse diptych")
    return rgb.astype("f4")


def read_print(path, channels):
    with Image.open(path) as image:
        if len(image.getbands()) < channels:
            raise ValueError(path)
        return correspondence.cell_means(np.asarray(image)[:, :, :channels])


def dump(file, rows):
    file.write_text(json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def table(file, rows, keys=None):
    with file.open("w", encoding="utf-8-sig", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=keys or list(rows[0]), lineterminator="\n")
        output.writeheader()
        output.writerows(rows)


def guides(folder, p, turn):
    positions = registration.world_markers(p, turn)
    uv, depth = sitting.project(positions, p.lens)
    targets = registration.observed(turn)
    jac = adjust.gradient(vars(p), turn)
    points = []
    responses = []
    for i, mark in enumerate(registration.MARKS):
        if not np.isfinite(targets[i]).all():
            continue
        gap = uv[i] - targets[i]
        section = mark.family == "Jaw"
        if section:
            gap[1] = 0.0
        row = {
            "id": i + 1,
            "name": mark.name,
            "role": mark.role,
            "family": mark.family,
            "components": "x" if section else "xy",
            "radius_px": mark.radius,
            "anchor": targets[i].tolist(),
            "render": uv[i].tolist(),
            "world_mm": positions[i].tolist(),
            "depth_mm": float(depth[i]),
            "offset_px": gap.tolist(),
            "error_px": float(np.linalg.norm(gap)),
        }
        points.append(row)
        for key, j in jac.items():
            responses.append(
                {
                    "id": i + 1,
                    "name": mark.name,
                    "control": key,
                    "unit": adjust.DIALS[key].unit,
                    "dx_per_unit": float(j[i, 0]),
                    "dy_per_unit": 0.0 if section else float(j[i, 1]),
                }
            )
    dump(folder / "Landmarks.json", points)
    table(
        folder / "Landmarks.csv",
        [
            {
                "id": r["id"],
                "name": r["name"],
                "role": r["role"],
                "family": r["family"],
                "components": r["components"],
                "anchor_x": r["anchor"][0],
                "anchor_y": r["anchor"][1],
                "print_x": r["render"][0],
                "print_y": r["render"][1],
                "dx": r["offset_px"][0],
                "dy": r["offset_px"][1],
                "error_px": r["error_px"],
                "radius_px": r["radius_px"],
                "depth_mm": r["depth_mm"],
                "x_mm": r["world_mm"][0],
                "y_mm": r["world_mm"][1],
                "z_mm": r["world_mm"][2],
            }
            for r in points
        ],
    )
    table(folder / "Jacobian.csv", responses)
    return points


def align(folder, anchor, render, points):
    matching, count = correspondence.tracks(anchor, render)
    names = ("ax", "ay", "bx", "by", "score", "reverse", "return_error_px")
    table(folder / "Matches.csv", [dict(zip(names, v)) for v in matching], names)
    field = correspondence.registration(points, matching)
    motion = np.linalg.norm(matching[:, :2] - matching[:, 2:4], axis=1)
    support = field["support"]
    info = {
        "queries": int(count),
        "accepted": len(matching),
        "median_move": float(np.median(motion)) if len(motion) else None,
        "interpolated": int((support > 0).sum()),
        "fallback": int((support == 0).sum()),
        "near_guide": int((support == 1).sum()),
        "near_patch": int((support == 2).sum()),
    }
    return field, info


def geometry(folder, study, stage, data, p, turn, labels, delta, coverage, points):
    check, channels = maps.geometry(folder, stage, data, p.lens, coverage, labels)
    with np.load(folder / "Projection.npz") as f:
        count = surveyor.cloud(folder / "Surface.bgeo.sc", data, p, labels, delta, f["normal"], turn)
    surveyor.pins(folder / "Landmarks.bgeo.sc", points, p.lens)
    step = verification.measurement_step(vars(p))
    predicted = np.zeros((HEIGHT, WIDTH, 2))
    velocities = {}
    activity = []
    start = time.monotonic()
    for key, field in sensitivity.responses(stage, data, vars(p)):
        predicted += field * step[key]
        velocities[key] = field
        speed = np.linalg.norm(field, axis=2)
        for label, name in enumerate(regions.NAMES[1:], 1):
            values = speed[labels == label]
            if len(values) and values.max() > 1.0e-5:
                activity.append(
                    {
                        "control": key,
                        "unit": adjust.MOTION[key].unit,
                        "region": name,
                        "mean_px": float(values.mean()),
                        "p95_px": float(np.percentile(values, 95)),
                        "max_px": float(values.max()),
                        "responsive": int((values > 0.01).sum()),
                    }
                )
    table(folder / "Influence.csv", activity)
    np.savez_compressed(folder / "PixelMotion.npz", **velocities)
    del velocities
    print(f"{len(step)} motion fields in {time.monotonic() - start:.1f} s", flush=True)
    controls, live, error = verification.recook(
        study / "Portrait.hiplc", stage, vars(p), data, predicted, folder / "Hair.npz"
    )
    dump(folder / "ControlTest.json", live)
    surveyor.network(folder, count, points)
    return controls, live, error, check, channels


def lighting(folder, swatches, anchor, labels, p):
    base, gain, raw, luma, audit = photometry.response(swatches)
    levels = audit["levels"]
    if not np.allclose(levels, photometry.exposures(vars(p)), rtol=1.0e-7):
        raise ValueError("Exposure values and study controls differ")
    response = photometry.field_report(levels, gain, labels)
    table(folder / "Exposure.csv", response)
    # Preserve both the measured slopes and the local estimates.
    cells = np.stack([photometry.cells(x) for x in gain], axis=0)
    np.savez_compressed(
        folder / "Lighting.npz",
        gain_rgb=gain,
        raw_gain_rgb=raw,
        intercept_rgb=base,
        luma=luma,
        cell_gain_rgb=cells,
        dials=np.array(audit["studio_dials"]),
        levels=np.array(levels),
    )
    dump(folder / "LightTest.json", audit)
    obs = photometry.appearance_observations(anchor, base, gain, levels, labels)
    return audit, obs


def sitting_survey(folder, study, swatches, turn, anchor):
    from pxr import Usd

    folder.mkdir()
    meta = json.loads((study / "manifest.json").read_text(encoding="utf8"))
    p = SimpleNamespace(**meta["controls"])
    if meta["study"] != VIEWS[int(turn)]:
        raise ValueError(study)
    print(f"Measuring {study.name}", flush=True)
    stage = Usd.Stage.Open((study / "Portrait.usdc").as_posix())
    render = read_print(study / "Portrait.png", 3)
    samples = hair_coverage = None
    if (study / "underpainting.exr").is_file():
        from . import plates

        coverage, samples, opacity, hair_coverage = plates.survey_maps(folder, study / "underpainting.exr")
    else:
        coverage = read_print(study / "underpainting.png", 4)[:, :, 3] / 255.0
    data = rays.SurfaceMap.from_stage(stage, p.lens).arrays()
    labels = regions.labels(data, p)
    glint_chart = (
        spark.record(folder, stage, p, data) if meta.get("window_model") == "three_panes" else None
    )
    eyelids, eyes = ocular_survey.report(turn, labels, anchor, render)
    table(folder / "Lids.csv", eyelids)
    table(folder / "Eyes.csv", eyes)
    sections_lid, fold_stats = ocular_survey.folds(stage, p, anchor, render)
    table(folder / "Folds.csv", sections_lid)
    brow_chart = None
    if hasattr(p, "brow_sweep"):
        brow_rows, brow_chart = brow_survey.record(folder, stage, p, data)
        table(folder / "Brows.csv", brow_rows)
    fan = None
    if hasattr(p, "fan"):
        tufts, guide_data, fan = fit_lash_fan.record(stage, p, turn)
        table(folder / "Fan.csv", tufts)
        dump(folder / "Fan.json", guide_data)
        lower, traces, fan["lower"] = fit_fringe.report(stage, p, anchor, render)
        dump(folder / "Fringe.json", traces)
        table(folder / "Fringe.csv", lower)
    sites, stippling = fit_freckles.check(stage, p, anchor, render)
    if sites:
        table(folder / "Freckles.csv", sites)
    mouth, rims = oral_survey.report(
        data,
        p,
        turn,
        without_hair=lambda: rays.SurfaceMap.from_stage(stage, p.lens, hide_hair=True).arrays(),
    )
    dump(folder / "Mouth.json", mouth)
    jaw, chin, contour = sections.audit(stage, p, turn)
    table(folder / "Jaw.csv", jaw)
    table(folder / "Chin.csv", chin)
    hat = None
    if turn:
        brim, hat = felt_survey.report(data)
        table(folder / "Felt.csv", brim)
        table(folder / "Mouth.csv", rims)
        dump(folder / "Sections.json", sections.bundle(data, p))
        table(folder / "Occlusion.csv", occlusion.check(sitting.expression(p)))
    elif mouth["crown_pixels"] or mouth["gum_pixels"]:
        raise RuntimeError(f"Exposed teeth in the closed sitting: {mouth}")
    delta, palette = measure.region_report(anchor, render, labels, regions.NAMES)
    table(folder / "Regions.csv", palette)
    points = guides(folder, p, turn)
    track, registration_check = align(folder, anchor, render, points)
    glints = measure.glints(anchor, render, points)
    print(f"{len(points)} guides and {registration_check['accepted']} reversible patches", flush=True)
    groom = labels == regions.ID["Hair"]
    outline = regions.outline(turn)
    first, second, gap, hair = flow.compare(anchor, render, outline, groom)
    hair["openings"] = flow.openings(turn, anchor, render, labels)
    table(folder / "Openings.csv", hair["openings"])
    directions = {}
    if samples is not None and stage.GetPrimAtPath("/World/Hair/Brushwork").GetAttribute(
        "primvars:tangentInk"
    ):
        from . import fibre

        raw = plates.tuft(study / "underpainting.exr")
        actual = fibre.decode(correspondence.cell_means(raw))
        del raw
        mismatch, hair["tangent"] = fibre.assess(first, actual)
        directions = {"tangent_flow": actual.astype("f4"), "tangent_deg": mismatch.astype("f4")}
    knots, hair["guide_map"] = strand_map.record(folder, stage, data, p, labels, hair_coverage)
    table(folder / "Hair.csv", knots)
    controls, live, held, check, channels = geometry(
        folder, study, stage, data, p, turn, labels, delta, coverage, points
    )
    brush = weft = None
    if samples is not None:
        if stage.GetPrimAtPath(pigment.MASK).GetAttribute("primvars:skinAxis"):
            brush, channels["brush"] = brush_survey.record(
                folder, study / "underpainting.exr", anchor, render
            )
        if stage.GetPrimAtPath("/World/Costume/Neck").GetAttribute("primvars:biasAxis"):
            weft, channels["weft"] = brush_survey.record(
                folder, study / "underpainting.exr", anchor, render, wardrobe=True
            )
        channels["medium"] = samples
        check.update(opacity)
    controls.update(pigment_survey.record(folder, stage, data, p, meta.get("modelling", 1.0)))
    table(folder / "Palette.csv", list(pigment_survey.patches()))
    channels.update(
        maps.optical(
            folder, delta, anchor, render, outline, groom, first, second, gap, track, held, **directions
        )
    )
    audit, obs = lighting(folder, swatches, anchor, labels, p)
    selected = delta[labels > 0]
    skin = delta[np.isin(labels, [regions.ID[x] for x in ("Cheek", "Jaw", "Nose", "Forehead", "Orbit")])]
    summary = {
        "plate": [meta["width"], meta["height"]],
        "samples": meta["samples"],
        "seconds": meta["husk_seconds"],
        "camera": {
            "lens_mm": p.lens,
            "aperture_mm": sitting.SENSOR,
            "origin_mm": sitting.ORIGIN.tolist(),
            "aim_mm": sitting.AIM.tolist(),
            "projector": sitting.VIEW.tolist(),
        },
        "marks": adjust.summary(vars(p), turn),
        "initial": adjust.summary(sitting.initial(turn), turn),
        "images": registration_check,
        "coverage": check,
        "contour_px": contour,
        "hair": hair,
        "brush": brush,
        "weft": weft,
        "felt": hat,
        "glints": glints,
        "spark": glint_chart,
        "folds": fold_stats,
        "brows": brow_chart,
        "fan": fan,
        "freckles": stippling,
        "mouth": mouth,
        "deltaE00": {
            "foreground_median": float(np.median(selected)),
            "skin_median": float(np.median(skin)),
            "foreground_mean": float(selected.mean()),
            "all_mean": float(delta.mean()),
        },
        "motion": live,
        "lighting": audit,
        "channels": channels,
    }
    dump(folder / "Summary.json", summary)
    print(
        f"{folder.name} motion RMS {live['prediction_error_px']['rms']:.4f} px, hair IoU {hair['iou']:.3f}",
        flush=True,
    )
    return summary, controls, obs


def prepare(output, studies, anchor_path, swatches):
    rgb = reference(anchor_path)
    shutil.copyfile(anchor_path, output / "Anchor.png")
    record = {
        "version": 3,
        "reference_rgb_sha256": REFERENCE_RGB,
        "grid": [WIDTH, HEIGHT],
        "regions": regions.NAMES,
        "views": {},
    }
    controls = {}
    obs = []
    for t, view in enumerate(VIEWS):
        img = rgb[:, t * WIDTH : (t + 1) * WIDTH]
        info, dials, measured = sitting_survey(output / view, studies / view, swatches / view, bool(t), img)
        record["views"][view] = info
        controls[view] = dials
        obs.append(measured)
    if len({bool(v["spark"]) for v in record["views"].values()}) != 1:
        raise ValueError("Select two portraits using the same reflection model")
    if len({bool(v.get("brows")) for v in record["views"].values()}) > 1:
        raise ValueError("Brow strokes must be paired")
    fans = [bool(v["fan"]) for v in record["views"].values()]
    if any(fans) and not all(fans):
        raise ValueError("Both sittings must carry the same upper lash fan")
    if any(view["brush"] for view in record["views"].values()):
        if not all(view["brush"] for view in record["views"].values()):
            raise ValueError("Select both sittings from the same edition")
        record["version"] = 4
    if any(view["weft"] for view in record["views"].values()) and not all(
        view["weft"] for view in record["views"].values()
    ):
        raise ValueError("The two sittings disagree on costume brush coverage")
    if any(view["freckles"] for view in record["views"].values()):
        if not all(view["freckles"] for view in record["views"].values()):
            raise ValueError("Both sittings must share a freckle chart")
        record["version"] = 5
    record["local_appearance_estimate"] = photometry.recommend(obs)
    dump(output / "houdini_parm_bindings.json", controls)
    return record
