"""Check the fit against the scene the artist actually gets.

An unchanged point address is projected through an independently recooked
Houdini graph. We make no claim about visibility after the change. In
particular a curl can cover a different part of the cheek on the next cook.
"""

from __future__ import annotations

import numpy as np

from . import sitting
from .adjust import DIALS, MOTION
from .photometry import BINDINGS, LIGHTS
from .rays import check_camera
from .sensitivity import Sites, positions


def measurement_step(p):
    """A simultaneous edit held out from all finite differences and the fit."""
    changes = {
        "hinge": 0.103,
        "arcspan": 0.18,
        "maxilla": -0.14,
        "midline": -0.18,
        "overjet": 0.12,
        "bite": -0.061,
        "yaw": 0.29,
        "pitch": -0.17,
        "roll": 0.23,
        "offsetx": -0.35,
        "offsety": 0.37,
        "lens": 0.39,
        "shoulder": -0.27,
        "lean": 0.18,
        "arch": 0.064,
        "lid": -0.15,
        "crease": 0.092,
        "fan": -0.079,
        "brow_sweep": -0.094,
        "gaze": -0.22,
        "elevation": 0.12,
        "jaw": 0.15,
        "bridge": 0.23,
        "alar": 0.09,
        "mouthspan": -0.18,
        "crook": 0.17,
        "lead": 0.16,
        "malar": -0.19,
        "fold_l": 0.17,
        "fold_r": -0.13,
        "masseter": 0.11,
        "cushion": 0.092,
        "taper": 0.28,
        "chin": -0.23,
        "tie": 0.36,
        "drop": -0.29,
        "lapel": 0.51,
        "opening": -0.29,
        "lift": 0.28,
        "crown": -0.45,
        "wave": 0.47,
        "crest": -0.41,
        "ends": 0.36,
        "combing": -0.026,
        "flyaway": -0.036,
        "feather": -0.052,
        "slope": 0.48,
        "blink": 0.025,
        "smile": 0.021 if p["smile"] < 0.5 else -0.021,
    }
    changes = {k: d for k, d in changes.items() if k in p}
    for k, d in changes.items():
        spec = MOTION[k]
        value = float(np.clip(p[k] + d, spec.low, spec.high))
        changes[k] = value - p[k]
    return changes


def report(error):
    return {
        "count": len(error),
        "rms": float(np.sqrt(np.mean(error**2))),
        "median": float(np.median(error)),
        "p95": float(np.percentile(error, 95)),
        "p99": float(np.percentile(error, 99)),
        "max": float(np.max(error)),
    }


def binding_table(pose, stage, p):
    """Inspect the actual spare parameters, their ranges and light connections."""
    lights = {r[0] for r in LIGHTS}
    controls = {}
    for k, value in p.items():
        parm = pose.parm(k)
        if parm is None or not np.isclose(parm.eval(), value, atol=1.0e-6):
            raise ValueError(f"Control mismatch for {k}")
        schema = parm.parmTemplate()
        row = {"path": parm.path(), "value": value, "label": schema.label()}
        if not isinstance(value, bool):
            row["limits"] = [float(schema.minValue()), float(schema.maxValue())]
        if k in MOTION:
            dial = MOTION[k]
            if not np.allclose(row["limits"], [dial.low, dial.high]):
                raise ValueError(f"Unexpected dial bounds for {k}")
            interval = [max(value - dial.step, dial.low), min(value + dial.step, dial.high)]
            row.update(
                kind="motion",
                unit=dial.unit,
                interval=interval,
                in_fit=dial.scale > 0,
                shared_identity=dial.shared,
                prior_scale=dial.scale,
                landmark_derivatives=k in DIALS,
            )
        elif k in BINDINGS:
            attr = stage.GetAttributeAtPath(BINDINGS[k])
            if not attr or not np.isclose(attr.Get(1), value):
                raise ValueError(BINDINGS[k])
            row.update(
                kind="light" if k in lights else "material",
                unit="intensity" if k in lights else "ratio",
                usd=BINDINGS[k],
            )
        elif k == "clothshade":
            row.update(
                kind="glaze", unit="ratio", note="Costume and neck pigment in local material coordinates"
            )
        elif k in {"streak", "hairshade"}:
            row.update(
                kind="glaze", unit="ratio", note="Linear hair displayColor at a fixed fibre or lock address"
            )
        elif k == "weft":
            row.update(
                kind="direction",
                unit="ratio",
                note="Scale the doubled direction vector in the weft pass. Does not move the mesh.",
            )
        elif k == "freckles":
            row.update(
                kind="pressure",
                unit="ratio",
                note="Scale the stroke in the rest chart by the square root of the dial. Zero removes the strokes.",
            )
        elif k == "spark":
            row.update(
                kind="pigment", unit="mm", note="Horizontal offset of painted glints in the iris chart"
            )
        else:
            row.update(kind="construction", note="Rebuild survey after a topology or seed change")
        controls[k] = row
    return controls


def hair_response(pose, output, stage, data, params, archive):
    """Re-cook the two independent colour controls at every hair hit."""
    with np.load(archive, allow_pickle=False) as samples:
        y, x = np.nonzero(samples["guide"])
        reference = samples["base"][y, x].astype(float)
        slopes = {"streak": samples["derivative"][y, x], "hairshade": samples["shading"][y, x]}
    addresses = Sites(stage, data, y, x)
    return check_glazes(pose, output, stage, params, addresses, reference, slopes)


def wardrobe_response(pose, output, stage, data, params, folder):
    """Derivative of the live wardrobe override at fixed material addresses."""
    from types import SimpleNamespace

    from . import clothshade

    p = SimpleNamespace(**params)
    eligible = np.array([clothshade.eligible(k) for k in data["paths"]])
    y, x = np.nonzero(eligible[data["object_id"]])
    addresses = Sites(stage, data, y, x)
    reference = np.zeros((len(y), 3))
    slope = np.zeros_like(reference)
    chart = np.zeros_like(reference)
    layer = np.zeros(len(y), np.uint8)
    media = list(clothshade.MEDIA)
    for path, (rows, _, _) in addresses.entries.items():
        prim = stage.GetPrimAtPath(path)
        rgb = np.asarray(prim.GetAttribute("primvars:displayColor").Get(1))
        coefficients = clothshade.coefficients(prim, p)
        material = clothshade.material(prim)
        layer[rows] = media.index(material) + 1
        world = np.asarray(prim.GetAttribute("points").Get(1), dtype=float) * 1000.0
        addresses.read(reference, path, rgb)
        addresses.read(slope, path, rgb * coefficients)
        addresses.read(chart, path, clothshade.local(world, p, material))
    if not np.all(layer > 0):
        raise ValueError("Missing material address")
    test = check_glazes(pose, output, stage, params, addresses, reference, {"clothshade": slope})
    np.savez_compressed(
        folder / "Costume.npz",
        x=x.astype("u2"),
        y=y.astype("u2"),
        base=reference.astype("f4"),
        derivative=slope.astype("f4"),
        chart_mm=chart.astype("f4"),
        index=layer,
        materials=np.asarray([""] + media),
    )
    return test


def pigment_reader(output, stage, addresses):
    positions = addresses.usd(stage)

    def rgb():
        cooked = output.stage()
        if output.errors():
            raise ValueError(output.errors())
        motion = np.max(np.abs(addresses.usd(cooked) - positions))
        if motion > 0.0001:
            raise ValueError(f"Changing pigment moved the geometry by {motion} mm")
        out = np.empty((addresses.size, 3))
        for path in addresses.entries:
            attr = cooked.GetPrimAtPath(path).GetAttribute("primvars:displayColor")
            addresses.read(out, path, np.asarray(attr.Get(1)))
        return out

    return rgb


def check_reflections(pose, output, stage, params, data, archive):
    """Check finite moves on the non-linear corneal chart against native cooks."""
    from . import spark

    with np.load(archive, allow_pickle=False) as packet:
        sparse = dict(packet)
    y, x = np.divmod(sparse["address"], sitting.WIDTH)
    addresses = Sites(stage, data, y, x)
    rgb = pigment_reader(output, stage, addresses)
    result = {"pixels": int(addresses.size), "samples": []}

    def check(value):
        actual = rgb()
        predicted = np.zeros_like(actual)
        for i, panes in enumerate(sparse["panes"]):
            eye = sparse["side"] == i
            predicted[eye] = spark.evaluate(sparse["chart"][eye], panes, sparse["colors"], value)
        error = np.abs(actual - predicted)
        if not np.isfinite(error).all() or error.max() > 1.0e-6:
            raise ValueError(f"Corneal response differs from the live surface at {value} mm")
        result["samples"].append({"offset_mm": value, "max_component_error": float(error.max())})
        return actual

    dial = pose.parm("spark")
    try:
        dial.set(-1.875)
        low = check(-1.875)
        dial.set(3.01)
        high = check(3.01)
        result["span"] = float(np.max(np.abs(low - high)))
        if result["span"] < 0.1:
            raise ValueError("The change of glint offset was not visible on the corneas")
    finally:
        dial.set(params["spark"])
    check(params["spark"])
    return result


def check_glazes(pose, output, stage, params, addresses, reference, slopes):
    """Check the analytic vertex-colour derivatives against native HIP recooks."""
    rgb = pigment_reader(output, stage, addresses)
    result = {"pixels": int(addresses.size)}
    radius = 0.00625
    for key, expected in slopes.items():
        try:
            pose.parm(key).set(params[key] - radius)
            below = rgb()
            pose.parm(key).set(params[key] + radius)
            above = rgb()
        finally:
            pose.parm(key).set(params[key])
        measured = (above - below) / (radius * 2.0)
        diff = measured - expected
        relative = float(np.linalg.norm(diff) / max(1.0e-16, np.linalg.norm(measured)))
        if not np.isfinite(relative) or relative > 0.00012:
            raise ValueError(f"Bad derivative of {key} ({relative:g})")
        result[key] = {
            "step": radius,
            "relative": relative,
            "rms": float(np.mean(diff * diff) ** 0.5),
            "peak": float(abs(diff).max()),
        }
    result["restored_peak"] = float(np.max(np.abs(rgb() - reference)))
    if not result["restored_peak"] < 1.0e-5:
        raise ValueError("Pigments did not return to the original USD")
    return result


def recook(hip, stage, params, data, velocity, hair_archive=None):
    """Test an unseen combined adjustment in the supplied HIP against local motion."""
    import hou

    hou.hipFile.load(hip.as_posix(), suppress_save_prompt=True, ignore_load_warnings=False)
    pose = hou.node("/stage/Pose")
    output = hou.node("/stage/Karma_XPU")
    cooked = output.stage()
    if output.errors():
        raise ValueError(output.errors())
    check_camera(cooked, params["lens"])
    controls = binding_table(pose, cooked, params)
    y, x, uv, world = positions(data, params["lens"])
    sites = Sites(stage, data, y, x)
    original = sites.usd(stage)
    error = np.linalg.norm(sites.usd(cooked) - original, axis=1)
    if error.max() > 0.003:
        raise ValueError(f"The HIP differs from its export by {error.max()} mm")
    # On a linearly swept fibre preserve the offset between surface and
    # centre for this local test. No requirement that the old ray still hits.
    changes = measurement_step(params)
    edited = {k: params[k] + d for k, d in changes.items()}
    pose.setParms(edited)
    changed = output.stage()
    if output.errors():
        raise ValueError(output.errors())
    check_camera(changed, edited["lens"])
    motion = sites.usd(changed) - original
    moved, _ = sitting.project(world + motion, edited["lens"])
    predicted = uv + velocity[y, x]
    difference = np.linalg.norm(moved - predicted, axis=1)
    baseline = np.linalg.norm(moved - uv, axis=1)
    if not np.isfinite(difference).all():
        raise ValueError("Projection failed for held control combination")
    pressure = None
    if hair_archive is not None and "feather" in changes:
        from . import feather_survey

        with np.load(hair_archive, allow_pickle=False) as archive:
            pressure = feather_survey.verify(changed, data, archive["width"], changes["feather"])
    pose.setParms({k: params[k] for k in changes})
    restored = output.stage()
    drift = np.linalg.norm(sites.usd(restored) - original, axis=1)
    if drift.max() > 0.003:
        raise ValueError(f"Controls did not return to rest ({drift.max()} mm)")
    result = {
        "step": changes,
        "hip_vs_usd_mm": report(error),
        "restored_mm": report(drift),
        "unchanged_px": report(baseline),
        "prediction_error_px": report(difference),
        "mesh_error_px": report(difference[sites.mesh]),
        "curve_error_px": report(difference[~sites.mesh]),
    }
    if hair_archive is not None:
        if pressure is not None:
            result["loose_diameter"] = pressure
        spark_file = hair_archive.with_name("Spark.npz")
        if spark_file.is_file():
            result["spark_response"] = check_reflections(pose, output, stage, params, data, spark_file)
        result["hair_response"] = hair_response(pose, output, stage, data, params, hair_archive)
        if "clothshade" in params:
            result["costume_response"] = wardrobe_response(
                pose, output, stage, data, params, hair_archive.parent
            )
    errors = np.zeros_like(data["depth_mm"])
    errors[y, x] = difference
    return controls, result, errors
