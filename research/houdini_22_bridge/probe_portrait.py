"""Query a measured portrait without a Houdini session. Requires only NumPy."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def read_guide(file, index, param):
    """Read both archive UTF-8 and the spreadsheet-friendly UTF-8 signature."""
    with file.open(encoding="utf-8-sig", newline="") as stream:
        knots = [r for r in csv.DictReader(stream) if int(r["id"]) == index]
    if len(knots) < 2:
        raise ValueError(f"Incomplete hair guide {index} in {file}")
    stations = [float(k["t"]) for k in knots]
    last = int(np.clip(np.searchsorted(stations, param), 1, len(knots) - 1))
    return {
        "id": index,
        "name": knots[0]["guide"],
        "file": knots[0]["source"] + ".py",
        "span": [last - 1, last],
        "t": param,
        "knots": [
            {k: float(v) for k, v in r.items() if k not in ("guide", "source", "id", "guide_hits")}
            for r in knots
        ],
    }


def pupil_response(folder, path, deltas):
    """Track pigment on a globe separately from the geometric point it covers."""
    name = path.rsplit("/", 1)[-1]
    if name not in ("LeftEye", "RightEye"):
        return None
    guide = name[:-3] + " pupil"
    move = np.zeros(2)
    slopes = {}
    with (folder / "Jacobian.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["name"] != guide:
                continue
            key = row["control"]
            dxy = np.array([float(row[k]) for k in ("dx_per_unit", "dy_per_unit")])
            move += dxy * deltas.get(key, 0.0)
            if key in ("gaze", "elevation") or key in deltas:
                slopes[key] = {"unit": row["unit"], "dxy_per_unit": dxy.tolist()}
    if not slopes:
        return None
    return {"name": guide, "center_move_px": move.tolist(), "derivatives": slopes}


def nearby_fan(bundle, view, i, j, default, amount):
    """Read estimated tip positions independently of the frontmost surface.

    The paired projections vary only the fan dial. Another edit may
    change where the eyelid, brow or a passing curl hides that tuft.
    """
    from numpy.polynomial.chebyshev import chebval

    def load(key):
        info = read(bundle / key, "Fan.json")
        coefficients = np.asarray(info["curves"])
        guides = np.asarray(info["guides"])
        if coefficients.shape != (48, 9, 5, 2) or guides.shape != (48, 2):
            raise ValueError(f"Incomplete lash paths in {key}")
        return np.moveaxis(coefficients[:, -1], 1, 0), guides

    rays, marks = load(view)
    tips = chebval(default / 0.6 - 1.0, rays)
    gap = np.linalg.norm(tips - [i + 0.5, j + 0.5], axis=-1)
    k = int(gap.argmin())
    if gap[k] > 5.0:
        return None

    def detail(coefficients, guides, value):
        point = chebval(value / 0.6 - 1.0, coefficients[:, k])
        moved = chebval(amount / 0.6 - 1.0, coefficients[:, k])
        return {
            "tip_px": point.tolist(),
            "guide_px": guides[k].tolist(),
            "proposed_tip_px": moved.tolist(),
            "proposed_gap_px": float(np.linalg.norm(moved - guides[k])),
        }

    other = "turn" if view == "front" else "front"
    return {
        "path": "/stage/Pose/fan",
        "index": k + 1,
        "side": "Left" if k < 24 else "Right",
        "tuft": k % 24 + 1,
        "distance_to_tip_px": float(gap[k]),
        "fan_only": amount,
        view: detail(rays, marks, default),
        other: detail(*load(other), read(bundle, "houdini_parm_bindings.json")[other]["fan"]["value"]),
    }


def nearby_fringe(bundle, view, i, j, edits):
    """Report each lower lid edit in isolation at one paired tip."""
    from numpy.polynomial.chebyshev import chebval

    def load(key):
        data = read(bundle / key, "Fringe.json")
        if len(data["strokes"]) != 28 or any(
            np.shape(data["paths"][name]["coefficients"]) != (28, 9, 9, 2) for name in ("blink", "lid")
        ):
            raise ValueError(f"Incomplete lower lash survey in {key}")
        return data

    here = load(view)
    tips = np.array([[a["tip_x_px"], a["tip_y_px"]] for a in here["strokes"]])
    gap = np.linalg.norm(tips - [i + 0.5, j + 0.5], axis=-1)
    k = int(gap.argmin())
    if gap[k] > 5.0:
        return None

    def single(data, name):
        field = data["paths"][name]
        low, high = field["limits"]
        v = field["rest"] + edits.get(name, 0.0)
        if not (low <= v <= high):
            return None
        xy = chebval(2.0 * (v - low) / (high - low) - 1.0, np.asarray(field["coefficients"][k][-1]))
        return {"value": v, "path": "/stage/Pose/" + name, "tip_px": xy.tolist()}

    def detail(data):
        return {
            "printed": data["strokes"][k],
            "lid_only": single(data, "lid"),
            "blink_only": single(data, "blink"),
        }

    other = "turn" if view == "front" else "front"
    return {
        "index": k + 1,
        "distance_to_tip_px": float(gap[k]),
        view: detail(here),
        other: detail(load(other)),
    }


def nearby_freckle(bundle, view, i, j, strength, default):
    """Keep a projected site distinct from the exact object under the cursor."""

    def rows(side):
        with (bundle / side / "Freckles.csv").open(newline="", encoding="utf-8-sig") as fh:
            return {
                int(r["site"]): {k: float(v) for k, v in r.items() if k != "site"}
                for r in csv.DictReader(fh)
            }

    sites = rows(view)

    def dist(k):
        item = sites[k]
        return float(np.hypot(item["x_px"] - i - 0.5, item["y_px"] - j - 0.5))

    key = min(sites, key=dist)
    if dist(key) > 4.1:
        return None
    other = "turn" if view == "front" else "front"
    hit = sites[key]
    delta = hit["diameter_mm"] - 0.002
    after = 0.002 + delta * np.sqrt(strength / default) if strength > 0.0 else 0.0
    return {
        "site": key,
        "centre_distance_px": dist(key),
        view: hit,
        other: rows(other)[key],
        "width_at_proposed_pressure_mm": float(after),
        "pressure": strength,
        "path": "/stage/Pose/freckles",
    }


def pixel(bundle, view, x, y, follow=False, deltas=None):
    """Look up the geometric address and combine local differentials.

    Coordinates are integer column and row indices in a single view. The
    optional shift uses a nearby displacement estimate, never a global warp.
    """
    metadata = read(bundle, "survey_manifest.json")
    nx, ny = metadata["grid"]
    if view not in ("front", "turn") or metadata["version"] not in (1, 2, 3, 4, 5):
        raise ValueError("Use a version 1, 2, 3, 4 or 5 survey and a named sitting")
    if not (0 <= x < nx and 0 <= y < ny):
        raise ValueError(f"Pixel outside {nx} x {ny} view")
    folder = bundle / view
    controls = read(bundle, "houdini_parm_bindings.json")[view]
    all_steps = deltas or {}
    settings = {}
    for key, amount in all_steps.items():
        if key == "spark" and metadata["views"][view].get("spark"):
            value = controls[key]["value"] + amount
            if not controls[key]["limits"][0] <= value <= controls[key]["limits"][1]:
                raise ValueError("The offset would leave the calibrated iris chart")
            settings[controls[key]["path"]] = value
            continue
        if key not in controls or controls[key]["kind"] not in (
            "light",
            "motion",
            "material",
            "glaze",
            "pressure",
            "direction",
        ):
            raise ValueError(f"{key} has no calibrated differential")
        c = controls[key]
        value = c["value"] + amount
        low, high = c["limits"]
        if not low <= value <= high:
            raise ValueError(f"{key} would leave the [{low},{high}] control range")
        settings[c["path"]] = value
    with np.load(folder / "Comparison.npz", allow_pickle=False) as check:
        shift = check["anchor_to_render_px"][y, x]
        support = int(check["support"][y, x])
        destination = np.array([x, y], float) + 0.5
        if follow and support:
            destination += shift
        i, j = np.clip(np.floor(destination), 0, [nx - 1, ny - 1]).astype(int).tolist()
        distance = float(check["nearest_px"][y, x])
        sample = {
            "view": view,
            "anchor_index": [x, y],
            "diptych_index": [x + int(view == "turn") * nx, y],
            "print_index": [i, j],
            "local_support": ("none", "guide", "patch")[support],
            "used_shift": bool(follow and support),
            "estimated_shift_px": shift.tolist(),
            "nearest_support_px": distance if np.isfinite(distance) else None,
            "scatter_px": float(check["scatter_px"][y, x]) if support else None,
            "deltaE00_same_grid": float(check["deltaE00"][y, x]),
            "control_test_error_px": float(check["held_error_px"][j, i]),
        }
        if "tangent_flow" in check:
            c, s, r, w = check["tangent_flow"][j, i]
            gap = float(check["tangent_deg"][j, i])
            sample["fibre"] = {
                "coverage": float(w),
                "coherence": float(r),
                "clockwise_degrees": float(np.degrees(np.arctan2(s, c)) * 0.5 % 180)
                if w * r > 1.0e-5
                else None,
                "anchor_gap_deg": gap if gap >= 0.0 else None,
            }
    if metadata["version"] >= 4:
        charts = [("skin_brush", "Brush.npz")]
        if metadata["views"][view].get("weft"):
            charts.append(("costume_brush", "Weft.npz"))
        for specimen, file in charts:
            with np.load(folder / file, allow_pickle=False) as brush:
                coverage = float(brush["flow"][j, i, 3])
                sample[specimen] = None
                if coverage > 0.75:
                    result = {
                        "coverage": coverage,
                        "excluded_from_fit": bool(brush["reserved"][j, i]),
                        "raw_print_overlap": bool(brush["paired"][j, i]),
                    }
                    for src, name, key in (
                        ("flow", "transported", "axis_deg"),
                        ("anchor", "reference", None),
                        ("raw", "raw", "raw_deg"),
                        ("print", "print", "print_deg"),
                    ):
                        data = brush[src][j, i]
                        c, s, r = data[:3]
                        axis = {
                            "coherence": float(r),
                            "clockwise_degrees": float(np.degrees(np.arctan2(s, c)) * 0.5 % 180.0)
                            if r > 1.0e-5
                            else None,
                        }
                        if src != "flow":
                            axis.update(wavelength_px=float(data[3]), strength=float(data[4]))
                        if key:
                            gap = float(brush[key][j, i])
                            axis["anchor_gap_deg"] = gap if gap >= 0.0 else None
                        result[name] = axis
                    sample[specimen] = result
    camera = metadata["views"][view]["camera"]
    with np.load(folder / "Projection.npz", allow_pickle=False) as grid:
        obj = int(grid["object_id"][j, i])
        sample.update(
            region=metadata["regions"][int(grid["region"][j, i])],
            object=read(folder, "Objects.json")[obj],
            coverage=float(grid["coverage"][j, i]),
        )
        if obj:
            depth = float(grid["depth_mm"][j, i])
            q = (
                (np.array([i, j], float) + 0.5 - np.array([nx, ny]) * 0.5)
                * camera["aperture_mm"]
                / (nx * camera["lens_mm"])
            )
            world = np.array(camera["origin_mm"]) + depth * np.r_[q, 1.0] @ camera["projector"]
            u, v = grid["weights"][j, i].astype(float).tolist()
            address = {"strand_t": u} if grid["curve"][j, i] else {"barycentric": [1 - u - v, u, v]}
            sample["site"] = {
                "element": int(grid["element"][j, i]),
                "depth_mm": depth,
                "world_mm": world.tolist(),
                "normal": grid["normal"][j, i].tolist(),
                **address,
            }
        else:
            sample["site"] = None
            sample["control_test_error_px"] = None
    if metadata["version"] >= 3 and sample["region"] == "Hair":
        with np.load(folder / "Hair.npz", allow_pickle=False) as atlas:
            index = int(atlas["guide"][j, i])
            param = float(atlas["t"][j, i])
        sample["hair_guide"] = read_guide(folder / "Hair.csv", index, param)
    if metadata["version"] >= 3 and obj:
        pupil = pupil_response(folder, sample["object"]["path"], all_steps)
        if pupil is not None:
            sample["pupil"] = pupil
    if metadata["views"][view].get("spark") and obj and sample["object"]["path"].endswith("Eye"):
        from atelier import spark

        offset = controls["spark"]["value"]
        with np.load(folder / "Spark.npz", allow_pickle=False) as chart:
            sample["reflection"] = spark.read(
                chart, i + nx * j, offset, offset + all_steps.get("spark", 0.0)
            )
    movement = np.zeros(2)
    responses = {}
    if sample.get("costume_brush") and "weft" in controls:
        base = controls["weft"]["value"]
        info = sample["costume_brush"]["transported"]
        if base > 0:
            slope = info["coherence"] / base
            responses["weft"] = {
                "unit": "ratio",
                "coherence_per_unit": slope,
                "proposed_coherence": slope * (base + all_steps.get("weft", 0.0)),
                "space": "weft direction field, before the paint pass",
            }
    with np.load(folder / "PixelMotion.npz", allow_pickle=False) as motion:
        for key in motion.files:
            velocity = motion[key][j, i].astype(float)
            movement += velocity * all_steps.get(key, 0.0)
            if np.linalg.norm(velocity) > 0.00001 or key in all_steps:
                responses[key] = {"unit": controls[key]["unit"], "dxy_per_unit": velocity.tolist()}
    if obj and metadata["views"][view].get("brows") and sample["object"]["path"] == "/World/Face/Brows":
        from atelier import brow_survey

        strand, segment = divmod(sample["site"]["element"], brow_survey.KNOTS)
        item = {
            "stroke": strand + 1,
            "segment": segment,
            "note": "Isolated brow_sweep. Ray counts refer to the original print.",
        }
        bindings = read(bundle, "houdini_parm_bindings.json")
        for name in ("front", "turn"):
            with np.load(bundle / name / "Brows.npz") as table:
                start = bindings[name]["brow_sweep"]["value"]
                end = start + all_steps.get("brow_sweep", 0.0)
                if not 0.0 <= end <= brow_survey.HIGH:
                    raise ValueError("Brow sweep outside paired limits")
                curve = table["chart"][strand]
                item[name] = {
                    "samples": int(table["samples"][strand]),
                    "before_px": brow_survey.trace(curve, start).tolist(),
                    "after_px": brow_survey.trace(curve, end).tolist(),
                    "diameters_mm": (
                        table["diameter"][strand] * np.exp(end * table["load"][strand])
                    ).tolist(),
                }
        sample["brow"] = item
    if metadata["version"] >= 5 and metadata["views"][view].get("fan"):
        base = controls["fan"]["value"]
        sample["nearby_fan"] = nearby_fan(bundle, view, i, j, base, base + all_steps.get("fan", 0.0))
        if metadata["views"][view]["fan"].get("lower"):
            sample["nearby_fringe"] = nearby_fringe(bundle, view, i, j, all_steps)
    if metadata["version"] >= 5 and metadata["views"][view].get("freckles"):
        base = controls["freckles"]["value"]
        spot = nearby_freckle(bundle, view, i, j, base + all_steps.get("freckles", 0.0), base)
        sample["nearby_freckle"] = spot
        if spot:
            responses["freckles"] = {"unit": "ratio", "centre_width_mm_per_unit": spot[view]["dwidth_mm"]}
    display = np.zeros(3)
    with np.load(folder / "Lighting.npz", allow_pickle=False) as light:
        for key, rgb in zip(light["dials"], light["cell_gain_rgb"][:, j // 32, i // 32]):
            display += rgb * all_steps.get(key, 0.0)
            responses[str(key)] = {"unit": controls[key]["unit"], "cell_rgb_per_unit": rgb.tolist()}
        if "raw_gain_rgb" in light.files:
            pixel_rgb = np.zeros(3)
            for key, rgb, raw in zip(
                light["dials"], light["gain_rgb"][:, j, i], light["raw_gain_rgb"][:, j, i]
            ):
                responses[str(key)].update(pixel_rgb_per_unit=rgb.tolist(), raw_rgb_per_unit=raw.tolist())
                pixel_rgb += rgb * all_steps.get(key, 0.0)
            sample.update(
                intercept_rgb=light["intercept_rgb"][j, i].tolist(),
                local_pixel_rgb_change=pixel_rgb.tolist(),
            )
    pigment_file = folder / "Pigments.npz"
    if pigment_file.exists():
        with np.load(pigment_file, allow_pickle=False) as pigment:
            unique = np.flatnonzero((pigment["x"] == i) & (pigment["y"] == j))
            if len(unique):
                index = unique.item()
                variation = np.zeros(3)
                for key, rgb in zip(pigment["keys"], pigment["derivative"][:, index]):
                    variation += rgb * all_steps.get(key, 0.0)
                    responses[str(key)] = {"unit": "ratio", "linear_color_per_unit": rgb.tolist()}
                sample["pigment"] = {
                    "rest_chart_mm": pigment["chart_mm"][index].tolist(),
                    "base_linear_rgb": pigment["base"][index].tolist(),
                    "change_linear_rgb": variation.tolist(),
                    "space": "USD primvars:displayColor before light and brushes",
                }
            else:
                sample["pigment"] = None
    if (folder / "Costume.npz").is_file():
        with np.load(folder / "Costume.npz", allow_pickle=False) as costume:
            hits = np.flatnonzero((costume["x"] == i) & (costume["y"] == j))
            if hits.size:
                idx = hits.item()
                rgb = costume["derivative"][idx]
                responses["clothshade"] = {"unit": "ratio", "linear_color_per_unit": rgb.tolist()}
                sample["costume"] = str(costume["materials"][costume["index"][idx]])
                sample["pigment"] = {
                    "local_mm": costume["chart_mm"][idx].tolist(),
                    "base_linear_rgb": costume["base"][idx].tolist(),
                    "change_linear_rgb": (rgb * all_steps.get("clothshade", 0.0)).tolist(),
                    "space": "USD primvars:displayColor before light and brushes",
                }
    if (folder / "Hair.npz").is_file():
        with np.load(folder / "Hair.npz", allow_pickle=False) as atlas:
            if "coverage" in atlas:
                sample["hair_coverage"] = float(atlas["coverage"][j, i])
    if sample.get("hair_guide"):
        with np.load(folder / "Hair.npz", allow_pickle=False) as atlas:
            if "width" in atlas:
                from atelier.feather_survey import diameter

                ends = atlas["width"][j, i]
                old = float(diameter(ends, 0.0))
                if old > 0.0:
                    step = all_steps.get("feather", 0.0)
                    sample["filament"] = {
                        "width_mm": old,
                        "proposed_width_mm": float(diameter(ends, step)),
                        "feather_delta": step,
                        "address": "Original USD strand segment and interpolation weight",
                    }
            rgb = atlas["derivative"][j, i]
            responses["streak"] = {"unit": "ratio", "linear_color_per_unit": rgb.tolist()}
            gain = rgb * all_steps.get("streak", 0.0)
            if "shading" in atlas:
                light = atlas["shading"][j, i]
                responses["hairshade"] = {"unit": "ratio", "linear_color_per_unit": light.tolist()}
                gain = gain + light * all_steps.get("hairshade", 0.0)
            sample["pigment"] = {
                "base_linear_rgb": atlas["base"][j, i].tolist(),
                "change_linear_rgb": gain.tolist(),
                "space": "USD primvars:displayColor before light and brushes",
            }
    sample.update(
        derivatives=responses,
        settings=settings,
        local_move_px=movement.tolist() if obj else None,
        local_cell_rgb_change=display.tolist(),
    )
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Path to Survey")
    parser.add_argument("view", choices=("front", "turn"))
    parser.add_argument("x", type=int)
    parser.add_argument("y", type=int)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--change", metavar="KEY=DELTA", action="append", default=[])
    args = parser.parse_args()
    try:
        changes = {}
        for pair in args.change:
            key, value = pair.split("=", 1)
            if key in changes:
                raise ValueError("Specify each change only once")
            changes[key] = float(value)
        report = pixel(args.bundle, args.view, args.x, args.y, args.follow, changes)
    except (ValueError, KeyError, FileNotFoundError) as err:
        parser.error(str(err))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
