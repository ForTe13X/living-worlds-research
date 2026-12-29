"""Package a standalone offline viewer. Full precision remains in the survey files."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

from .sitting import HEIGHT, WIDTH

TEMPLATE = Path(__file__).with_name("inspector.html.in")


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf8"))


def rows(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def encode(blob):
    return base64.b64encode(blob).decode("ascii")


def compress(data):
    return encode(zlib.compress(memoryview(np.ascontiguousarray(data)).cast("B"), level=6))


def pack_field(grid, components=1):
    """Keep each raster's storage type and pixel stride beside its payload."""
    expected = (HEIGHT, WIDTH) if components == 1 else (HEIGHT, WIDTH, components)
    if grid.shape != expected:
        raise ValueError(f"Expected a {expected} field, got {grid.shape}")
    kind = grid.dtype.str
    if kind not in ("|u1", "|i1", "<u2", "<i2", "<i4", "<f4"):
        raise ValueError(f"Unsupported field storage {kind}")
    return {"type": kind, "channels": components, "data": compress(grid)}


def fixed(data, scale, dtype):
    q = np.rint(np.asarray(data, dtype=float) * scale)
    span = np.iinfo(dtype)
    if not np.isfinite(q).all() or np.min(q) < span.min or np.max(q) > span.max:
        raise ValueError(f"Out of range for {dtype} at scale {scale}")
    return q.astype(dtype)


def pack_light(gain, span):
    # One stored unit is 1/64 of a display level across the *measured*
    # control interval. Predict along rows and decorrelate the RGB bands
    # before deflate. The differences wrap in signed 16-bit arithmetic.
    units = fixed(gain, 64 * span, "<i2")
    bands = np.moveaxis(units, -1, 0).copy(order="C")
    bands[0] -= bands[1]
    bands[2] -= bands[1]
    bands[:, :, 1:] -= bands[:, :, :-1].copy()
    planes = bands.view("u1").reshape(3, HEIGHT, WIDTH, 2).transpose(0, 3, 1, 2)
    return {"scale": 64 * span, "encoded": compress(planes)}


def pack(folder, plate, bindings):
    summary = read(folder, "Summary.json")
    marks = read(folder, "Landmarks.json")
    lookup = {r["id"]: r for r in marks}
    for r in rows(folder, "Jacobian.csv"):
        entry = lookup[int(r["id"])]
        entry.setdefault("J", {})[r["control"]] = [float(r["dx_per_unit"]), float(r["dy_per_unit"])]
    info = {
        "summary": summary,
        "controls": bindings,
        "marks": marks,
        "objects": read(folder, "Objects.json"),
        "image": encode(plate.read_bytes()),
        "matches": rows(folder, "Matches.csv"),
        "table": rows(folder, "Regions.csv"),
        "csv": encode((folder / "Landmarks.csv").read_bytes()),
    }
    if summary.get("spark"):
        with np.load(folder / "Spark.npz", allow_pickle=False) as spark:
            count = summary["spark"]["samples"]
            address = spark["address"]
            side = spark["side"]
            chart = spark["chart"]
            panes = spark["panes"]
            colors = spark["colors"]
            if (
                count <= 0
                or address.shape != (count,)
                or len(np.unique(address)) != count
                or np.min(address) < 0
                or np.max(address) >= WIDTH * HEIGHT
                or side.shape != (count,)
                or set(side) != {0, 1}
                or panes.shape != (2, 3, 5)
                or colors.shape != (3, 3)
                or chart.shape != (count, 3, 6)
                or not all(np.isfinite(a).all() for a in (panes, colors, chart))
                or np.any(panes[..., 2:4] <= 0)
                or not np.allclose(chart[..., 0].sum(1), 1)
                or bindings["spark"]["kind"] != "pigment"
            ):
                raise ValueError("Incomplete reflection chart")
            info["spark"] = {
                "address": compress(address.astype("<i4")),
                "side": compress(side.astype("u1")),
                "chart": compress(chart.astype("<f4")),
                "panes": panes.tolist(),
                "colors": colors.tolist(),
            }
    if shape := summary.get("brows"):
        n, m = shape["count"], shape["knots"]
        with np.load(folder / "Brows.npz") as dataset:
            a, w, d, hits = (dataset[k] for k in ("chart", "diameter", "load", "samples"))
            if (
                a.shape != (n, m, shape["terms"], 2)
                or w.shape != (n, m)
                or d.shape != (n,)
                or hits.shape != (n,)
                or hits.sum() != shape["samples"]
                or not all(np.isfinite(t).all() for t in (a, w, d))
                or w.min() <= 0
                or bindings["brow_sweep"]["kind"] != "motion"
                or info["objects"][shape["object_id"]]["path"] != "/World/Face/Brows"
            ):
                raise ValueError("Incomplete brow stroke chart")
            info["brows"] = {
                "chart": compress(a.astype("<f4")),
                "diameter": compress(w.astype("<f4")),
                "load": d.tolist(),
                "hits": hits.tolist(),
            }
    if summary.get("fan"):
        fan = read(folder, "Fan.json")
        count = summary["fan"]["tufts"]
        if np.shape(fan["guides"]) != (count, 2) or np.shape(fan["curves"]) != (count, 9, 5, 2):
            raise ValueError("Incomplete upper lash paths")
        info["fan"] = fan
        if lower := summary["fan"].get("lower"):
            fringe = read(folder, "Fringe.json")
            count = lower["count"]
            if (
                count != 28
                or len(fringe["strokes"]) != count
                or any(
                    np.shape(fringe["paths"][name]["coefficients"]) != (count, 9, 9, 2)
                    for name in ("lid", "blink")
                )
            ):
                raise ValueError("Incomplete lower lash paths")
            info["fringe"] = fringe
    if summary.get("freckles"):
        info["spots"] = [
            {k: int(x) if k == "site" else float(x) for k, x in line.items()}
            for line in rows(folder, "Freckles.csv")
        ]
        if [s["site"] for s in info["spots"]] != list(range(1, summary["freckles"]["sites"] + 1)):
            raise ValueError("Incomplete or unordered freckle survey")
    fields = {}
    with np.load(folder / "Projection.npz", allow_pickle=False) as maps:
        depth = maps["depth_mm"]
        if depth.shape != (HEIGHT, WIDTH):
            raise ValueError("Unknown survey grid")
        fields["depth"] = pack_field(fixed(np.where(depth > 0.0, depth - 1200.0, 0.0), 100, "<u2"))
        fields["object"] = pack_field(fixed(maps["object_id"], 1, "u1"))
        fields["element"] = pack_field(maps["element"].astype("<i4"))
        fields["region"] = pack_field(maps["region"])
        fields["coverage"] = pack_field(fixed(maps["coverage"], 255, "u1"))
        fields["uv"] = pack_field(fixed(np.clip(maps["weights"], 0.0, 1.0), 65535, "<u2"), 2)
        fields["normal"] = pack_field(fixed(maps["normal"], 127, "i1"), 3)
    with np.load(folder / "Comparison.npz", allow_pickle=False) as maps:
        fields["de"] = pack_field(fixed(maps["deltaE00"], 100, "<u2"))
        fields["support"] = pack_field(maps["support"])
        fields["shift"] = pack_field(fixed(maps["anchor_to_render_px"], 256, "<i2"), 2)
        fields["scatter"] = pack_field(fixed(np.where(maps["support"], maps["scatter_px"], 0), 100, "<u2"))
        fields["error"] = pack_field(fixed(maps["held_error_px"], 1000, "<u2"))
        fields["angle"] = pack_field(fixed(maps["angle_deg"] + 1.0, 1, "u1"))
        angles = ["render_flow", "anchor_flow"]
        if "tangent_flow" in maps:
            angles.append("tangent_flow")
            fields["tangentGap"] = pack_field(fixed(maps["tangent_deg"] + 1.0, 1, "u1"))
            fields["tangentCoverage"] = pack_field(
                fixed(np.minimum(maps["tangent_flow"][:, :, 3], 1.0), 255, "u1")
            )
        for key in angles:
            a = maps[key]
            theta = (np.arctan2(a[:, :, 1], a[:, :, 0]) / (2 * np.pi)) % 1.0
            fields[key] = pack_field(fixed(np.stack([theta, a[:, :, 2]], axis=-1), 255, "u1"), 2)
    if summary.get("brush"):
        # The face and the pattern pieces are disjoint once coverage
        # exceeds 75%. Share one set of display fields and retain the
        # identifier so measurements never mix the two spatial scales.
        with np.load(folder / "Brush.npz", allow_pickle=False) as skin:
            maps = {
                k: skin[k] for k in ("flow", "anchor", "raw", "print", "axis_deg", "print_deg", "raw_deg")
            }
        if summary.get("weft"):
            with np.load(folder / "Weft.npz", allow_pickle=False) as lay:
                use = lay["flow"][..., 3] > 0.75
                if np.any(use & (maps["flow"][..., 3] > 0.75)):
                    raise ValueError("Overlapping face and costume axes")
                fields["onWeft"] = pack_field(use.astype(np.uint8))
                for k in maps:
                    maps[k][use] = lay[k][use]
        for name, dst in (
            ("flow", "skinFlow"),
            ("anchor", "skinGold"),
            ("print", "skinPrint"),
            ("raw", "skinRaw"),
        ):
            a = maps[name]
            theta = (np.arctan2(a[:, :, 1], a[:, :, 0]) / (2 * np.pi)) % 1.0
            fields[dst] = pack_field(fixed(np.stack([theta, a[:, :, 2]], axis=-1), 255, "u1"), 2)
        fields["skinCoverage"] = pack_field(fixed(np.clip(maps["flow"][:, :, 3], 0.0, 1.0), 255, "u1"))
        for k, dst in (("axis", "skinGap"), ("raw", "rawGap"), ("print", "printGap")):
            fields[dst] = pack_field(fixed(maps[k + "_deg"] + 1.0, 1, "u1"))
    if "guide_map" in summary["hair"]:
        info["brushes"] = [None]
        for r in rows(folder, "Hair.csv"):
            index = int(r["id"])
            if index == len(info["brushes"]):
                info["brushes"].append(
                    {"id": index, "name": r["guide"], "file": r["source"] + ".py", "knots": []}
                )
            brush = info["brushes"][index]
            if int(r["station"]) != len(brush["knots"]) or brush["name"] != r["guide"]:
                raise ValueError("Invalid guide numbering")
            brush["knots"].append(
                {
                    "t": float(r["t"]),
                    "rest": [float(r[k]) for k in ("x_px", "y_px", "depth_offset_mm", "spread_px")],
                    "projection": [float(r[k]) for k in ("dressed_x_px", "dressed_y_px")],
                }
            )
        with np.load(folder / "Hair.npz", allow_pickle=False) as maps:
            fields["brush"] = pack_field(fixed(maps["guide"], 1, "<u2"))
            fields["brushT"] = pack_field(fixed(maps["t"], 65535, "<u2"))
            if "coverage" in maps:
                fields["hairSample"] = pack_field(fixed(np.clip(maps["coverage"], 0.0, 1.0), 255, "u1"))
            if "width" in maps:
                fields["tipWidth"] = pack_field(maps["width"].astype("<f4"), 4)
    motions = {}
    with np.load(folder / "PixelMotion.npz", allow_pickle=False) as maps:
        # Local influences are ranked per one degree or mm, or 0.1 for
        # expression weights. Camera and head rigid motions stay selectable.
        rank = np.zeros((HEIGHT, WIDTH, 3), "f4")
        best = np.zeros((HEIGHT, WIDTH, 3), "u1")
        for index, key in enumerate(maps.files, 1):
            velocity = maps[key]
            motions[key] = compress(fixed(velocity, 256, "<i2"))
            if key in ("lens", "pitch", "roll", "yaw", "offsetx", "offsety", "lean", "shoulder"):
                continue
            size = 0.1 if bindings[key]["unit"] == "ratio" else 1.0
            v = np.linalg.norm(velocity, axis=2) * size
            code = np.full(v.shape, index, "u1")
            for j in range(3):
                take = (v > 0.01) & (v > rank[:, :, j])
                rank[:, :, j][take], v[take] = v[take], rank[:, :, j][take]
                best[:, :, j][take], code[take] = code[take], best[:, :, j][take]
        fields["best"] = pack_field(best, 3)
        info["keys"] = [""] + list(maps.files)
    with np.load(folder / "Lighting.npz", allow_pickle=False) as maps:
        info["lighting"] = {
            str(k): v.reshape(-1, 3).round(6).tolist() for k, v in zip(maps["dials"], maps["cell_gain_rgb"])
        }
        if "model" in summary["lighting"]:
            levels = maps["levels"]
            dials = maps["dials"]
            n = len(dials)
            intervals = np.diag(levels[1 : 1 + n] - levels[n + 1 : 1 + n * 2])
            info["meter"] = {
                str(k): pack_light(g, span) for k, g, span in zip(dials, maps["gain_rgb"], intervals)
            }
    if (folder / "Pigments.npz").exists():
        with np.load(folder / "Pigments.npz", allow_pickle=False) as notes:
            y, x = notes["y"], notes["x"]
            gain = notes["derivative"]
            info["zones"] = [""] + notes["keys"].tolist()
            peak = np.zeros((HEIGHT, WIDTH), "u1")
            rank = np.linalg.norm(gain, axis=2)
            peak[y, x] = np.where(rank.max(axis=0) > 0.0005, rank.argmax(axis=0) + 1, 0)
            fields["zone"] = pack_field(peak)
            for k, delta in zip(notes["keys"], gain):
                grid = np.zeros((HEIGHT, WIDTH, 3), "f4")
                grid[y, x] = delta
                info["meter"][str(k)] = pack_light(grid, 256.0)
    if "brushes" in info:
        with np.load(folder / "Hair.npz", allow_pickle=False) as atlas:
            for name, field in (("streak", "derivative"), ("hairshade", "shading")):
                if field in atlas:
                    gain = atlas[field]
                    scale = float(min(256.0, 500.0 / max(0.01, np.max(abs(gain)))))
                    info["meter"][name] = pack_light(gain, scale)
    if (folder / "Costume.npz").is_file():
        with np.load(folder / "Costume.npz", allow_pickle=False) as outfit:
            y, x = outfit["y"], outfit["x"]
            media = np.zeros((HEIGHT, WIDTH), "u1")
            media[y, x] = outfit["index"]
            info["materials"] = outfit["materials"].tolist()
            fields["costume"] = pack_field(media)
            grid = np.zeros((HEIGHT, WIDTH, 3), "f4")
            grid[y, x] = outfit["derivative"]
            scale = float(min(256.0, 500.0 / max(0.01, np.max(abs(grid)))))
            info["meter"]["clothshade"] = pack_light(grid, scale)
    return info | {"fields": fields, "motion": motions}


def build(survey, studies, dest):
    meta = read(survey, "survey_manifest.json")
    settings = read(survey, "houdini_parm_bindings.json")
    if meta["version"] not in (1, 2, 3, 4, 5) or meta["grid"] != [WIDTH, HEIGHT]:
        raise ValueError("Unknown survey format")
    anchor = survey / "Anchor.png"
    data = {
        "anchor": encode(anchor.read_bytes()),
        "regions": meta["regions"],
        "hash": hashlib.sha256(anchor.read_bytes()).hexdigest(),
        "plates": [],
    }
    for name in ("front", "turn"):
        study = studies / name
        if "studies" in meta:
            digest = hashlib.sha256((study / "manifest.json").read_bytes()).hexdigest()
            if digest != meta["studies"][name]:
                raise ValueError(f"The {name} study changed since measurement")
        plate = study / "Portrait.png"
        if (
            "files" in meta
            and hashlib.sha256(plate.read_bytes()).hexdigest()
            != read(study, "manifest.json")["files"]["Portrait.png"]
        ):
            raise ValueError(f"The {name} print has been replaced")
        data["plates"].append(pack(survey / name, plate, settings[name]))
    write_page(TEMPLATE, data, dest)


def write_page(path, data, dest):
    template = path.read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if template.count("__BUNDLE__") != 1:
        raise ValueError("Missing viewer data slot")
    page = template.replace("__BUNDLE__", payload.replace("<", r"\u003c"))
    dest = Path(dest)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    tmp.write_text(page, encoding="utf8")
    tmp.replace(dest)
    print(f"Viewer written to {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("survey", "portraits", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    build(args.survey, args.portraits, args.out)
