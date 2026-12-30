# SPDX-License-Identifier: MIT
"""Unified reader & schema bridge across BOTH Rebel Muse portrait survey paradigms:

1. **Atelier procedural painterly survey** (``research/houdini_22_bridge/atelier/``,
   ``version: 1..5``, views ``front`` / ``turn``): 100% MIT/CC0 procedural Houdini
   Copernicus/Solaris pipeline built on NAVER Anny / MPFB2 topology, multi-exposure
   appearance regression, brushwork/weft/felt fields, and ``Rebel-Muse.usda``.
2. **HumGen V4 anatomical 3D portrait survey** (``research/portrait_survey_houdini/``,
   ``schema: "portrait_survey_bundle/v1"``, views ``A`` / ``B``): local-firewalled
   HumGen V4 parametric facial basis (``K_id=68``, ``K_facs=89``), 478-landmark
   differentiable fit, 4-eye corneal light-probe, Order-2 SH photometry, and
   delighted relightable UV maps bound to live ``/obj/rebel_muse`` Houdini parms.

This bridge discriminates both schemas explicitly, provides bidirectional view
aliases (``front <-> A``, ``turn <-> B``), normalises camera, corneal glint/probe,
lighting, region, and Houdini parameter binding views, and ships a ``--self-test``
CLI that works offline on synthetic or real survey bundles.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_PORTRAIT_SURVEY = "portrait_survey_bundle/v1"
SCHEMA_ATELIER_PREFIX = "atelier/v"

# Bidirectional canonical view aliases
VIEW_TO_CANONICAL = {
    "A": "front", "a": "front", "front": "front", "view_A": "front", "viewA": "front",
    "B": "turn", "b": "turn", "turn": "turn", "view_B": "turn", "viewB": "turn",
}
VIEW_TO_LETTER = {"front": "A", "turn": "B"}
VIEW_TO_ATELIER = {"A": "front", "B": "turn", "front": "front", "turn": "turn"}


def resolve_view_alias(view: str, target: str = "canonical") -> str:
    """Resolve any view key (``A``/``B``/``front``/``turn``) to ``canonical`` (front/turn),
    ``letter`` (A/B), or ``atelier`` (front/turn)."""
    if view not in VIEW_TO_CANONICAL:
        raise KeyError(f"Unknown portrait survey view alias: {view!r} (expected A/B/front/turn)")
    canon = VIEW_TO_CANONICAL[view]
    if target in ("canonical", "atelier"):
        return canon
    if target == "letter":
        return VIEW_TO_LETTER[canon]
    raise ValueError(f"Unknown target format: {target!r}")


def detect_schema(manifest: dict[str, Any]) -> str:
    """Explicit schema discriminator between ``portrait_survey_bundle/v1`` and ``atelier/v<N>``."""
    schema = manifest.get("schema")
    if isinstance(schema, str) and schema.startswith("portrait_survey_bundle/"):
        return schema
    ver = manifest.get("version")
    views = manifest.get("views")
    if isinstance(ver, int) and ver in (1, 2, 3, 4, 5) and isinstance(views, dict):
        if "front" in views or "turn" in views:
            return f"{SCHEMA_ATELIER_PREFIX}{ver}"
    raise ValueError(
        f"Unrecognised portrait survey manifest schema (keys={sorted(manifest.keys())[:10]})"
    )


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass
class NormalizedView:
    canonical_name: str  # "front" or "turn"
    letter_name: str     # "A" or "B"
    native_name: str     # "A"/"B" or "front"/"turn"
    grid_wh: tuple[int, int]
    focal_mm: float | None
    aperture_mm: float | None
    glints_px: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class UnifiedPortraitSurvey:
    schema: str
    paradigm: str  # "humgen_anatomical" | "atelier_painterly"
    source_dir: Path | None
    grid_wh: tuple[int, int]
    regions: list[str]
    views: dict[str, NormalizedView]  # keyed by canonical "front" / "turn"
    bindings_count: int
    bindings_summary: list[dict[str, Any]]
    raw_manifest: dict[str, Any]
    raw_bindings: Any

    def get_view(self, key: str) -> NormalizedView:
        """Retrieve a view by ANY alias (``A``, ``B``, ``front``, ``turn``)."""
        canon = resolve_view_alias(key, "canonical")
        if canon not in self.views:
            raise KeyError(f"View {key!r} (canonical {canon!r}) not present in {list(self.views)}")
        return self.views[canon]

    def summary(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "paradigm": self.paradigm,
            "grid_wh": list(self.grid_wh),
            "n_regions": len(self.regions),
            "views": {
                k: {
                    "letter": v.letter_name,
                    "native": v.native_name,
                    "grid_wh": list(v.grid_wh),
                    "focal_mm": v.focal_mm,
                    "aperture_mm": v.aperture_mm,
                    "n_glints": len(v.glints_px),
                    "glints_xy": [g["xy"] for g in v.glints_px],
                    "metrics": v.metrics,
                }
                for k, v in self.views.items()
            },
            "bindings_count": self.bindings_count,
        }


def _normalize_portrait_survey(
    manifest: dict[str, Any], bindings: dict[str, Any] | None, source_dir: Path | None
) -> UnifiedPortraitSurvey:
    schema = detect_schema(manifest)
    raw_views = manifest.get("views", {})
    m_all = manifest.get("metrics", {})
    probes = manifest.get("lighting", {}).get("corneal_probes", {})
    views: dict[str, NormalizedView] = {}
    grid = (768, 1024)
    regions: list[str] = []

    for native_v in ("A", "B"):
        if native_v not in raw_views:
            continue
        vb = raw_views[native_v]
        w = int(vb.get("width", 768))
        h = int(vb.get("height", 1024))
        grid = (w, h)
        if not regions and isinstance(vb.get("region_px"), dict):
            regions = list(vb["region_px"].keys())
        cam = vb.get("camera") or {}
        glints = []
        vp = probes.get(native_v, {})
        for side in ("R", "L"):
            prim = (vp.get(side) or {}).get("primary")
            if prim and "centroid_px" in prim:
                glints.append({
                    "eye": f"{native_v}-{side}",
                    "xy": [float(prim["centroid_px"][0]), float(prim["centroid_px"][1])],
                    "azimuth_deg": prim.get("azimuth_deg"),
                    "elevation_deg": prim.get("elevation_deg"),
                    "kelvin": prim.get("kelvin_cct"),
                })
        v_metrics = {
            k: m_all[k]
            for k in (
                f"mean_px_{native_v}", f"eye_nose_lip_px_{native_v}",
                f"iris_center_px_{native_v}", f"silhouette_iou_oval_{native_v}",
                f"hat_silhouette_iou_{native_v}",
            )
            if k in m_all
        }
        canon = resolve_view_alias(native_v, "canonical")
        views[canon] = NormalizedView(
            canonical_name=canon,
            letter_name=native_v,
            native_name=native_v,
            grid_wh=(w, h),
            focal_mm=float(cam["focal_mm"]) if "focal_mm" in cam else None,
            aperture_mm=float(cam.get("haperture_mm", cam.get("horizontal_aperture_mm")))
            if ("haperture_mm" in cam or "horizontal_aperture_mm" in cam) else None,
            glints_px=glints,
            metrics=v_metrics,
            raw=vb,
        )

    b_rows = (bindings or {}).get("bindings", []) if isinstance(bindings, dict) else []
    summary_rows = [
        {"group": r.get("group"), "key": r.get("survey_key"), "parm": r.get("houdini_parm"), "value": r.get("value")}
        for r in b_rows
    ]
    return UnifiedPortraitSurvey(
        schema=schema,
        paradigm="humgen_anatomical",
        source_dir=source_dir,
        grid_wh=grid,
        regions=regions,
        views=views,
        bindings_count=len(b_rows),
        bindings_summary=summary_rows,
        raw_manifest=manifest,
        raw_bindings=bindings,
    )


def _normalize_atelier(
    manifest: dict[str, Any], bindings: dict[str, Any] | None, source_dir: Path | None
) -> UnifiedPortraitSurvey:
    schema = detect_schema(manifest)
    grid_raw = manifest.get("grid", [768, 1024])
    grid = (int(grid_raw[0]), int(grid_raw[1]))
    regions = [str(r) for r in manifest.get("regions", [])]
    raw_views = manifest.get("views", {})
    views: dict[str, NormalizedView] = {}

    for native_v in ("front", "turn"):
        if native_v not in raw_views:
            continue
        vb = raw_views[native_v]
        cam = vb.get("camera") or {}
        glints = []
        for g in vb.get("glints") or []:
            anch = g.get("anchor") or {}
            if "xy" in anch:
                glints.append({
                    "eye": g.get("guide", "eye"),
                    "xy": [float(anch["xy"][0]), float(anch["xy"][1])],
                    "peak": anch.get("peak"),
                })
        v_metrics: dict[str, Any] = {}
        if isinstance(vb.get("deltaE00"), dict):
            v_metrics["deltaE00"] = vb["deltaE00"]
        if isinstance(vb.get("coverage"), dict) and "alpha_iou" in vb["coverage"]:
            v_metrics["alpha_iou"] = vb["coverage"]["alpha_iou"]
        if isinstance(vb.get("hair"), dict) and "iou" in vb["hair"]:
            v_metrics["hair_iou"] = vb["hair"]["iou"]
        if isinstance(vb.get("felt"), dict) and "abs_mean_px" in vb["felt"]:
            v_metrics["felt_abs_mean_px"] = vb["felt"]["abs_mean_px"]
        views[native_v] = NormalizedView(
            canonical_name=native_v,
            letter_name=VIEW_TO_LETTER[native_v],
            native_name=native_v,
            grid_wh=grid,
            focal_mm=float(cam["lens_mm"]) if "lens_mm" in cam else None,
            aperture_mm=float(cam["aperture_mm"]) if "aperture_mm" in cam else None,
            glints_px=glints,
            metrics=v_metrics,
            raw=vb,
        )

    summary_rows = []
    if isinstance(bindings, dict):
        for v_key, ctrl_dict in bindings.items():
            if isinstance(ctrl_dict, dict):
                for parm, val in ctrl_dict.items():
                    summary_rows.append({"group": f"atelier_{v_key}", "key": f"{v_key}.{parm}", "parm": parm, "value": val})
    return UnifiedPortraitSurvey(
        schema=schema,
        paradigm="atelier_painterly",
        source_dir=source_dir,
        grid_wh=grid,
        regions=regions,
        views=views,
        bindings_count=len(summary_rows),
        bindings_summary=summary_rows,
        raw_manifest=manifest,
        raw_bindings=bindings,
    )


def load_survey(path: str | Path, bindings_path: str | Path | None = None) -> UnifiedPortraitSurvey:
    """Load EITHER an ``atelier`` (v1..v5) OR ``portrait_survey_bundle/v1`` survey folder or manifest."""
    p = Path(path)
    if p.is_dir():
        manifest_p = p / "survey_manifest.json"
        source_dir = p
    else:
        manifest_p = p
        source_dir = p.parent
    manifest = _read_json(manifest_p)
    bp = Path(bindings_path) if bindings_path else (source_dir / "houdini_parm_bindings.json")
    bindings = _read_json(bp) if bp.is_file() else None
    schema = detect_schema(manifest)
    if schema.startswith("portrait_survey_bundle/"):
        return _normalize_portrait_survey(manifest, bindings, source_dir)
    return _normalize_atelier(manifest, bindings, source_dir)


def compare_surveys(a: UnifiedPortraitSurvey, b: UnifiedPortraitSurvey) -> dict[str, Any]:
    """Compare two loaded surveys across shared canonical views (``front`` / ``turn``)."""
    out: dict[str, Any] = {
        "left": {"schema": a.schema, "paradigm": a.paradigm, "grid_wh": list(a.grid_wh), "bindings": a.bindings_count},
        "right": {"schema": b.schema, "paradigm": b.paradigm, "grid_wh": list(b.grid_wh), "bindings": b.bindings_count},
        "shared_views": {},
    }
    for canon in ("front", "turn"):
        if canon not in a.views or canon not in b.views:
            continue
        va, vb = a.views[canon], b.views[canon]
        # Pair closest corneal catchlights / glints between the two paradigms
        glint_deltas_px = []
        for ga in va.glints_px:
            if not vb.glints_px:
                break
            dists = [
                ((ga["xy"][0] - gb["xy"][0]) ** 2 + (ga["xy"][1] - gb["xy"][1]) ** 2) ** 0.5
                for gb in vb.glints_px
            ]
            j = min(range(len(dists)), key=lambda k: dists[k])
            glint_deltas_px.append({
                "left_eye": ga["eye"], "right_eye": vb.glints_px[j]["eye"],
                "dist_px": round(dists[j], 3),
            })
        out["shared_views"][canon] = {
            "aliases": [va.native_name, vb.native_name],
            "grid_match": va.grid_wh == vb.grid_wh,
            "focal_mm": [va.focal_mm, vb.focal_mm],
            "glint_agreement": glint_deltas_px,
        }
    return out


def self_test() -> None:
    """Offline unit self-test covering both schemas, view aliases, and comparison."""
    synth_hg = {
        "schema": SCHEMA_PORTRAIT_SURVEY,
        "views": {
            "A": {"width": 768, "height": 1024, "camera": {"focal_mm": 86.65, "haperture_mm": 24.0},
                  "region_px": {"skin_tzone": 100, "lips": 50}},
            "B": {"width": 768, "height": 1024, "camera": {"focal_mm": 86.65, "haperture_mm": 24.0},
                  "region_px": {"hat": 200}},
        },
        "lighting": {"corneal_probes": {
            "A": {"R": {"primary": {"centroid_px": [308.5, 306.0], "azimuth_deg": -5.0, "elevation_deg": 15.0}}},
            "B": {"R": {"primary": {"centroid_px": [345.0, 341.2], "azimuth_deg": -8.0, "elevation_deg": 18.0}}},
        }},
        "metrics": {"mean_px_A": 2.06, "mean_px_B": 3.60},
    }
    synth_hg_bind = {"bindings": [{"group": "identity", "survey_key": "identity.w_id_abs_humgen.Eye Depth",
                                   "houdini_parm": "/obj/rebel_muse/hg_id_eye_depth", "value": 0.45}]}
    synth_at = {
        "version": 5,
        "grid": [768, 1024],
        "regions": ["Ground", "Forehead", "Cheek", "Lip"],
        "views": {
            "front": {"camera": {"lens_mm": 85.0, "aperture_mm": 24.0},
                      "glints": [{"guide": "Left pupil", "anchor": {"xy": [308.41, 306.22], "peak": 0.9}}],
                      "deltaE00": {"skin_median": 2.1}},
            "turn": {"camera": {"lens_mm": 85.0, "aperture_mm": 24.0},
                     "glints": [{"guide": "Left pupil", "anchor": {"xy": [345.08, 341.22], "peak": 0.9}}],
                     "felt": {"abs_mean_px": 1.8}},
        },
    }
    synth_at_bind = {"front": {"smile": 0.0, "gaze": 0.0}, "turn": {"smile": 0.85, "gaze": -18.0}}

    assert detect_schema(synth_hg) == SCHEMA_PORTRAIT_SURVEY
    assert detect_schema(synth_at) == "atelier/v5"
    assert resolve_view_alias("A", "atelier") == "front"
    assert resolve_view_alias("turn", "letter") == "B"

    u_hg = _normalize_portrait_survey(synth_hg, synth_hg_bind, None)
    u_at = _normalize_atelier(synth_at, synth_at_bind, None)
    assert u_hg.get_view("front").native_name == "A"
    assert u_hg.get_view("B").canonical_name == "turn"
    assert u_at.get_view("A").native_name == "front"
    assert u_at.get_view("turn").letter_name == "B"
    cmp = compare_surveys(u_hg, u_at)
    assert cmp["shared_views"]["front"]["grid_match"] is True
    assert cmp["shared_views"]["front"]["glint_agreement"][0]["dist_px"] < 0.5
    assert cmp["shared_views"]["turn"]["glint_agreement"][0]["dist_px"] < 0.5
    print("[atelier_bridge] self-test PASS:", json.dumps(cmp, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run offline dual-schema self-test")
    ap.add_argument("--survey", action="append", default=[], help="Survey directory or survey_manifest.json (pass 1 or 2 to compare)")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    loaded = [load_survey(p) for p in args.survey]
    if len(loaded) == 1:
        print(json.dumps(loaded[0].summary(), indent=2))
    elif len(loaded) >= 2:
        print(json.dumps(compare_surveys(loaded[0], loaded[1]), indent=2))
    elif not args.self_test:
        ap.print_help()


if __name__ == "__main__":
    main()
