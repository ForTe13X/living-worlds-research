# SPDX-License-Identifier: MIT
"""Offline tests for the dual-paradigm Rebel Muse portrait survey schema bridge."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BRIDGE_PATH = REPO_ROOT / "research" / "portrait_survey_houdini" / "survey" / "atelier_bridge.py"


def _load_bridge():
    name = "_test_portrait_atelier_bridge"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, BRIDGE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load portrait bridge module at {BRIDGE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _synthetic_atelier_manifest(version: int = 5) -> dict:
    return {
        "version": version,
        "grid": [768, 1024],
        "regions": ["Ground", "Forehead", "Cheek", "Lip"],
        "views": {
            "front": {
                "camera": {"lens_mm": 85.0, "aperture_mm": 24.0},
                "glints": [
                    {"guide": "Right pupil", "anchor": {"xy": [308.41, 306.22], "peak": 0.92}},
                    {"guide": "Left pupil", "anchor": {"xy": [442.10, 305.80], "peak": 0.89}},
                ],
                "deltaE00": {"skin_median": 2.1},
                "coverage": {"alpha_iou": 0.94},
                "hair": {"iou": 0.927},
            },
            "turn": {
                "camera": {"lens_mm": 85.0, "aperture_mm": 24.0},
                "glints": [
                    {"guide": "Right pupil", "anchor": {"xy": [345.08, 341.22], "peak": 0.91}},
                ],
                "deltaE00": {"skin_median": 2.4},
                "felt": {"abs_mean_px": 1.8},
            },
        },
    }


def _synthetic_portrait_survey_manifest() -> dict:
    return {
        "schema": "portrait_survey_bundle/v1",
        "views": {
            "A": {
                "width": 768,
                "height": 1024,
                "camera": {"focal_mm": 87.22, "haperture_mm": 24.0},
                "region_px": {"skin_tzone": 1200, "lips": 410},
            },
            "B": {
                "width": 768,
                "height": 1024,
                "camera": {"focal_mm": 87.22, "haperture_mm": 24.0},
                "region_px": {"hat": 3200},
            },
        },
        "lighting": {
            "corneal_probes": {
                "A": {
                    "R": {"primary": {"centroid_px": [308.50, 306.00], "azimuth_deg": -4.6, "elevation_deg": 14.5, "kelvin_cct": 5460}},
                    "L": {"primary": {"centroid_px": [442.40, 306.10], "azimuth_deg": -4.5, "elevation_deg": 14.6, "kelvin_cct": 5460}},
                },
                "B": {
                    "R": {"primary": {"centroid_px": [345.00, 341.20], "azimuth_deg": -7.8, "elevation_deg": 16.0, "kelvin_cct": 5460}},
                },
            }
        },
        "metrics": {
            "mean_px_A": 2.08,
            "eye_nose_lip_px_A": 1.34,
            "silhouette_iou_oval_A": 0.954,
            "mean_px_B": 3.69,
            "eye_nose_lip_px_B": 2.43,
            "silhouette_iou_oval_B": 0.914,
        },
    }


@unittest.skipUnless(BRIDGE_PATH.is_file(), "portrait_survey_houdini bridge not present")
class PortraitBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bridge = _load_bridge()

    def test_schema_discriminator_and_rejection(self):
        for ver in (1, 2, 3, 4, 5):
            self.assertEqual(
                self.bridge.detect_schema(_synthetic_atelier_manifest(ver)),
                f"atelier/v{ver}",
            )
        self.assertEqual(
            self.bridge.detect_schema(_synthetic_portrait_survey_manifest()),
            "portrait_survey_bundle/v1",
        )
        for bad in (
            {},
            {"version": 99, "views": {"front": {}}},
            {"version": 5, "views": {"side": {}}},
            {"schema": "unknown/v1", "views": {"A": {}}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.bridge.detect_schema(bad)

    def test_bidirectional_view_aliases(self):
        for alias in ("A", "a", "front", "view_A", "viewA"):
            self.assertEqual(self.bridge.resolve_view_alias(alias, "canonical"), "front")
            self.assertEqual(self.bridge.resolve_view_alias(alias, "atelier"), "front")
            self.assertEqual(self.bridge.resolve_view_alias(alias, "letter"), "A")
        for alias in ("B", "b", "turn", "view_B", "viewB"):
            self.assertEqual(self.bridge.resolve_view_alias(alias, "canonical"), "turn")
            self.assertEqual(self.bridge.resolve_view_alias(alias, "atelier"), "turn")
            self.assertEqual(self.bridge.resolve_view_alias(alias, "letter"), "B")
        with self.assertRaises(KeyError):
            self.bridge.resolve_view_alias("C")
        with self.assertRaises(ValueError):
            self.bridge.resolve_view_alias("A", target="invalid")

    def test_load_and_compare_synthetic_manifests_without_external_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            at_dir = root / "atelier_v5"
            hg_dir = root / "portrait_v1"
            at_dir.mkdir()
            hg_dir.mkdir()

            (at_dir / "survey_manifest.json").write_text(
                json.dumps(_synthetic_atelier_manifest(5)), encoding="utf-8"
            )
            (at_dir / "houdini_parm_bindings.json").write_text(
                json.dumps({"front": {"smile": 0.0, "gaze": 0.0}, "turn": {"smile": 0.85}}),
                encoding="utf-8",
            )
            (hg_dir / "survey_manifest.json").write_text(
                json.dumps(_synthetic_portrait_survey_manifest()), encoding="utf-8"
            )
            (hg_dir / "houdini_parm_bindings.json").write_text(
                json.dumps(
                    {
                        "bindings": [
                            {
                                "group": "identity",
                                "survey_key": "identity.w_id_abs_humgen.Eye Height",
                                "houdini_parm": "/obj/rebel_muse/hg_id_eye_height",
                                "value": 0.42,
                            },
                            {
                                "group": "identity",
                                "survey_key": "identity.w_id_abs_humgen.eye_height",
                                "houdini_parm": "/obj/rebel_muse/hg_id_eye_height_2",
                                "value": -0.15,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            u_at = self.bridge.load_survey(at_dir)
            u_hg = self.bridge.load_survey(hg_dir / "survey_manifest.json")

            self.assertEqual(u_at.schema, "atelier/v5")
            self.assertEqual(u_at.paradigm, "atelier_painterly")
            self.assertEqual(u_at.bindings_count, 3)
            self.assertEqual(u_at.get_view("A").native_name, "front")
            self.assertEqual(u_at.get_view("B").letter_name, "B")
            self.assertEqual(u_at.get_view("front").focal_mm, 85.0)

            self.assertEqual(u_hg.schema, "portrait_survey_bundle/v1")
            self.assertEqual(u_hg.paradigm, "humgen_anatomical")
            self.assertEqual(u_hg.bindings_count, 2)
            self.assertEqual(u_hg.get_view("front").native_name, "A")
            self.assertEqual(u_hg.get_view("turn").native_name, "B")
            self.assertAlmostEqual(u_hg.get_view("A").focal_mm, 87.22)

            summary = u_hg.summary()
            self.assertEqual(summary["grid_wh"], [768, 1024])
            self.assertEqual(set(summary["views"]), {"front", "turn"})

            cmp = self.bridge.compare_surveys(u_hg, u_at)
            self.assertTrue(cmp["shared_views"]["front"]["grid_match"])
            self.assertTrue(cmp["shared_views"]["turn"]["grid_match"])
            self.assertEqual(cmp["shared_views"]["front"]["aliases"], ["A", "front"])
            self.assertEqual(cmp["shared_views"]["turn"]["aliases"], ["B", "turn"])
            for view_name in ("front", "turn"):
                agreements = cmp["shared_views"][view_name]["glint_agreement"]
                self.assertTrue(agreements)
                for row in agreements:
                    self.assertLess(row["dist_px"], 0.5)

            # Loading a single-view bundle without bindings also works cleanly.
            single_dir = root / "single_view"
            single_dir.mkdir()
            only_a = _synthetic_portrait_survey_manifest()
            del only_a["views"]["B"]
            (single_dir / "survey_manifest.json").write_text(json.dumps(only_a), encoding="utf-8")
            u_single = self.bridge.load_survey(single_dir)
            self.assertEqual(u_single.bindings_count, 0)
            self.assertEqual(u_single.get_view("front").letter_name, "A")
            with self.assertRaises(KeyError):
                u_single.get_view("turn")

    def test_builtin_self_test_passes(self):
        self.bridge.self_test()
