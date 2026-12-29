# SPDX-License-Identifier: MIT
"""Numerical regressions that do not require Blender or any licensed mesh."""

import unittest
from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace

import numpy as np

from showcases.blakey import stage_camera as stage
from showcases.cinematography import camera_path, focus_pull, rack_focus
from showcases.keaton import biomech_solver as gait
from showcases.keaton import framing


class CameraTests(unittest.TestCase):
    marks = ((0, (0, 1)), (2, (1, 2)), (2.5, (2, 1)), (6, (5, 1)))

    def test_ensemble_cues_rack_in_diopters_at_the_actual_handoff(self):
        depths = np.tile([4.0, 2.0, 3.0, 6.0, 8.0], (288, 1))
        focus = stage.focus_track(depths)
        np.testing.assert_allclose(focus[[0, 70, 136, 218, -1]], [3.2, 2, 4, 3, 3.2])
        self.assertEqual((stage.ROLL + 1, stage.SAX + 1), (126, 148))
        for cue, a, b in [(stage.ROLL, 2, 4), (stage.SAX, 4, 3)]:
            diopters = 1 / focus[cue - 1 : cue + 1]
            self.assertAlmostEqual(diopters.mean(), 0.5 / a + 0.5 / b)
        depths[70, 1] = 1
        filtered = stage.focus_track(depths)
        self.assertEqual(filtered.argmin(), 70)
        self.assertGreater(filtered.min(), 1.5)
        for invalid in (depths[:-1], depths[:, 1:], depths * np.nan, -depths):
            with self.assertRaises(ValueError):
                stage.focus_track(invalid)

    def test_ensemble_pass_opens_lens_for_the_exchange(self):
        eyes = np.tile(
            [[0, 0, 1.3], [-1, -0.7, 1.6], [1, -0.7, 1.6], [-1.5, -0.4, 1.6], [2, 0, 1.3]], (288, 1, 1)
        )
        shot = stage.stage_track(eyes)
        self.assertGreater(shot.lens_mm[70], 40.9)
        self.assertLess(shot.lens_mm[143], 35.1)
        self.assertGreater(shot.lens_mm[217], 40.9)
        self.assertGreater(shot.audit["min_active_eye_margin"], 0.1)
        self.assertGreater(shot.audit["min_handoff_trio_margin"], 0.05)
        self.assertLess(shot.audit["max_active_defocus_px_1080p"], 2)
        self.assertLess(shot.audit["max_focus_step_diopters"], 0.025)
        self.assertLess(np.max(np.linalg.norm(np.diff(shot.positions, axis=0), axis=1)) * 24, 1)

    def test_park_tracking_does_not_blend_across_cuts(self):
        plan = [
            SimpleNamespace(frame=i + 1, shot_id=i // 16 + 1, root_pos=[i // 16 * 20, i, 0.9])
            for i in range(48)
        ]
        rail = framing.plan_rail(plan)
        for point in plan:
            u, anchor = rail[point.frame]
            np.testing.assert_allclose(anchor, point.root_pos, atol=1e-10)
            self.assertAlmostEqual(u, ((point.frame - 1) % 16) / 15)

    def test_park_lens_depth_and_foot_clearance_are_independent(self):
        # Off-axis eyes are 5 m from the lens, 4 m from the focal plane origin.
        camera = (np.zeros(3), np.array([0.0, 1.0, 0.0]), 40.0)
        eyes = np.array([3.0, 4.0, 0.0])
        hat = np.array([[0.0, 4.0, 0.9]])
        shoe = np.array([[0.0, 4.0, -1.1]])
        metrics = framing.frame_measurements(camera, eyes, hat, shoe)
        self.assertAlmostEqual(metrics["focus_m"], 4.0)
        self.assertLess(metrics["shoe_margin"], 0)
        row = {"frame": 72, "shot_id": 1, "camera": metrics}
        with self.assertRaisesRegex(ValueError, "72"):
            framing.require_framing([row])
        closeup = framing.frame_measurements(camera, eyes, hat)
        self.assertTrue(framing.framing_passes(dict(row, shot_id=2, camera=closeup)))
        self.assertFalse(framing.framing_passes(dict(row, camera=closeup)))
        with self.assertRaises(ValueError):
            framing.frame_measurements(camera, eyes, -hat)

    def test_park_opening_and_departure_keep_the_leading_shoe_and_crown(self):
        root = np.array([0.0, 0.0, 0.90])
        hat = np.array([[-0.15, -0.27, 1.78], [0.15, -0.2, 1.78]])
        eyes = np.array([0.0, -0.12, 1.60])
        shoes = np.array([[-0.13, -0.45, 0.0], [0.13, 0.36, 0.0]])
        for shot, start, count in [(1, 1, 112), (3, 241, 48)]:
            for i in range(count):
                camera = framing.park_camera(shot, i / (count - 1), (start + i - 1) / 24, root)
                metrics = framing.frame_measurements(camera, eyes, hat, shoes)
                framing.require_framing([{"frame": start + i, "shot_id": shot, "camera": metrics}])

    def test_clamped_marks_and_c2_continuity(self):
        times, positions = zip(*self.marks)
        np.testing.assert_allclose(camera_path(self.marks, times), positions, atol=1e-12)
        h = 1e-4
        for t in times:
            samples = camera_path(self.marks, t + np.arange(-2, 3) * h)
            velocity = np.diff(samples, axis=0) / h
            np.testing.assert_allclose(velocity[1], velocity[2], atol=0.002)
            if t in times[1:-1]:
                acceleration = np.diff(velocity, axis=0) / h
                np.testing.assert_allclose(acceleration[0], acceleration[2], atol=0.005)
                self.assertGreater(np.linalg.norm(velocity[1]), 0.1)
            else:
                np.testing.assert_allclose(velocity[1:3], 0, atol=0.001)

    def test_focus_eases_in_holds_and_releases_in_optical_power(self):
        weights = [focus_pull(f, 10, 20, 4, 6) for f in range(6, 27)]
        self.assertEqual((weights[0], weights[-1]), (0, 0))
        self.assertEqual(weights[4:15], [1] * 11)
        self.assertAlmostEqual(rack_focus(0.5, 5, weights[2]), 1 / 1.1)
        for near, far, weight in [(0, 1, 0), (1, np.inf, 0), (1, 2, 1.1)]:
            with self.assertRaises(ValueError):
                rack_focus(near, far, weight)
        with self.assertRaises(ValueError):
            focus_pull(5, 10, 9, 1, 1)
        with self.assertRaises(ValueError):
            camera_path((*self.marks, self.marks[-1]), [0])


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = gait.build_performance_plan()

    def test_expressions_ease_across_contact_boundaries(self):
        for index in (119, 165):
            a, b = self.plan[index - 1 : index + 1]
            self.assertNotEqual(a.brim_contact_weight, b.brim_contact_weight)
            for name in ("browOuterUpLeft", "browOuterUpRight", "jawOpen"):
                self.assertLess(abs(a.facs[name] - b.facs[name]), 0.01)
        peaks = [pose.frame for pose in self.plan if pose.facs["eyeBlinkLeft"] > 0.99]
        self.assertEqual(tuple(peaks), gait.BLINK_CENTERS)

    def test_stop_and_restart_stay_supported(self):
        self.assertEqual(len(self.plan), 288)
        for pose in self.plan:
            self.assertTrue(pose.l_stance or pose.r_stance, pose.frame)
            if not pose.l_stance:
                self.assertEqual(pose.grf_l_bw, 0)
            if not pose.r_stance:
                self.assertEqual(pose.grf_r_bw, 0)
        for side in ("l", "r"):
            knee = [getattr(st, side + "_knee_target_deg") for st in self.plan]
            self.assertLess(np.max(np.abs(np.diff(knee))), 12)
        metrics = gait.compute_clinical_gait_metrics(self.plan)
        self.assertGreater(metrics["knee_double_peak_rebound_deg"], 8)
        self.assertTrue(55 < metrics["swing_knee_flex_peak_deg"] < 70)
        self.assertEqual(metrics["max_stance_foot_skate_mm_per_frame"], 0)
        events = gait.extract_footstep_events(self.plan)
        self.assertGreater(len(events), 6)
        for event in events:
            idx = event["frame"] - 1
            stance = event["foot"].lower() + "_stance"
            self.assertFalse(getattr(self.plan[idx - 1], stance))
            self.assertTrue(getattr(self.plan[idx], stance))
            self.assertAlmostEqual(event["time_s"], idx / 24, places=4)

    def test_rocker_handoff_does_not_mask_large_slips(self):
        plan = self.plan.copy()
        for i, (a, b) in enumerate(pairwise(plan), 1):
            if a.l_stance and b.l_stance and not np.allclose(a.l_pivot_offset_xy, b.l_pivot_offset_xy):
                plan[i] = replace(b, l_contact_world=b.l_contact_world + np.array([0.08, 0, 0]))
                break
        metrics = gait.compute_clinical_gait_metrics(plan)
        self.assertAlmostEqual(metrics["max_stance_foot_skate_mm_per_frame"], 80, places=3)

    def test_force_trough_uses_each_support_clock(self):
        for foot in ("l", "r"):
            changed = [
                replace(p, **{"grf_" + foot + "_bw": 0.625})
                if getattr(p, foot + "_stance") and 0.25 <= getattr(p, foot + "_cycle_phase") <= 0.35
                else p
                for p in self.plan[:60]
            ]
            self.assertEqual(gait.compute_clinical_gait_metrics(changed)["grf_m_curve_trough_bw"], 0.625)

    def test_loaded_sole_support_reaches_the_planner_before_ik(self):
        def support(side, pitch, toe):
            return (0.070 if side == "L" else 0.073) + 0.001 * abs(pitch)

        for pose in gait.build_performance_plan(sole_height=support):
            for side in ("l", "r"):
                if getattr(pose, side + "_stance"):
                    expected = support(side.upper(), getattr(pose, side + "_foot_pitch_deg"), 0)
                    self.assertAlmostEqual(getattr(pose, side + "_foot_world")[2], expected)
        with self.assertRaises(ValueError):
            gait.build_performance_plan(sole_height=lambda *_: np.nan)

    def test_partial_knee_traces_and_discontinuities_are_invalid(self):
        for plan, left, right in [
            (self.plan, [1], None),
            (self.plan, [1], [1]),
            (self.plan, [0] * 288, [np.nan] * 288),
            (self.plan[::2], None, None),
        ]:
            with self.assertRaises(ValueError):
                gait.compute_clinical_gait_metrics(plan, left, right)


def audit_pose(frame):
    return {
        "frame": frame,
        "brim_contact_active": 120 <= frame <= 165,
        "brim_gap_mm": 0.7,
        "brim_index_gap_mm": 0.7,
        "brim_thumb_gap_mm": 0.6,
        "brim_index_side": 0.96,
        "brim_thumb_side": -0.96,
        "brim_overlaps": 0,
        "walk_weight": 1.0,
        "knee_flex_l_deg": 35,
        "knee_flex_r_deg": 35,
        "exact_bvh_overlaps": 0,
        "elbow_hip_torso_overlaps": 0,
        "waistcoat_shirt_overlaps": 0,
        "trousers_oxfords_overlaps": 0,
        "ccd_tunnels": 0,
        "eye_world_yaw_deg": 0,
        "head_yaw_deg": 0,
        "zmp_outside_mm": 0,
        "sole_min_z_mm": 0,
        "gaze_error_deg": 0.00004,
        "globe_drift_mm": 0.00042,
        "blink_views": [
            {
                "side": side,
                "yaw_deg": yaw,
                "tilt_deg": tilt,
                "rays": 83,
                "uncovered": 0,
                "min_depth_mm": 1.28,
            }
            for side in ("L", "R")
            for yaw, tilt in gait.BLINK_VIEWS
        ]
        if frame in gait.BLINK_CENTERS
        else [],
        "tie_body_overlaps": 0,
        "tie_shirt_overlaps": 0,
        "tie_waistcoat_overlaps": 0,
        "dental_body_overlaps": 0,
        "dental_arch_overlaps": 0,
        "dental_cavity_overlaps": 0,
        "l_stance": True,
        "r_stance": True,
        "sole_l_z_mm": 0,
        "sole_r_z_mm": 0,
    }


class PoseAuditTests(unittest.TestCase):
    def test_blink_counts_require_both_eyes_and_all_angles(self):
        rows = [audit_pose(i) for i in range(1, 289)]
        valid = gait.summarize_pose_audit(rows)
        self.assertEqual(valid["blink_coverage"]["eye_views"], 36)
        self.assertEqual(valid["blink_coverage"]["rays"], 36 * 83)
        gait.require_pose_audit(valid)
        for key, value in (("uncovered", 1), ("rays", 0), ("min_depth_mm", float("nan")), ("yaw_deg", 50)):
            with self.subTest(key=key):
                rows[143] = audit_pose(144)
                rows[143]["blink_views"][5][key] = value
                with self.assertRaises(ValueError):
                    gait.require_pose_audit(gait.summarize_pose_audit(rows))
        rows[143] = audit_pose(144)
        rows[143]["blink_views"][0] = rows[143]["blink_views"][1]
        with self.assertRaises(ValueError):
            gait.require_pose_audit(gait.summarize_pose_audit(rows))
        rows[143] = audit_pose(144)
        del rows[210]["globe_drift_mm"]
        with self.assertRaises(ValueError):
            gait.require_pose_audit(gait.summarize_pose_audit(rows))

    def test_hold_requires_two_opposed_pads_throughout(self):
        # Keep the old nearest-point gap small in every case. In the original
        # pose this was enough to pass even with the thumb 44 mm away.
        for changes in (
            {"brim_thumb_gap_mm": 44.26},
            {"brim_index_gap_mm": -0.1},
            {"brim_thumb_side": 0.96},
            {"brim_index_side": 0.1},
            {"brim_contact_active": False},
            {"brim_index_gap_mm": float("nan")},
            {"brim_overlaps": 1},
        ):
            with self.subTest(**changes):
                rows = [audit_pose(i) for i in range(1, 289)]
                rows[119].update(changes)
                gates = gait.summarize_pose_audit(rows)
                self.assertEqual(gates["sustained_brim_contact_frames"], 45)
                with self.assertRaises(ValueError):
                    gait.require_pose_audit(gates)
        rows = [audit_pose(i) for i in range(1, 289)]
        for row in rows:
            del row["brim_thumb_gap_mm"]
        gates = gait.summarize_pose_audit(rows)
        self.assertIsNone(gates["brim_max_gap_mm"])
        self.assertEqual(gates["sustained_brim_contact_frames"], 0)

    def test_each_arch_cloth_pair_and_optical_axis_requires_evidence(self):
        rows = [audit_pose(f) for f in range(1, 289)]
        for key in (*gait.COSTUME_CONTACTS, *gait.ORAL_CONTACTS, "gaze_error_deg"):
            for value in (None, -1, float("nan"), 1):
                with self.subTest(key=key, value=value):
                    changed = rows[203].copy()
                    if value is None:
                        del changed[key]
                    else:
                        changed[key] = value
                    sample = [*rows[:203], changed, *rows[204:]]
                    with self.assertRaises(ValueError):
                        gait.require_pose_audit(gait.summarize_pose_audit(sample))

    def test_complete_and_sparse_coverage(self):
        rows = [audit_pose(i) for i in range(1, 289)]
        gates = gait.summarize_pose_audit(rows)
        self.assertEqual(gates["sustained_brim_contact_frames"], 46)
        self.assertEqual(gates["brim_index_max_gap_mm"], 0.7)
        self.assertEqual(gates["brim_thumb_max_gap_mm"], 0.6)
        self.assertEqual(gates["brim_max_gap_mm"], 0.7)
        self.assertEqual(gates["eye_lead_ms"], 416.67)
        self.assertEqual(gates["eye_lead_saccade_ms"], 125)
        self.assertEqual(gates["max_gaze_error_deg"], 0.00004)
        self.assertEqual(gates["gaze_samples"], 288)
        self.assertEqual(list(gates["tie_and_dental_contacts_all_288"].values()), [0] * 6)
        gait.require_pose_audit(gates)
        with self.assertRaises(ValueError):
            gait.require_pose_audit({**gates, "max_stance_sole_error_mm": 2})
        rows[141].update(exact_bvh_overlaps=2, brim_overlaps=2, sole_l_z_mm=4)
        gates = gait.summarize_pose_audit(rows)
        self.assertEqual(gates["exact_bvh_overlaps_all_288"], 2)
        self.assertEqual(gates["sole_min_z_mm"], 0)
        self.assertEqual(gates["max_stance_sole_error_mm"], 4)
        self.assertEqual(gates["sustained_brim_contact_frames"], 23)
        rows.pop(141)
        sparse = gait.summarize_pose_audit(rows)
        self.assertEqual(sparse["sustained_brim_contact_frames"], 23)
        for key in ("exact_bvh_overlaps_all_288", "ccd_4x_tunnels_all_288", "bilateral_walk_si_pct"):
            self.assertIsNone(sparse[key])
        with self.assertRaises(ValueError):
            gait.summarize_pose_audit([rows[0], rows[0]])
