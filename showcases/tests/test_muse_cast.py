# SPDX-License-Identifier: MIT
"""Exercise the casting measurements without a Houdini cook or a stored model."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import showcases.tests  # noqa: F401

# isort: split
import render_atelier
from atelier import (
    muse_gltf,
    muse_hairline,
    role_book,
    role_colour,
    role_crop,
    role_form,
    role_sheet,
    role_skin,
    role_spectacles,
)


class HeadStructure(unittest.TestCase):
    def test_long_locks_slide_over_each_ear_without_exchanging_layers(self):
        from atelier.role_fibres import Mantle

        pivot = np.array([0.08, 1.56, -0.03])
        mm = 0.00108
        ears = []
        for side, crest in ((-1, 80), (1, 83)):
            pinna = np.array([[58, -51, -89], [61, 7, -55], [crest, -18, -76]])
            ears.append(pivot + pinna * [side, 1, 1] * mm)
        field = Mantle(ears, pivot, mm)
        for side, ear in zip((-1, 1), ears, strict=True):
            lock = np.array([[x, -18, -76] for x in range(42, 126)])
            p = pivot + lock * [side, 1, 1] * mm
            q = field.apply(p)[0]
            self.assertGreater(np.min(side * q[:, 0]), np.max(side * ear[:, 0]))
            self.assertTrue((side * np.diff(q[:, 0]) > 0).all())
            np.testing.assert_array_equal(q[:, 1:], p[:, 1:])
            np.testing.assert_array_equal(q[-1], p[-1])

        # Check the normal through the roll, crown taper and deep roots.
        p = pivot + mm * np.array([[-62, -10, -63], [36, 24, -75], [-23, -11, -97], [50, 95, -63]])
        normal = np.tile(np.array([2, -1, 2]) / 3, (len(p), 1))
        q, n = field.apply(p, normal)
        np.testing.assert_array_equal(q[-1], p[-1])
        np.testing.assert_array_equal(n[-1], normal[-1])
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1)
        for tangent in ([1, 2, 0], [0, 2, 1]):
            delta = np.array(tangent) * mm * 1e-4
            chord = field.apply(p + delta)[0] - field.apply(p - delta)[0]
            dot = np.sum(n * chord, axis=1) / np.linalg.norm(chord, axis=1)
            np.testing.assert_allclose(dot, 0, atol=1e-7)

    def test_neck_light_rolls_over_the_join_and_leaves_distant_normals_alone(self):
        from atelier.role_structure import SkinContact

        x, y = np.meshgrid(np.linspace(-16.0, 16.0, 33), np.linspace(-16.0, 16.0, 33))
        skin = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
        probes = np.array([[0, 0, 0], [0, 0, 4], [0, 0, 32]], float)
        normal = np.tile([1.0, 0.0, 0.0], (len(probes), 1))
        patch = SkinContact(skin, muse_gltf.quad_grid(x.shape, False), 3.5, probes)
        turned, shadow = patch.turn(probes, normal)
        np.testing.assert_allclose(np.linalg.norm(turned, axis=1), 1.0)
        self.assertGreater(turned[0, 2], turned[1, 2])
        self.assertGreater(turned[1, 2], 0.1)
        self.assertTrue(np.all(np.diff(shadow) < 0))
        np.testing.assert_array_equal(turned[2], normal[2])
        self.assertEqual(shadow[2], 0)
        np.testing.assert_array_equal(probes[:, 2], [0.0, 4.0, 32.0])

    def test_ear_cut_allows_for_width_wind_and_reduced_strand_sampling(self):
        # A tiny ear inside the outline. Only the last two hairs may pass.
        ear = np.array([[x, y, z] for x in (62, 72) for y in (-1, 1) for z in (-1, 1)], float)
        q = np.zeros((5, 22, 3))
        q[..., 0] = 68
        q[..., 1] = np.array([1.25, 2.5, 2.5, 2.5, 3.5])[:, None]
        q[2, :3, 1:] = [[2, -2], [6, 6], [-2, 2]]
        q[2, 3:] = q[2, 2]
        widths = np.full(q.shape[:2], 0.30)
        breeze = np.zeros_like(q)
        breeze[1, :, 1] = 1.7
        pigment = np.arange(len(q))[:, None, None]
        curves = q, widths, pigment, breeze
        static = role_crop.part_at_ears([ear], curves[:3])
        np.testing.assert_array_equal(static[2].ravel(), [1, 3, 4])
        for got, expected in zip(role_crop.part_at_ears([ear], curves), curves, strict=True):
            np.testing.assert_array_equal(got, expected[3:])

    def test_helix_keeps_its_relief_and_winding_in_both_exchange_charts(self):
        from atelier import role_structure

        rows, cols = 101, 165
        grid = np.arange(rows * cols).reshape(rows, cols)
        # The GLB keeps every third column and row, plus the lower pole.
        sparse = grid[np.r_[0:rows:3, rows - 1], ::3]
        for sign in (-1, 1):
            p, n, colour = role_structure.auricle(rows, cols, sign)
            np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-7)
            self.assertTrue(np.all((colour > 0) & (colour < 1)))
            self.assertGreater(p[:, 1].max(), 6)
            self.assertLess(p[:, 1].min(), -47)
            for indices in (grid, sparse):
                faces = muse_gltf.quad_grid(indices.shape, True)
                if sign > 0:
                    faces = faces[:, ::-1]
                tri = indices.ravel()[muse_gltf.triangles(faces)]
                a, b, c = p[tri.T]
                front = np.cross(b - a, c - a)
                self.assertTrue(np.all(np.sum(front[:, None] * n[tri], axis=2) > 0))
            # At the opening, the front ridge, canal and rear fold must
            # stay distinct even after removing the colour information.
            front = grid[55]
            x = sign * p[front, 0]
            self.assertGreater(x[68:73].max() - x[76:81].min(), 1.0)
            self.assertGreater(x[89:98].max() - x[76:81].min(), 6.0)

    def test_angled_smile_retains_the_centre_and_wraps_the_corners_without_folding(self):
        from atelier.role_expression import SmileArc

        u = np.linspace(-1, 1, 65)
        centre = np.column_stack([1.6 + 28 * u, -63 + 7 * u**2 + 0.72 * u, 15 - 12 * u**2])
        opening = np.outer(1 - u**4, [0, 5.5, 0.75])
        lips = np.array([centre - opening, centre + opening])
        arc = SmileArc(lips, 1.0)
        lower, upper = (arc(points) for points in lips)
        gap = upper[:, 1] - lower[:, 1]
        self.assertTrue(np.all(gap[1:-1] > 0))
        np.testing.assert_array_equal(gap[[0, -1]], 0)
        reduced = gap[1:-1] / (2 * opening[1:-1, 1])
        self.assertGreater(reduced[len(reduced) // 2], 0.82)
        self.assertLess(max(reduced[3], reduced[-4]), 0.8)
        # A thin lip can pass a triangle contact test while the tissue
        # under the surface pinches. Sample the local volume on both walls.
        points = np.vstack([*lips, centre, centre - [0, 1, 3]])
        axes = [arc(points + d) - arc(points - d) for d in 0.01 * np.eye(3)]
        jacobian = np.stack(axes, axis=2) / 0.02
        self.assertGreater(np.min(np.linalg.det(jacobian)), 0.4)
        # A shallow cheek under a raking key should still see the lamp
        # on the nasal side of the smile. A trough that narrows at the
        # wing leaves a dark island even if every triangle is valid.
        x, y = np.meshgrid(np.arange(-36.0, -12.0, 0.25), np.arange(-48.0, -32.0, 0.25))
        skin = np.stack((x, y, 12.0 + 0.24 * (x + 21.0)), axis=-1)
        lifted = arc(skin.reshape(-1, 3)).reshape(skin.shape)
        dy, dx = np.gradient(lifted, axis=(0, 1))
        n = np.cross(dx, dy)
        light = n @ [-0.763, 0.351, 0.542] / np.linalg.norm(n, axis=-1)
        self.assertGreater(light.min(), 0.25)
        with self.assertRaisesRegex(ValueError, "open lip arc"):
            SmileArc([centre, centre], 0.5)

    def test_seating_moves_the_incisor_contact_without_shearing_the_cast(self):
        from atelier import role_dental

        for lower, mid, depth in ((False, 5.1, 12.0), (True, 2.35, 7.4)):
            # Central contact and two opposing molars in the same arch.
            incisor = np.array([mid, -65, depth])
            left = np.array([incisor, incisor - [7, 0, 2]])
            right = np.array([incisor, incisor + [7, 0, -2]])
            r, shift = role_dental.axis(left, right, lower)
            self.assertAlmostEqual(np.linalg.det(r), 1)
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
            centre = incisor @ r + shift
            self.assertTrue(0.0 < centre[0] < 1.0)
            self.assertLess(centre[2], incisor[2])
            molars = np.array([[-22, -66, -23], [22, -66, -23]])
            travel = molars @ r + shift - molars
            self.assertLess(abs(travel[:, 0]).max(), mid / 2)

    def test_mouth_colour_reaches_both_open_corners_and_stays_at_the_surface(self):
        from atelier.role_expression import corner_pigment

        x, y = np.meshgrid(np.arange(-40, 41), np.arange(-14, 14))
        face = np.stack([x, np.where(y < 0, y + 1, y), x * 0], axis=-1).astype(float)
        raw = np.full_like(face, [0.48, 0.24, 0.12])
        closed = raw.copy()
        corner_pigment(face, 14, closed)
        np.testing.assert_array_equal(raw, closed)
        # Two different opening widths. Every upper row rides with the lip.
        face[14:, 16:70, 1] += 7
        open_ = raw.copy()
        corner_pigment(face, 14, open_)
        for i in (18, 67):
            self.assertTrue((open_[13:15, i, 1] < 0.16).all())
        np.testing.assert_array_equal(open_[[0, -1]], raw[[0, -1]])
        np.testing.assert_array_equal(open_[:, [11, 40, 73]], raw[:, [11, 40, 73]])

    def test_face_pigment_retains_the_lip_and_unrelated_skin(self):
        from atelier.role_expression import perioral_tone

        p = np.array(
            [[22, -54, 11], [-22, -54, 11], [11, -59, 19], [20, -54, -96], [11, 6, 0]], dtype=float
        )
        pigment = np.tile([0.678, 0.37, 0.246], (5, 1))
        pigment[2] = [0.35, 0.068, 0.082]
        before = pigment.copy()
        perioral_tone(p, pigment)
        np.testing.assert_array_equal(pigment[2:], before[2:])
        np.testing.assert_allclose(pigment[0], pigment[1])
        self.assertTrue(0.19 < pigment[0, 1] < 0.24)
        self.assertTrue(0.43 < pigment[0, 0] < 0.52)

    def test_film_fill_follows_the_raised_cheek_and_preserves_detail(self):
        from atelier.role_expression import fold_light

        # A mark on the photographed cheek moved from 0.28 to 0.054
        # before the light was applied. A neighbouring row and the mouth
        # corner should retain their original pigments.
        positions = np.array(
            [
                [38.0, -48.0, 1.5],
                [-38.0, -48.0, 1.5],
                [38.0, -48.0, 1.5],
                [30.0, -56.0, 1.5],
                [38.0, -48.0, -46.0],
                [38.0, -15.0, 2.0],
            ]
        )
        tone = np.array([1.53, 0.87, 0.61])
        base = np.array([0.28, 0.24, 0.28, 0.29, 0.27, 0.31])[:, None] * tone
        smile = np.array([0.054, 0.035, 0.232, 0.035, 0.053, 0.056])[:, None] * tone
        ink = fold_light(positions, base, smile, 1.0)
        ratio = ink[:2] / base[:2]
        self.assertTrue(np.all((ratio > 0.54) & (ratio < 0.59)))
        np.testing.assert_allclose(ink[:2, 0] / ink[:2, 2], tone[0] / tone[2])
        np.testing.assert_array_equal(ink[2:], smile[2:])

    def test_lid_opening_retains_the_glabella_and_outer_corner(self):
        q = np.array(
            [[30.5, 5, 2.63], [30.5, -4.1, 2.61], [12.6, -2.8, -1.2], [49.2, -0.8, -11.5], [0, 14, 15]]
        )
        field = role_form.Field(np.zeros(3), 1, role_form.orbital_frame())
        posed, _ = field.apply(q)
        self.assertTrue(9.8 < posed[0, 1] - posed[1, 1] < 10.4)
        self.assertTrue(1.1 < posed[2, 0] - q[2, 0] < 1.5)
        self.assertLess(np.linalg.norm(posed[3:] - q[3:], axis=1).max(), 0.12)
        mirror = np.array([-1, 1, 1])
        np.testing.assert_allclose(field.apply(q * mirror)[0], posed * mirror, atol=1e-9)

    def test_dental_light_depends_on_the_opening_and_orientation_of_the_crown(self):
        from atelier.role_mouth import projected, reflected

        # A circular aperture of radius 1 at a distance of 1 subtends a
        # 45-degree cone. Its cosine projection is half the hemisphere.
        a = np.linspace(0.0, -np.pi * 2.0, 192, endpoint=False)
        ring = np.column_stack([np.cos(a), np.sin(a), np.ones_like(a)])
        points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]])
        normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
        direct, scatter = projected(ring, points, normals)
        np.testing.assert_allclose(direct, [0.5, 0.2, 0.0], atol=0.00007)
        np.testing.assert_allclose(scatter, [0.5, 0.2, 0.5], atol=0.00007)
        for cheek in (False, True):
            light = reflected(direct, scatter, cheek)
            self.assertTrue((light[0] > light[2]).all())
            self.assertTrue((light[2] > light[1]).all())
        ring[:, 1] = 0
        closed = projected(ring, points, normals)
        np.testing.assert_allclose(closed, 0, atol=1.0e-12)
        np.testing.assert_allclose(reflected(*closed, True), 0, atol=1e-10)

    def test_nose_follows_the_cheek_at_the_wing_and_stays_attached_at_the_bridge(self):
        from atelier.role_expression import nasal_support

        q = np.array([[0.0, -32.0, 22.0], [10.0, -38.0, 19.0], [49.0, -38.0, 0.0], [-10.0, -38.0, 19.0]])
        motion = q + [0.0, 3.0, 4.0]
        delta = nasal_support(q, motion, 1) - q
        self.assertLess(delta[0, 1], delta[1, 1])
        np.testing.assert_allclose(delta[1] * [-1, 1, 1], delta[3])
        np.testing.assert_allclose(delta[2], [0.0, 3.0, 4.0])

    def test_rigid_lower_cast_carries_the_chin_but_leaves_the_temple_in_place(self):
        from atelier import role_structure as head
        from atelier.muse_motion import axis_angle

        # The smile must also reject stray motion from the expression
        # sculpt. Its cheek and moving chin remain free.
        skull = np.array([[65, 1, -42], [35, -17, -141], [40, -34, -9], [19, -86, -43]], float)
        posed = skull + [2.53, 0, 0]
        anchored = head.cranial_anchor(skull, posed)
        np.testing.assert_array_equal(anchored[:2], skull[:2])
        np.testing.assert_array_equal(anchored[2:], posed[2:])
        # Six seats, unequal heights. Fit without relying on a centre tooth.
        cast = np.array(
            [(-17, -61, -22), (-13, -64, -8), (-3, -67, 6), (3, -67, 7), (13, -63, -9), (17, -61, -19)],
            float,
        )
        rotation = axis_angle([1, 0, 0], 4.2).T
        motion = np.array([-0.39, -4.51, 2.51])
        lowered = cast @ rotation + motion
        arc = head.fit_arc(cast, lowered)
        np.testing.assert_allclose(arc[0], rotation, atol=1.0e-12)
        np.testing.assert_allclose(arc[1], motion, atol=1.0e-12)
        bad = lowered.copy()
        bad[0, 2] += 0.1
        with self.assertRaises(ValueError):
            head.fit_arc(cast, bad)
        # A common fault in the photographic fit was a wide chin translating
        # sideways when one lip corner was raised. Check in skull space.
        grid = np.array(
            [
                [0, -101, -22],
                [-23, -101, -9],
                [0, -98, 6],
                [23, -101, -9],
                [0, 9, -90],
                [-64, 9, -44],
                [0, 9, 9],
                [64, 9, -44],
            ],
            float,
        )
        rest = head.bone(grid, grid, 0, 4, (np.eye(3), np.zeros(3)))
        smile = grid.copy()
        smile[:4, 0] += 10
        out = head.bone(grid, smile, 1, 4, arc)
        np.testing.assert_allclose(out[:4], rest[:4] @ rotation + motion, atol=0.2)
        np.testing.assert_allclose(out[4:], rest[4:], atol=1.0e-9)

    def test_voxel_transfer_preserves_area_and_fractional_coordinates(self):
        from atelier import muse_relief, role_structure

        p = np.array([[0.0, 0, 1], [1.0, 0, 1], [1.0, 2.0, 1], [0.0, 2.0, 1]])
        # The second quad lies outside the volume. Its moment cannot leak in.
        sample = muse_relief.cloud(
            np.vstack([p, p + 8]),
            np.arange(8).reshape(2, 4),
            np.zeros(3),
            1.0,
            np.array([3, 4, 3]),
            np.array([[0.5, 1.0, 1.0], [22.0, 0.0, 9.0]]),
        )
        np.testing.assert_allclose(sample.sum(axis=(0, 1, 2)), [2.0, 1.0, 2.0, 2.0, 0.0, 0.0, 2.0])
        coords = np.moveaxis(np.indices((3, 4, 3)), 0, -1)
        u = np.array([[0.2, 1.23, 1.67], [2, 3, 0], [0, 0, 0]])
        np.testing.assert_allclose(role_structure.sample(coords, u), u)


class WalkingTake(unittest.TestCase):
    def test_a_sleeve_fold_at_the_elbow_lifts_only_the_passing_arm(self):
        from types import SimpleNamespace

        from atelier import muse_fit

        names = ["spine02", "upperarm01.L", "lowerarm01.L", "upperarm01.R", "lowerarm01.R"]
        rest = np.array(
            [[0, 1, 0], [0.151, 1.408, 0], [0.33, 1.198, 0], [-0.151, 1.408, 0], [-0.33, 1.198, 0]]
        )
        axes = np.tile(np.eye(3), (len(rest), 1, 1))
        bind = {"names": names, "bind_P": rest, "bind_R": axes}
        poses = np.tile(rest, (31, 1, 1))
        poses[15, 4, 0] += 0.166
        rotations = np.tile(axes, (31, 1, 1, 1))

        def panel(points, joint=0):
            return SimpleNamespace(
                points=np.array(points),
                joints=np.full((len(points), 1), joint),
                weights=np.ones((len(points), 1)),
            )

        cloth = {"TailoredSerge": panel([[0.13, 0.86, 0], [-0.13, 0.86, 0]])}
        for side, hand, sign, joint in [("R", "Right", -1, 4), ("L", "Left", 1, 2)]:
            cloth["Waistcoat" + side] = panel([[sign * 0.147, 1.148, 0.031]])
            cloth["PocketMouth" + side] = panel([[sign * 0.142, 1.105, 0.08]])
            cloth["LawnSleeve" + side] = panel([[sign * 0.310, 1.147, 0.030]], joint)
            cloth["Cuff" + side] = cloth[hand + "Hand"] = panel([[sign * 0.45, 1.06, 0.17]], joint)
        needed = muse_fit.ease(bind, SimpleNamespace(panels=cloth), poses, rotations, elbows=True)
        self.assertEqual(np.argwhere(needed).tolist(), [[15, 1]])
        self.assertTrue(1 < needed[15, 1] < 1.2)
        frames = muse_fit.smooth_ease(needed, 0)
        shutter = muse_fit.smooth_ease(needed, 0, substeps=4)
        np.testing.assert_allclose(shutter[::4], frames, atol=1e-9)
        self.assertTrue(np.all(shutter[::4] >= needed))
        linear = np.interp(np.arange(121) / 4, np.arange(31), frames[:, 1])
        self.assertLess(np.abs(np.diff(shutter[:, 1], n=3)).max(), np.abs(np.diff(linear, n=3)).max() / 4)

    def test_the_hands_release_in_opposition_and_distal_joints_follow_the_knuckle(self):
        from atelier import muse_motion, role_stride

        t = 1 + np.arange(573) * 0.25
        # An isolated swing, clear of the glance and the brakes.
        lead = np.exp(-(((t - 27) / 4) ** 2))
        f = role_stride.finger_curl(lead, np.ones_like(t), t, 23)
        self.assertEqual(f.shape, (len(t), 2, 5, 3))
        self.assertTrue(f[116, 0, 2, 0] > f[0, 0, 2, 0])
        self.assertTrue(f[116, 1, 2, 0] < f[0, 1, 2, 0])
        self.assertGreater(f[:, 0, 2, 2].argmax(), f[:, 0, 2, 0].argmax())
        self.assertGreater(f[0, 0, 4, 0], f[0, 0, 1, 0])

        # Exercise the actual local transforms on both sides. Retain the
        # scalar and shared curve interfaces used by the older films.
        names = ["root", "finger3-1.L", "finger3-1.R"]
        bind = {
            "names": names,
            "parents": [-1, 0, 0],
            "bind_R": np.tile(np.eye(3), (3, 1, 1)),
            "bind_P": np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]]),
        }

        def rotate(grip):
            p = np.zeros((len(t), 3, 3))
            r = np.tile(np.eye(3), (len(t), 3, 1, 1))
            muse_motion.hands(bind, p, r, grip)
            return r

        np.testing.assert_allclose(rotate(0.64), rotate(np.full(len(t), 0.64)), atol=1e-10)
        turn = rotate(f)
        for i in (0, 1):
            np.testing.assert_allclose(turn[:, 1 + i], rotate(f[:, i, 2, 0])[:, 1 + i])
        with self.assertRaisesRegex(ValueError, "sample"):
            rotate(f[:10])

    def test_vest_keeps_the_front_plane_over_the_broad_pattern_block(self):
        build = role_sheet.Build(frame=1, chest=0.61, shoulder=0.45, seat=0.29, waist=0.56)
        field = role_form.Field(np.zeros(3), 1, role_form.body(build))
        # Vest front from waist to upper chest, then a boot and the other cuff.
        sample = np.array(
            [
                [0.07, 1.15, 0.12],
                [0.07, 1.27, 0.157],
                [0.07, 1.33, 0.155],
                [0.09, 0.08, 0.1],
                [-0.59, 1.07, 0.09],
            ]
        )
        revised, _ = field.apply(sample, np.tile([0, 0, 1.0], (len(sample), 1)))
        self.assertLess(np.ptp(revised[:3, 2]), 0.014)
        self.assertGreater(revised[2, 0], sample[2, 0])
        np.testing.assert_allclose(sample[-2:], revised[-2:], atol=1e-5)
        base = role_form.Field(np.zeros(3), 1, role_form.body(role_sheet.Build()))
        np.testing.assert_array_equal(sample, base.apply(sample)[0])

    def test_profile_replays_after_export_and_distinguishes_a_refit(self):
        from atelier import role_reuse

        first = role_sheet.role({"role_id": "A"})
        actor = role_sheet.role(
            {"role_id": "A", "animation_profile": {"arm_swing_deg": 17.8, "head_pitch_deg": 2.7}}
        )
        self.assertEqual(actor.walk.arm_swing_deg, 17.8)
        self.assertEqual(actor, role_sheet.role(role_book.record(actor)))
        self.assertNotEqual(role_reuse.fitting(first), role_reuse.fitting(actor))
        with self.assertRaises(ValueError):
            role_sheet.role({"role_id": "A", "animation_profile": {"pelvis_bob_m": 0.38}})

    def test_delayed_smile_rolls_the_lip_at_the_current_blink(self):
        from atelier import muse_closeup, role_cast
        from atelier import muse_performance as film

        role = role_sheet.role(
            {"role_id": "M", "animation_profile": {"smile_peak": 0.75, "smile_delay_frames": 4}}
        )
        self.assertEqual(role_sheet.role(role_book.record(role)), role)
        channels = list(film.CONTROLS) + [muse_closeup.PRESS, "KneeL"]
        samples = [
            (t, np.r_[film.expression(max(0.0, 1.0 - abs(t - 30) / 10), t == 34, 2, -3), 0.0, t / 60])
            for t in range(1, 61)
        ]
        adjusted = dict(role_cast.performance(channels, samples, role, walking=True))
        opened = np.array([muse_closeup.smile_weight(channels, v) for v in adjusted.values()])
        self.assertEqual(opened.argmax() + 1, 34)
        self.assertAlmostEqual(opened.max(), 0.75)
        self.assertAlmostEqual(adjusted[34][channels.index("BlinkHalf")], 0.5)
        self.assertAlmostEqual(adjusted[34][channels.index("BlinkSmile")], 0.5)
        self.assertAlmostEqual(adjusted[28][-2], muse_closeup.pressure(opened[27]), places=5)
        for t, sample in samples:
            np.testing.assert_allclose(adjusted[t][5:-2], sample[5:-2])
            self.assertAlmostEqual(adjusted[t][-1], sample[-1])
        with self.assertRaises(ValueError):
            role_sheet.role({"role_id": "M", "animation_profile": {"smile_delay_frames": 8.5}})

    def test_pole_steering_cannot_change_leg_lengths_or_move_a_foot(self):
        from atelier import role_stride

        names = [
            n + "." + s
            for s in "LR"
            for n in ("upperleg01", "upperleg02", "lowerleg01", "lowerleg02", "foot")
        ]
        p = np.zeros((57, 10, 3))
        r = np.tile(np.eye(3), (57, 10, 1, 1))
        for i in [0, 5]:
            p[:, i : i + 5, 0] = 0.1 if i == 0 else -0.1
            p[:, i : i + 5, 1] = [0.9, 0.7, 0.45, 0.2, 0]
            p[:, i + 2, 2] = 0.16
            p[28, i + 2, 0] += 0.03
        before = p.copy()
        role_stride.guide_knees({"names": names}, p, r)
        np.testing.assert_allclose(p[:, [0, 4, 5, 9]], before[:, [0, 4, 5, 9]])

        def lengths(q):
            return np.linalg.norm(np.diff(q[:, [0, 2, 4, 5, 7, 9]], axis=1), axis=2)

        np.testing.assert_allclose(lengths(p), lengths(before))
        self.assertLess(abs(p[28, 2, 0] - 0.1), 0.01)
        np.testing.assert_allclose(np.linalg.det(r), 1.0)

    def test_swing_joins_two_stances_without_moving_the_supports(self):
        from atelier import role_sole

        t = np.arange(41)
        fixed = (t <= 7) | (t >= 33)
        ankle = np.zeros((len(t), 3))
        ankle[:, 1] = 0.09
        ankle[:, 2] = np.clip((t - 7) / 26.0, 0.0, 1.0) * 0.44
        # Two contacts with a small sideways drift, a scuff and a
        # piecewise linear ankle trajectory.
        ankle[:, 0] = 0.001 * t
        floor = ankle[:, None] + [[0, -0.09, -0.035], [0, -0.09, 0.11]]
        path = role_sole.plant(floor, ankle, fixed)
        np.testing.assert_allclose(path[:8], np.broadcast_to(ankle[0], (8, 3)), atol=1e-10)
        np.testing.assert_allclose(path[-8:], np.broadcast_to(ankle[-1], (8, 3)))
        self.assertTrue((path[~fixed, 1] > 0.09).all())
        self.assertGreater(path[20, 1], 0.108)
        self.assertLess(np.abs(np.diff(path[:, 2], n=2)).max(), np.abs(np.diff(ankle[:, 2], n=2)).max())

    def test_leg_twist_keeps_the_knee_and_ankle_fixed(self):
        from atelier import muse_motion, role_sole, role_stride

        bones = ("upperleg01", "upperleg02", "lowerleg01", "lowerleg02", "foot")
        names = [k + "." + side for side in "LR" for k in bones]
        p = np.zeros((29, len(names), 3))
        p[:, :, 1] = [1, 0.78, 0.56, 0.33, 0.1] * 2
        p[:, [1, 3, 6, 8], 0] = 0.012
        angles = np.where(np.arange(len(p)) == 14, 9.0, 0.0)
        r = np.repeat(muse_motion.axis_angle([0, 1, 0], angles)[:, None], len(names), axis=1)
        old = p.copy()
        role_sole.settle({"names": names}, p, r, role_stride.follow)
        np.testing.assert_array_equal(p[:, ::5], old[:, ::5])
        np.testing.assert_array_equal(p[:, 2::5], old[:, 2::5])
        np.testing.assert_array_equal(p[:, 4::5], old[:, 4::5])
        np.testing.assert_allclose(np.linalg.norm(p, axis=2), np.linalg.norm(old, axis=2))
        np.testing.assert_allclose(np.linalg.det(r), 1)
        self.assertLess(abs(r[14, 0, 0, 2]), 0.07)

    def test_first_roll_keeps_the_toe_on_the_floor(self):
        from atelier import role_stride

        # A flat shoe with four ground points. Only the heel may lift.
        t = np.arange(1.0, 31.0, 0.25)
        p = np.zeros((len(t), 1, 3))
        p[..., 1] = 0.09
        r = np.tile(np.eye(3), (len(t), 1, 1, 1))
        points = np.array([[x, 0, z] for x in (-0.04, 0.04) for z in (-0.06, 0.18)])
        sole = points, np.zeros((4, 1), int), np.ones((4, 1))
        b = {"names": ["foot.R"], "bind_P": p[0], "bind_R": r[0], "parents": [-1]}
        q, a = role_stride.push_off(b, p, r, t, sole)
        toe = q[:, 0] + (a[:, 0] @ (points[1] - p[0, 0]))
        np.testing.assert_allclose(toe[t <= 18] - points[1], 0, atol=1.0e-12)
        h = q[:, 0] + (a[:, 0] @ (points[0] - p[0, 0]))
        self.assertGreater(h[t == 18, 1].item(), 0.008)
        np.testing.assert_allclose(q[t >= 23], p[t >= 23])
        np.testing.assert_allclose(a[t >= 23], r[t >= 23])


class CastSheet(unittest.TestCase):
    def test_paths_are_measurements_and_side_pairs_are_one_measure(self):
        row = {
            "role_id": "EX-031",
            "identity": {"full_name": "Éloïse", "age": 42, "dominant_ancestry": "unused"},
            "biometrics": {
                "height_cm": 168,
                "face_dna": {"lip_turn": 0.1},
                "hm08_targets": [
                    ["cheek/l-cheek-bones-incr.target", 0.3],
                    ["cheek/r-cheek-bones-incr.target", 0.3],
                    ["mouth/mouth-angles-down.target", 0.25],
                    ["macrodetails/unknown.target", 0.76],
                    ["chin/new-shape.target", 0.5],
                ],
            },
            "grooming": {"hair_style": "lost", "eye_color": "Hazel-Green"},
            "wardrobe": {
                "outer_rgb": [0.27, 0.1, 0.2],
                "accessories": {"glasses": "thin_metal_rect", "pendant": True},
            },
        }
        role = role_sheet.role(row)
        self.assertAlmostEqual(role.face.cheek_bone, 0.276)
        self.assertAlmostEqual(role.face.lip_turn, 0.1 - 0.25 * 0.91)
        self.assertEqual(role.vest, (0.27, 0.1, 0.2))
        self.assertEqual(role.unmade, ("lost", "new-shape", "pendant"))
        self.assertEqual(role.glasses, "thin_metal_rect")
        self.assertEqual(role.eyes, "Hazel-Green")
        del row["identity"]["dominant_ancestry"]
        self.assertEqual(role, role_sheet.role(row))

    def test_selection_preserves_order_but_never_aliases_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "cast.json"
            rows = [{"role_id": key} for key in ("One", "Two", "Three")]
            rows[0]["identity"] = {"age": False}
            source.write_text(json.dumps(rows), encoding="utf8")
            chosen = role_sheet.read(source, ["Three", "Two"])
            self.assertEqual([r.key for r in chosen], ["Three", "Two"])
            for invalid in (None, ["Two", "Two"], ["Four"]):
                with self.assertRaises(ValueError):
                    role_sheet.read(source, invalid)
            source.write_text(json.dumps(rows + [{"role_id": "two"}]), encoding="utf8")
            with self.assertRaises(ValueError):
                role_sheet.read(source, ["Two"])

    def test_bad_measurements_fail_before_predicting_a_mesh(self):
        for invalid in (
            {"role_id": "../Two"},
            {"biometrics": {"figure": {"jaw_square": -1}}},
            {"biometrics": {"hm08_targets": ["name"]}},
            {"grooming": {"gray_mix": float("inf")}},
            {"wardrobe": {"inner_rgb": [1, 2]}},
            {"biometrics": {"face_dna": {"cleft": True}}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                role_sheet.role({"role_id": "Two", **invalid})

    def test_local_normal_matches_the_tangents_of_a_posed_surface(self):
        face = role_sheet.Face(
            cheek_bone=-0.64, eye_size=0.36, lip_full=0.83, asymmetry=0.9, jaw_square=-0.65
        )
        base = np.array([0, 1.67, 0.097])
        f = role_form.Field(base, 0.001, role_form.portrait(face, 58))
        rng = np.random.default_rng(127)
        # Cross a control-field tile boundary and include a short final tile.
        p = base + rng.uniform([-0.053, -0.089, -0.02], [0.053, 0.022, 0.028], (2437, 3))
        u, v = rng.normal(size=(2, *p.shape))
        n = role_form.unit(np.cross(u, v))
        q, normal = f.apply(p, n)

        def tangent(d):
            return f.apply(p + 1.0e-7 * d)[0] - f.apply(p - 1.0e-7 * d)[0]

        a, b = tangent(u), tangent(v)
        expected = role_form.unit(np.cross(a * 1.0e6, b * 1.0e6))
        np.testing.assert_allclose(normal, expected, atol=3.0e-7)
        self.assertGreater(np.max(abs(q - p)), 0.001)
        np.testing.assert_allclose(role_form.Field(base, 0.001, []).apply(p)[0], p)
        fold = role_form.Field((0, 0, 0), 1, [((0, 0, 0), (1, 1, 1), (2.0, 0, 0))])
        with self.assertRaisesRegex(ValueError, "fold"):
            fold.apply(np.array([[0.5, 0, 0]]), np.array([[0, 0, 1.0]]))

    def test_lid_paint_stays_off_the_margin_and_the_back_of_the_head(self):
        from atelier.role_expression import orbital_tone

        for cols in (328, 800):
            grid = np.ones((92, cols, 3))
            grid[..., 0] = 31.0
            grid[:, 1, 2] = -84.0
            tone = np.full(grid.shape, 0.4)
            n = int(31 * cols / 800)
            tone[71 - n : 79 - n] = 0.06
            before = tone.copy()
            orbital_tone(grid, tone, 75)
            self.assertGreater(tone[75 - n, 5, 0], 0.2)
            np.testing.assert_array_equal(tone[:, 1], before[:, 1])
            np.testing.assert_array_equal(tone[74:], before[74:])
            np.testing.assert_array_equal(tone[:15], before[:15])

    def test_walking_fold_keys_retain_all_expression_samples(self):
        from types import SimpleNamespace

        from atelier import role_stride

        names = [f"{bone}.{side}" for side in "LR" for bone in ("upperleg01", "lowerleg01", "foot")]
        straight = np.array([[0.0, 1.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]] * 2)
        move = np.stack([straight.copy()] * 3)
        move[1, -1] = [0.0, 0.3, 0.4]
        original = np.array(
            [
                [0.0, 0.0, 0.0, 0.2, 0.0, 0.2],
                [1.0, 0.0, 0.0, 0.4, 0.75, 0.3],
                [0.37, 0.59, 0.0, 0.2, 0.94, 0.0],
            ],
            dtype=np.float32,
        )
        source = SimpleNamespace(Get=lambda t: original[int(t) - 1])
        rows = role_stride.walking_paint(
            source,
            ["Smile", "BlinkSmile", "KneeL", "Breeze", "LookLeft", "KneeR"],
            [1.0, 2.0, 3.0],
            names,
            move,
        )
        # A new opinion can hide the entire old attribute. Each read must
        # refer to the original take, not a held frame at the new strength.
        expected = original.copy()
        original[:] = original[0]
        np.testing.assert_array_equal(rows[:, [0, 1, 3, 4]], expected[:, [0, 1, 3, 4]])
        np.testing.assert_array_equal(rows[:, 2], 0.0)
        np.testing.assert_array_equal(rows[:, 5], [0.0, 1.0, 0.0])

    def test_lock_motion_and_pigment(self):
        from atelier import role_fibres

        # A translated guide must carry the exact loose fibres with it.
        # The last column wraps back to the first.
        h, a = np.meshgrid(np.linspace(0.0, 0.16, 23), np.arange(24) * np.pi / 12, indexing="ij")
        p = np.stack([0.011 * np.sin(a) + 0.09, h, 0.006 * np.cos(a)], axis=-1)
        wind = np.broadcast_to([0.003, 0.002, -0.005], p.shape)
        colour = np.broadcast_to([1.63, 0.67, 0.24], p.shape)
        dyed = role_fibres.chestnut(colour)
        np.testing.assert_allclose(dyed[..., 0] / dyed[..., 1], 1.63 / 0.67)
        self.assertLess(dyed.max(), 0.37)
        for hero in (False, True):

            def sample(lock, hero=hero):
                return role_fibres.dress(lock, wind, dyed, np.zeros(3), 8, np.random.default_rng(675), hero)

            rest, width, paint, offset = sample(p)
            np.testing.assert_allclose(offset, np.broadcast_to(wind[0, 0], rest.shape), atol=1e-9)
            self.assertTrue(np.all(width > 0))
            self.assertLess(width.max(), 0.00021)
            self.assertEqual(width.shape, rest.shape[:2])
            self.assertEqual(rest.shape, paint.shape)
            self.assertTrue(np.isfinite(rest).all())
            np.testing.assert_array_equal(rest, sample(p)[0])

    def test_irises_and_rims(self):
        pigment = np.array([[0.005, 0.005, 0.005], [0.105, 0.057, 0.017], [0.54, 0.45, 0.4]])
        result = role_colour.eyes(pigment, "Steel-Blue", np.array([3.4, 3.4, 3.4]))
        np.testing.assert_array_equal(result[[0, 2]], pigment[[0, 2]])
        self.assertGreater(result[1, 2], result[1, 0])
        # A shadowed white can have exactly the same initial colour as the iris.
        identical = np.tile(pigment[1], (5, 1))
        changed = role_colour.eyes(identical, "Steel-Blue", np.array([0.5, 1.97, 3.4, 5.39, 9.0]))
        np.testing.assert_array_equal(changed[[0, 1, 3, 4]], identical[[0, 1, 3, 4]])
        np.testing.assert_allclose(changed[2], result[1])
        lit = role_colour.cornea(changed, np.array([0.5, 1.97, 3.4, 5.39, 9.0]))
        np.testing.assert_allclose(lit[:4], changed[:4])
        self.assertGreater(lit[4, 2], changed[4, 2])
        for wire in (True, False):
            phase = np.arange(160) * np.pi / 80.0
            x, y = role_spectacles.bezel(phase, wire)
            rim = role_spectacles.frame(32.0 + x, -1.0 + y)
            q, n = role_spectacles.bead(rim, 0.94, 1.23, loop=True)
            self.assertTrue(np.isfinite(q).all())
            np.testing.assert_allclose(np.linalg.norm(n, axis=-1), 1.0)
            self.assertLess(np.linalg.norm(q[0] - q[-1], axis=1).max(), 1.3)

    def test_thread_colours_and_spectacle_arms_follow_their_supports(self):
        self.assertEqual(role_colour.fabric_thread("PointStitchR"), "Linen")
        self.assertEqual(role_colour.fabric_thread("ArmscyeL"), "Linen")
        self.assertEqual(role_colour.fabric_thread("PointL"), "Tweed")
        self.assertEqual(role_colour.fabric_thread("FlyTopStitch"), "Serge")
        self.assertIsNone(role_colour.fabric_thread("WingEdgeR"))
        tip = np.array([64.0, 5.0, 11.0])
        ear = np.array([[72.0, -3.0, -74.0], [76.0, -11.0, -70.0]])
        head = np.array([[63.0, -21.0, -95.0], [65.0, -23.0, -95.0]])
        t, q = role_spectacles.temple(tip, ear, head, 1, True)
        _, broad = role_spectacles.temple(tip, ear, head + [3.0, 0.0, 0.0], 1, True)
        np.testing.assert_allclose(q[0], tip)
        np.testing.assert_allclose(broad[t < 0.8], q[t < 0.8])
        self.assertGreater((broad[-1] - q[-1])[0], 2.5)
        self.assertLessEqual((broad[-1] - q[-1])[0], 3.0)
        self.assertLess(q[-1, 1], ear[0, 1] - 15.0)
        self.assertGreater(q[-1, 0], 65.0)

    def test_crown_guides_are_local_and_attached(self):
        # Ordered from the part toward the temples.
        locks = [
            np.column_stack(
                [np.linspace(0, 0.05 * s, 60), np.linspace(1.75, 1.68, 60), np.full(60, 0.096)]
            )[:, None, :]
            for s in (-1, 1)
        ]
        tips = np.array([locks[0][12, 0], locks[1][12, 0], [0.001, 1.45, 0.04]])
        fitted = muse_hairline.tuck(tips, locks)
        np.testing.assert_array_equal(tips[-1], fitted[-1])
        self.assertTrue(np.all(tips[:2, 2] - fitted[:2, 2] > 0.002))
        skin = np.vstack((tips, tips[0] * [1, 1, -1]))
        np.testing.assert_array_equal(muse_hairline.follicles(skin, tips[:2, :2]), [0, 1])

    def test_export_uses_the_sealed_native_performance_without_copying_a_rig(self):
        from atelier import role_cast, role_reuse, take

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            source, dest = folder / "company", folder / "export"
            source.mkdir()
            role = next(iter(role_book.players(1, 1974)))
            (source / "Measurements.json").write_text(json.dumps([role_book.record(role)]), encoding="utf8")
            (role,) = role_sheet.read(source / "Measurements.json")
            layer = f"Players/Actor-{role.key}.usdc"
            for name in (
                "Company/Anatomy.usdc",
                "Company/Rebel-Muse.usdz",
                "Company/manifest.json",
                "LICENSE",
                layer,
            ):
                path = source / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(name.encode())
            actor = {"layer": layer, "name": role.name, "fit_sha256": role_reuse.fitting(role)}
            receipt = source / "manifest.json"
            data = {
                "study": "cast",
                "structure": "Company/Anatomy.usdc",
                "players": {role.key: actor},
                "files": take.sealed(source),
            }
            take.write(receipt, data)
            native, roles, signed = role_cast.fitted(source, dest)
            self.assertEqual((native, list(roles), signed), (data, [role], take.digest(receipt)))
            self.assertFalse(dest.exists())
            (source / layer).write_bytes(b"different walk")
            with self.assertRaisesRegex(ValueError, "Changed native fitting"):
                role_cast.fitted(source, dest)
            (source / layer).write_bytes(layer.encode())
            actor["fit_sha256"] = "other"
            take.write(receipt, data)
            with self.assertRaisesRegex(ValueError, "Changed measurements"):
                role_cast.fitted(source, dest)

    def test_one_cast_sheet_can_be_fitted_twice(self):
        actors = list(role_book.players(7, 1974))
        self.assertEqual(actors[:3], list(role_book.players(3, 1974)))
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "source").mkdir()
            (base / "source" / "manifest.json").write_text("{}", encoding="utf8")
            source = base / "sheet.json"
            source.write_text(json.dumps([role_book.record(r) for r in actors]), encoding="utf8")
            args = ["--out-dir", str(base / "edit"), "cast", "--component", str(base / "source")]
            same = render_atelier.arguments(args + ["--roles", str(source)]).players
            self.assertEqual(same, actors)
            again = render_atelier.arguments(args + ["--generate", "7", "--seed", "1974"]).players
            self.assertEqual(again, same)
            self.assertEqual(role_sheet.read(source, [actors[5].key]), [actors[5]])
        self.assertNotEqual(actors[0].face, actors[1].face)

    def test_inverse_bind_is_exactly_affine_even_with_a_large_translation(self):
        rng = np.random.default_rng(9435)
        pose = np.broadcast_to(np.eye(4), (104, 4, 4)).copy()
        pose[:, :3, :3] = np.linalg.qr(rng.normal(size=(104, 3, 3)))[0]
        pose[:, 3, :3] = rng.normal(size=(104, 3)) * 2.47
        result = muse_gltf.inverse_bind(pose)
        np.testing.assert_array_equal(result[:, :, 3], pose[:, :, 3])
        np.testing.assert_allclose(pose @ result, np.broadcast_to(np.eye(4), pose.shape), atol=1.0e-12)
        pose[3, 1, 3] = 0.008
        with self.assertRaises(ValueError):
            muse_gltf.inverse_bind(pose)

    def test_shaving_shadow_stays_off_the_upper_lip(self):
        q = np.array([[0.0, -56.0, 17.0], [0.0, -61.0, 17.0], [9.0, -63.0, 17.0], [8.0, -52.0, 12.0]])
        role = role_sheet.role({"role_id": "One", "identity": {"sex": "male"}})
        dye = role_skin.character(q, role, np.array([0.008, 0.077, 0.08, 0.011]))
        dry = role_skin.character(q, role, np.zeros(len(q)))
        np.testing.assert_array_equal(dye[[0, 3]], dry[[0, 3]])
        self.assertGreater(dye[1, 1], 1.1)
        np.testing.assert_array_equal(role_skin.beard(q)[1:3], 0.0)

    def test_short_hair_tracks_the_actual_ring_positions(self):
        a, y = np.meshgrid(np.linspace(-np.pi, np.pi, 143, endpoint=False), np.linspace(-70.0, 110.0, 90))
        normals = role_form.unit(np.stack([np.sin(a), 0.005 * y, np.cos(a)], axis=-1))
        surface = np.stack([65 * np.sin(a), y, 83 * np.cos(a) - 77], axis=-1)
        skull = role_crop.Scalp(surface, normals)
        displacement = np.array([1.0, 0.0, -2.0])
        shifted = role_crop.Scalp(surface + displacement, normals)
        for style in role_crop.SHORT:
            q, w, c, d = role_crop.locks(skull, style, False, 34, 8, 12)
            self.assertTrue(np.isfinite(c).all() and np.isfinite(d).all() and np.min(w) > 0.0)
            np.testing.assert_allclose(
                role_crop.locks(shifted, style, False, 34, 8, 12)[0], q + displacement, atol=1.0e-9
            )

    def test_a_lock_can_start_below_the_ribbon_and_end_behind_the_crown(self):
        from atelier.muse_groom import BLOCK, RADII, SIZE, SKULL, TILT

        roots = np.array([[64.0, -19.0, -65.0], [-74.0, -47.0, -69.0]])
        tips = np.array([[47.5, 84.4, -29.0], [26.7, 90.2, -7.7]])
        t = np.linspace(0, 1, 51)[None, :, None]
        locks = roots[:, None] * (1.0 - t) + tips[:, None] * t
        from atelier.forms import quad_grid

        az, alt = np.meshgrid(
            np.linspace(-np.pi, np.pi, 168, endpoint=False), np.linspace(0, np.pi / 2, 45)
        )
        directions = np.stack([np.sin(az) * np.cos(alt), np.sin(alt), np.cos(az) * np.cos(alt)], axis=-1)
        faces = quad_grid(az.shape, True)
        shell = SKULL + RADII * directions.reshape(-1, 3)
        felt = role_crop.Felt([(shell, faces)])
        fitted = felt.tuck(locks)
        room = role_crop.Felt([(SKULL + 1.32 * (shell - SKULL), faces)])
        np.testing.assert_allclose(room.tuck(locks), locks, atol=1.0e-7)
        np.testing.assert_array_equal(fitted[:, 0], roots)
        above = (fitted - BLOCK) @ TILT[:, 1] / SIZE[1] > 0
        self.assertTrue(above[:, -1].all())
        self.assertLess(np.linalg.norm((fitted[above] - SKULL) / RADII, axis=-1).max(), 0.98)
        # The last two stations must not collapse onto a flat clipped tip.
        self.assertGreater(np.linalg.norm(fitted[:, -1] - fitted[:, -2], axis=1).min(), 0.1)

    def test_pageboy_has_a_fringe_and_turns_in_at_the_jaw(self):
        from atelier import role_pageboy as cut

        t = np.linspace(0, 1, 70)[None]
        fringe = cut.comb(np.zeros((1, 1)), t, True, False)
        side = cut.comb(np.array([[np.pi / 2], [-np.pi / 2]]), t, False, False)
        self.assertLess(fringe[0, -1, 1], 35.0)
        self.assertGreater(fringe[0, -1, 1], 15.0)
        self.assertTrue((side[:, -1, 1] < -68.0).all())
        self.assertTrue((abs(side[:, -1, 0]) < abs(side[:, 42, 0])).all())
        q, w, c, breeze = cut.locks(True, False, False)
        self.assertTrue(np.isfinite(q).all() and np.isfinite(c).all() and w.min() > 0)
        self.assertEqual(q.shape, breeze.shape)
        np.testing.assert_array_equal(breeze[:, 0], 0.0)
        self.assertGreater(np.abs(breeze[:, -1]).max(), 0.1)
