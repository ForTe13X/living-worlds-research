# SPDX-License-Identifier: MIT
"""Exercise the moving costume without starting a DCC or loading a figure."""

import unittest

import numpy as np

from showcases.tests import review

# isort: split
from atelier import muse_motion, muse_performance, muse_tailor


class Promenade(unittest.TestCase):
    def test_blink_finishes_at_the_socket(self):
        from dataclasses import replace

        from atelier import face, muse_features, sitting

        eye = sitting.expression(muse_features.pose(0.25))
        theta, opened, cuts = face.mask_rows(eye, 0.25)
        _, closed, _ = face.mask_rows(replace(eye, blink=1.0), 0.25)
        low = cuts[-1]
        np.testing.assert_allclose(closed[low], closed[low + 1], atol=1e-6)
        self.assertGreater(np.max(opened[low + 1] - closed[low + 1]), 6.0)
        stable = (opened >= 17.0) | (opened <= -17.0)
        np.testing.assert_allclose(closed[stable], opened[stable], atol=1e-6)
        self.assertGreaterEqual(np.diff(closed, axis=0).min(), -1e-6)

        # All open meridians of the cut must run into the moist lining.
        # Reuse the two fitted charts to check the blink and both corners.
        from atelier import muse_orbit

        for rows in (opened, closed):
            edge = rows[low : low + 2]
            x = face.width(edge, eye) * np.sin(theta)
            grid = np.stack([x, edge, 0.0 * x], axis=-1)
            for side in (-1, 1):
                sill, lid = muse_orbit.socket(grid, 1, side)
                np.testing.assert_array_equal(sill[0], lid[0])
                np.testing.assert_array_equal(sill[:, [0, -1]], lid[:, [0, -1]])
                self.assertTrue((lid[1:-1, 1:-1, 1] > sill[1:-1, 1:-1, 1]).all())
                self.assertTrue((np.diff(sill[..., 0], axis=1) > 0).all())
                self.assertTrue((np.diff(lid[..., 0], axis=1) > 0).all())
                open_side = (side * x[0] > 0) & (np.diff(edge, axis=0)[0] > 1e-6)
                self.assertTrue(np.isin(x[0, open_side], sill[-1, :, 0]).all())
                self.assertTrue(np.isin(x[1, open_side], lid[-1, :, 0]).all())

    def test_brow_and_lash_roots_follow_the_supporting_triangle(self):
        from atelier import muse_orbit

        # A meridian with a cut between rows seven and eight. Deform
        # the sheet at the same time as the strands and the brow pad.
        r, c = np.mgrid[:28, :80]
        grid = np.stack(
            ((c - 40) * 4.0, (r - 8) * 2.0 + np.where(r < 8, 0, 4), 7.0 - 0.034 * (c - 40) ** 2), axis=-1
        )
        shifted = grid.copy()
        shifted[..., 1] += 1.47 * np.cos(0.4 * c + 0.19 * r)
        shifted[..., 2] += np.sin(0.7 * r)
        t = np.linspace(0, 1, 8)
        for key, y in (("UpperLashes", 4.0), ("LowerLashes", -3.0), ("Brows", 15.0)):
            line = np.stack([22.37 + t, y + 2 * t, 6.0 + t], axis=-1)[None]
            data = muse_orbit.groom(grid, 8, key, line)
            indices, weights = data[0]
            self.assertTrue(np.all(weights >= 0))
            self.assertTrue((np.count_nonzero(weights, axis=1) <= 3).all())
            a = muse_orbit.carry(grid, key, data, line)
            b = muse_orbit.carry(shifted, key, data, line)
            mid = muse_orbit.sample(0.35 * grid + 0.65 * shifted, data[0])
            np.testing.assert_allclose(0.35 * a[0, 0] + 0.65 * b[0, 0], mid[0])
            self.assertTrue(((indices[0] // 80 < 8) == (key == "LowerLashes")).all())
        self.assertFalse(muse_orbit.elevation(grid[:10].reshape(-1, 3), 1, 1).any())
        self.assertGreater(muse_orbit.elevation(grid.reshape(-1, 3), 0, 1)[:, 1].max(), 5.0)

    def test_lower_lashes_hold_their_arc_above_a_rising_cheek(self):
        from atelier import muse_orbit

        r, c = np.mgrid[:24, :96]
        x = 2.0 * (c - 48)
        y = r - 14.0
        # At rest, every pointed end falls through the lid. The rising
        # cheek also presents a steeper plane to the same group of roots.
        flat = np.stack((x, y, 0.08 * x), axis=-1)
        raised = np.stack((x, y + 1.75, 0.08 * x - 0.43 * y), axis=-1)
        t = np.linspace(0, 1, 9)
        guide = np.stack([np.stack((s + t, -1.45 - 2 * t, s * 0.08 - t), axis=1) for s in [-22, 24]])
        widths = np.broadcast_to(0.34 * (1.0 - 0.95 * t), guide.shape[:2])
        roots, arc, tip = muse_orbit.lower_fan([flat, raised], 14, guide, widths)
        self.assertTrue(np.all((tip > 0) & (tip < widths)))
        for blend in (0.0, 0.35, 1.0):
            root = roots[0] + blend * (roots[1] - roots[0])
            x, y, z = np.moveaxis(root[:, None] + arc, 2, 0)
            gap = z - 0.08 * x + 0.43 * blend * (y - 1.75 * blend)
            np.testing.assert_allclose(gap[:, 0], 0, atol=1e-8)
            self.assertTrue(np.all(gap[:, 1:] > tip[:, 1:] * 0.5))

    def test_lip_and_lid_normals_do_not_bridge_the_opening(self):
        from atelier import face
        from atelier.forms import unit

        # A cut in each of three inclined planes. The gap is unrelated
        # to the local tangent and must not change either bank's normal.
        cuts = (3, 7, 11)
        y, x = np.mgrid[:16, -4:5].astype(float)
        z = 0.13 * y**2 + 0.22 * x
        for k in cuts:
            y[k + 1 :] += np.clip(4 - abs(x[k]), 0, 4)
        grid = np.stack((x, y, z), axis=-1)
        n = face.band_normals(grid, cuts)
        for k in cuts:
            for i, other in ((k, k - 1), (k + 1, k + 2)):
                along = unit(grid[other, 1:-1] - grid[i, 1:-1])
                np.testing.assert_allclose(np.sum(n[i, 1:-1] * along, axis=1), 0, atol=1e-7)
                np.testing.assert_allclose(np.linalg.norm(n[i, 1:-1], axis=1), 1.0)

    def test_hidden_cornea_stays_below_both_upper_folds(self):
        from atelier import face, muse_features

        # Measured on the Hero mesh in head space (mm). The inner fold
        # sits deepest in the grin, the opposite outer fold at rest.
        x, y, lid = np.array(
            [
                [-21.0, 4.65, 0.983],
                [-19.9, 5.48, 0.430],
                [41.6, 5.20, -4.930],
                [42.0, 5.27, -5.489],
            ]
        ).T
        cap = face.cornea(x, y) - muse_features.guard(x, y)
        self.assertGreater((lid - cap).min(), 0.4)

    @review
    def test_grinning_cheek_returns_under_ear_without_crossing_the_inner_wall(self):
        from atelier import face, muse_features, sitting

        smile = 1.0
        field = muse_features.sculpt_field(smile)
        expr = sitting.expression(muse_features.pose(1, smile))
        local, _, _ = face.mask_chart(expr, 0.24)
        jaw = face.jaw_offset(local.reshape(-1, 3), expr)
        pole = field.warp(jaw[jaw[:, 1] < -95])
        # The chin should stay over the lower incisors throughout the grin.
        self.assertLess(abs(pole[pole[:, 1].argmin(), 0]), 6.0)
        # In particular check the unobserved region of the volume next
        # to the ear. A surface-only falloff can invert that whole strip.
        p = np.mgrid[-65:66:5, -106:-19:5, -93:18:7].reshape(3, -1).T.astype(float)
        grad = np.stack([(field.warp(p + d) - field.warp(p - d)) / 0.02 for d in np.eye(3) * 0.01], axis=1)
        self.assertGreater(np.linalg.det(grad).min(), 0.3)

    def test_cubic_cage_carries_the_paint_and_its_normal_together(self):
        from atelier import muse_fit
        from atelier.forms import unit
        from atelier.muse_relief import Cage

        # Bend and twist a patch. Include exact lattice planes and a mark
        # beyond the active volume. Normals use the full cofactor, even
        # when the local map changes both area and orientation.
        rng = np.random.default_rng(431)
        offset = np.zeros((14, 12, 13, 3))
        offset[3:-3, 3:-3, 3:-3] = rng.normal(size=(8, 6, 7, 3)) * 0.41
        field = Cage(np.array([-16.0, -10.0, -13.0]), 2.5, offset)
        points = np.vstack([rng.uniform(-8.0, 8.0, (97, 3)), [-6, 0, -3], [0, 51, 0]])
        n = unit(rng.normal(size=points.shape))
        moved, normal = field.warp(points, n)
        np.testing.assert_allclose(moved, field.warp(points), atol=1e-11)
        np.testing.assert_array_equal(moved[-1], points[-1])
        self.assertGreater(abs(moved - points).max(), 0.1)
        np.testing.assert_allclose(normal, muse_fit.map_normals(points, n, field.warp), atol=2e-9)

    def test_face_field_preserves_eye_line_and_soft_tissue_through_the_grin(self):
        from atelier.muse_features import contour

        xyz = np.mgrid[-68:69:4, -108:5:4, -80:20:6].reshape(3, -1).T.astype(float)
        # Only the two sockets carry a rigid rim. Across the temple the
        # cheek has to blend over a longer arc to avoid a horizontal dent.
        eyes = (xyz[:, 1] >= -8.0) & (abs(xyz[:, 0]) <= 48.0) & (xyz[:, 2] >= -18.0)
        temple = np.column_stack((np.full(20, -61.0), -np.arange(20), np.full(20, -82.0)))
        for smile in (0.0, 0.5, 1.0):
            face = contour(xyz, smile)
            np.testing.assert_array_equal(xyz[eyes], face[eyes])
            x = contour(temple, smile)[:, 0]
            self.assertLess(abs(np.diff(x, n=2)).max(), 0.045)
            # Compress the angle of the jaw without folding the surface
            # or the wall on the other side of the new smile.
            ends = contour(np.array([[-52, -79, -30], [52, -79, -30]]), smile)
            self.assertLess(ends[1, 0] - ends[0, 0], 97)
            jacobian = np.stack([(contour(xyz + d, smile) - face) / 0.01 for d in np.eye(3) * 0.01], axis=1)
            self.assertGreater(np.linalg.det(jacobian).min(), 0.30)

    def test_gaze_pigment_follows_each_eye_when_the_mirror_splits_the_aim(self):
        shared = list(muse_performance.CHANNELS)
        extra = ["RightEyeLookRight", "LeftEyeLookRight", "RightEyeLookLeft", "LeftEyeLookLeft"]
        for labels in (shared, shared + extra):
            routed = list(muse_performance.pupil_channels(labels))
            self.assertEqual(len(routed), 4)
            for eye, key, i in routed:
                self.assertEqual(labels[i], (eye if labels != shared else "") + key)

    def test_nostril_corners_stay_on_the_same_skin_faces_through_the_smile(self):
        from atelier import face, muse_asset, muse_features, pattern, sitting

        for quality in muse_asset.LEVELS.values():
            count = int(800 * quality)
            theta = np.linspace(-np.pi, np.pi, count, endpoint=False)
            theta = theta[abs(theta) < 0.35][None, :]
            reference = None
            for smile in (0.0, 0.5, 1.0):
                pose = sitting.expression(muse_features.pose(quality, smile))
                seam = face.nasal_meridians(theta, pose)
                self.assertGreater(np.diff(seam).min(), 0.0)
                low, high = face.incision(seam, -39.6, face.nostril, pose)
                opened = high - low > 1e-4
                if reference is not None:
                    np.testing.assert_array_equal(opened, reference)
                reference = opened
                # Exercise the actual fan indices on both cuts with an
                # unfolded lining. A pinched edge must use just one vertex.
                for side in (-1, 1):
                    keep = (theta * side >= 0)[0]
                    y = low + (high - low) * np.linspace(0, 1, 4)[:, None]
                    grid = face.v3(face.width(y, pose) * np.sin(seam), y, np.zeros_like(y))[:, keep]
                    sample = pattern.Fitting()
                    face.inlet(sample, "lining", grid, grid)
                    mesh = sample["lining"]
                    a, b, c = mesh.points[mesh.faces].transpose(1, 0, 2)
                    self.assertGreater(np.cross(b - a, c - a)[:, 2].min(), 0.0)
                    self.assertEqual(len(mesh.points), 2 + len(grid) * opened[0, keep].sum())

    def test_moving_makeup_stays_on_lids_and_lips_without_folding(self):
        from unittest.mock import Mock

        from atelier import face, muse_features, sitting

        layout = None
        for smile, blink in ((0.0, 0.0), (1.0, 1.0)):
            draw = Mock()
            expression = sitting.expression(muse_features.pose(1.0, smile, blink))
            face.glazes(draw, expression, makeup_only=True)
            _, marks, pressure, _, _ = draw.lines.call_args.args
            y = marks[..., 1]
            eyes, lips = y.min(axis=1) > -14, y.max(axis=1) < -43
            self.assertTrue(eyes.any() and lips.any() and (eyes | lips).all())
            if layout is not None:
                np.testing.assert_array_equal(eyes, layout)
            layout = eyes
            edge, normals, faces = muse_features.brush_edges(marks, pressure, expression)
            width = np.linalg.norm(edge[:, :, 1] - edge[:, :, 0], axis=-1)
            np.testing.assert_allclose(width[:, 1:-1], pressure[:, 1:-1], atol=1e-10)
            expected = np.maximum(pressure[:, [0, -1]], np.minimum(0.024, 0.16 * pressure[:, [1, -2]]))
            np.testing.assert_allclose(width[:, [0, -1]], expected, atol=1e-10)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1.0)
            # A fine tip can turn over after rounding to float USD coordinates.
            world = (edge * 0.001085 + [0.0, 1.6585, 0.097]).astype(np.float32)
            for points in edge, world:
                a, b, c, d = points.reshape(-1, 3)[faces].transpose(1, 0, 2)
                self.assertGreater(np.cross(b - a, c - a)[:, 2].min(), 0)
                self.assertGreater(np.cross(c - a, d - a)[:, 2].min(), 0)

    def test_moving_brush_follows_the_camera_through_a_reflection_and_a_gust(self):
        from atelier.muse_ink import project, stations

        # In world space these two curves share the same diagonal.
        # Their optical slopes differ with depth, then reverse in glass.
        a = np.array([[-1, -1, -5], [0, 0, -4], [1, 1, -3]], dtype=float)
        bundle = np.concatenate([a, a + [1, 0, 0]])
        forward = np.eye(4)
        glass = np.diag([-1.0, 1.0, 1.0, 1.0])
        plain = project(bundle, forward, (2, 3), 1)
        back = project(bundle, glass, (2, 3), 1)
        np.testing.assert_allclose(plain[:3], np.tile([0.5, 0, 1], (3, 1)))
        np.testing.assert_allclose(back[:, 1], 1.0 - plain[:, 1])
        np.testing.assert_allclose(back[:, 0], plain[:, 0])
        self.assertGreater(plain[-1, 0], plain[0, 0])

        fixed = np.repeat(forward[None], 9, axis=0)
        fixed[:, 3, 2] = -5.0
        wind = 1.0 - abs(np.linspace(-1, 1, 9))
        self.assertEqual(stations(fixed, wind), [0, 4, 8])
        self.assertEqual(stations(fixed, wind * 0.0), [0, 8])
        # A steady smile crosses a different facial target at its midpoint.
        # The cheek strokes should carry that change even on a still head.
        pose = np.stack([muse_performance.expression(x, 0, 0, 0)[:5] for x in np.linspace(0, 1, 9)])
        self.assertEqual(stations(fixed, pose, tolerance=0.032), [0, 4, 8])

    def test_dressed_ring_eases_a_reversing_track_without_releasing_the_ends(self):
        from atelier.muse_groom import ease_turns

        t, a = np.meshgrid(np.linspace(0, 1, 49), np.arange(12) * np.pi / 6, indexing="ij")
        ring = np.stack([np.cos(a), 27.0 * t, np.sin(a)], axis=-1)
        ring[22:25, 0, 1] -= [0.34, 1.28, 0.61]
        before = ring.copy()
        ease_turns(ring)
        np.testing.assert_array_equal(ring[[0, -1]], before[[0, -1]])
        np.testing.assert_array_equal(ring[:, 1:], before[:, 1:])
        self.assertGreater(float(np.diff(ring[:, 0, 1]).min()), 0.0)

    def test_moving_the_comb_keeps_the_volume_between_the_locks(self):
        from atelier.muse_groom import clear_collar, set_waves

        # The fitted displacement acts throughout the volume. One handle
        # must not invert a ring hidden just behind the visible outline.
        q = np.mgrid[-158:141:21, -134:127:21, -143:45:21].reshape(3, -1).T.astype(float)
        # The roll below the ear and the spread around the neck overlap
        # between grid planes. Sample both sides of that turn as well.
        q = np.vstack([q, [-60, -124, -115], [60, -124, -91]])
        for held in (False, True):
            for deform in (set_waves, clear_collar):
                surface = deform(q, held)
                np.testing.assert_allclose(deform(q[::-1], held), surface[::-1], atol=1e-10)
                jac = np.stack([(deform(q + d, held) - surface) / 0.01 for d in 0.01 * np.eye(3)], axis=2)
                self.assertGreater(float(np.linalg.det(jac).min()), 0.30)
        # At the near turn the end of the fedora lock came through
        # the throat. Hold its inside edge clear of the visible skin.
        tip = clear_collar(np.array([[14.2, -125.2, -52.8]]), True)
        self.assertGreater(tip[0, 0], 28.0)

    def test_skin_wash_stays_in_physical_space_and_spares_the_lip(self):
        from atelier import muse_dermis as skin

        y, x = np.mgrid[-76:-17, 2:44]
        rest = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
        c = np.tile(np.array([0.53, 0.232, 0.11]), (len(rest), 1))
        c[::2] *= 1.37
        lip = (np.abs(rest[:, 1] + 64) < 7) & (rest[:, 0] < 20)
        c[lip] = [0.27, 0.045, 0.021]
        result = skin.complexion(rest)(c)
        np.testing.assert_allclose(result[lip], c[lip], atol=1e-8)
        # Adding samples to already occupied bins leaves the light unchanged.
        ix = np.r_[np.arange(len(c)), np.arange(1, len(c), 3)]
        np.testing.assert_allclose(skin.complexion(rest[ix])(c[ix])[: len(c)], result)
        cheek = (rest[:, 0] > 29) & (rest[:, 1] > -33)
        self.assertLess(result[cheek, 0].std(), 0.54 * c[cheek, 0].std())

    def test_fine_hair_keeps_the_same_roots_and_centres_at_both_densities(self):
        from atelier import muse_tendrils as hair

        class Collector:
            def lines(self, name, q, width, material, ink):
                self.bundle = q, width, ink

        fine, light = Collector(), Collector()
        for hat, guides in ((False, hair.OPEN), (True, hair.PINNED)):
            hair.dress(fine, hat, 1.0)
            hair.dress(light, hat, 0.41)
            a = b = 0
            for _, breadth, guide in guides:
                count = round(17 * breadth)
                for high, low in zip(fine.bundle, light.bundle, strict=True):
                    part = high[a : a + count : 2, ::2]
                    np.testing.assert_array_equal(part, low[b : b + len(part)])
                np.testing.assert_allclose(fine.bundle[0][a, 0], guide[0])
                a += count
                b += len(part)
            for _, widths, ink in (fine.bundle, light.bundle):
                self.assertTrue(np.all(widths > 0) and np.isfinite(ink).all())
                self.assertTrue((widths[:, -1] < widths.max(axis=1)).all())

    def test_exchange_weave_keeps_panel_size_and_wraps_the_sleeve(self):
        from atelier.muse_fabric import weave

        v, u = np.meshgrid(np.linspace(0, 54, 9), np.arange(8) * np.pi / 4, indexing="ij")
        rest = np.stack([11 * np.cos(u), v, 11 * np.sin(u)], axis=-1).astype("f4")
        pigment = np.stack([u * 0.0 + 0.45, 0.15 + v * 0.01, 0.5 + np.cos(u) * 0.25], axis=-1)
        for yarn in ("Linen", "Tweed", "Felt"):
            cloth = weave(pigment, rest, True, yarn, 27)
            self.assertEqual(cloth.shape, (105, 131, 3))
            np.testing.assert_array_equal(cloth, weave(pigment, rest, True, yarn, 27))
            np.testing.assert_allclose(cloth[:, -1, 2] / cloth[:, -1, 0], 0.75 / 0.45, atol=0.011)
            np.testing.assert_allclose(cloth.mean((0, 1)), pigment.mean((0, 1)), atol=0.008)

    def test_hair_threads_stay_attached_as_the_lock_moves(self):
        from atelier.muse_groom import parting
        from atelier.muse_swatches import lock_colour

        t, phi = np.meshgrid(np.linspace(0, 1, 32), np.arange(12) * np.pi / 6, indexing="ij")
        rings = np.stack([np.cos(phi), t * 40, np.sin(phi)], axis=-1)
        color = np.full_like(rings, 0.2)
        delta = np.array([3.0, 2.0, -5.0])
        hair, width, tint = parting("Wave", rings, color, 17)
        moved, widths, dye = parting("Wave", rings + delta, color, 17)
        np.testing.assert_allclose(moved, hair + delta)
        np.testing.assert_array_equal(widths, width)
        np.testing.assert_array_equal(tint, dye)
        self.assertTrue((width[:, -1] == 0).all())
        self.assertTrue((width[:, 15] > 0).all())
        # Identical meridians have the same pigment at either resolution.
        field = lock_colour(color, 133, 288)
        np.testing.assert_allclose(field[:, ::2], lock_colour(color, 133, 144))

    def test_skin_map_obeys_cuts_and_streaming_boundaries(self):
        from atelier import muse_skin as skin
        from atelier import muse_swatches as swatches

        seams = (0, 7, 13, 19, 27)
        uv = skin.uv(32, seams)
        self.assertTrue(np.all(np.diff(uv[:, 0, 1]) > 0))
        self.assertTrue(np.all(np.diff(uv[0, :, 0]) > 0))
        self.assertGreater(uv[0, 22, 0] - uv[0, 10, 0], 0.64)
        self.assertTrue(np.array_equal(uv[:, ::2], skin.uv(16, seams)))

        # A rising cheek with a sheared texture grid. The slope in the
        # material frame must still give the same two tangent components.
        v, u = np.mgrid[:27, :32].astype(float)
        points = np.stack([u + 0.38 * v, v, 0.0 * v], axis=2)
        dh = 0.07 * points[..., 0] - 0.13 * v
        rgb = skin.relief(points, dh)
        normal = 2.0 * rgb - 1.0
        np.testing.assert_allclose((normal / normal[..., 2:]).mean((0, 1)), [-0.07, 0.13, 1.0], atol=1e-6)
        points = points.reshape(-1, 3)
        axis = np.broadcast_to([0.0, 0.0, 1.0], points.shape)
        tangent = skin.tangent(points, axis, 32)
        np.testing.assert_allclose(np.linalg.norm(tangent, axis=1), 1.0)
        np.testing.assert_allclose(np.sum(tangent * axis, axis=1), 0.0)

        field = np.zeros((27, 32, 8), np.float32)
        field[..., :3] = points.reshape(27, 32, 3)
        field[7:13, :, 3] = 0.51
        field[13:19, :, 4] = 0.26
        field[19:, :, 5] = 0.72

        def bake(n, *, workers=1):
            strips = skin.strips(field, seams, 128, rows=n, workers=workers)
            return tuple(swatches.textures(strips, (True, False, False)))

        paint, film, normals = bake(7)
        self.assertEqual((paint, film, normals), bake(128))
        self.assertEqual((paint, film, normals), bake(5, workers=3))
        self.assertIn(b"sRGB", paint[:50])
        for layer in (film, normals):
            self.assertNotIn(b"sRGB", layer[:50])
        image = np.concatenate([s[0] for s in skin.strips(field, seams, 128)])
        self.assertFalse((np.count_nonzero(image, axis=-1) > 1).any())

    def test_finish_only_paints_unmasked_columns_and_dyes_before_encoding(self):
        from atelier import muse_skin as skin
        from atelier import muse_swatches as swatches

        field = np.zeros((27, 32, 8), np.float32)
        v, u = np.mgrid[:27, :32]
        field[..., 0] = u - 16
        field[..., 1] = v - 41
        field[..., 2] = -78
        field[..., 3:] = [0.56, 0.27, 0.182, 0.5, 0.67]
        for window in (slice(0, 0), slice(7, 22), slice(0, 4), slice(23, 32)):
            field[..., 2] = -78
            field[:, window, 2] = 10
            for a, b in zip(skin.finish(field, b""), skin._finish(field, b""), strict=True):
                np.testing.assert_allclose(a, b, atol=2e-7)
        # The exposed skin behind a short sideburn also needs the pore
        # pass where the lateral surface is nearly parallel to depth.
        side = field.copy()
        side[..., 0] = 63.5
        side[..., 2] = -76.0 + u * 0.3
        tint, _, normals = skin.finish(side, b"")
        self.assertGreater(np.std(tint[..., 0]), 0.001)
        self.assertGreater(np.std(normals[..., 0]), 0.001)
        seams = (0, 7, 13, 19, 27)
        gain = (0.265, 0.327, 0.407)
        layers = skin.strips(field, seams, 64)
        painted = ((rgb * np.array(gain, np.float32), finish, normal) for rgb, finish, normal in layers)
        original = skin.bake(field.tobytes(), 32, seams, 64, b"")
        tinted = skin.bake(field.tobytes(), 32, seams, 64, b"", gain)
        self.assertEqual(tinted, tuple(swatches.textures(painted, (True, False, False))))
        self.assertNotEqual(original.pigment, tinted.pigment)
        self.assertEqual(original[1:], tinted[1:])

    def test_ensemble_reuses_the_skin_without_leaking_another_plays_gaze_colour_or_sleeve(self):
        from atelier import muse_ensemble, muse_repertoire

        weights = muse_ensemble.weights
        (salute,) = muse_repertoire.ROLES["passante"]
        visitor, _ = muse_repertoire.ROLES["miroir"]
        reader, _ = muse_repertoire.ROLES["poste"]
        pigment = ["Smile", "BlinkHalf", "GardenSmile", "GardenBlinkHalf", "LiftBrow"]
        motion = ["Smile", "LiftBrow", "BlinkHalf"]
        self.assertEqual(weights(pigment, reader, "Mask", motion), (None, None, 0, 2, 1))
        self.assertEqual(weights(pigment, visitor, "Mask", motion), (0, 2, None, None, 1))
        eyes = ["LookUp", "RightEyeLookUp", "LeftEyeLookUp"]
        self.assertEqual(weights(["LookUp"], reader, "LeftEye", eyes), (2,))
        self.assertEqual(weights(["LookUp"], visitor, "RightEye", eyes), (1,))
        self.assertEqual(weights(["LookUp"], salute, "RightEye", eyes[:1]), (0,))
        folds = ["SaluteFold01", "SleeveTurn08"]
        self.assertEqual(weights(folds, visitor, "FellR", folds[1:]), (None, 0))
        self.assertEqual(weights(folds, salute, "FellR", folds[:1]), (0, None))
        self.assertEqual(weights(folds, reader, "FellR", motion), (None, None))
        with self.assertRaises(ValueError):
            weights(["Missing"], reader, "Mask", motion)

    def test_portable_eye_preserves_the_tear_film_on_shared_and_independent_aims(self):
        from types import SimpleNamespace

        from atelier import muse_gltf, muse_skin

        # The radial finish belongs to the iris only. A bright reflection
        # and the white at either edge must survive resampling unaltered.
        chart = np.full((7, 9, 3), 0.057, dtype=np.float32)
        ink = muse_skin.iris(chart, 1, 128)
        self.assertEqual(ink.shape, (64, 128, 3))
        np.testing.assert_allclose(ink[:, [0, -1]], 0.057, atol=1e-6)
        self.assertGreater(np.std(ink[:, 49:79]), 0.004)
        np.testing.assert_allclose(muse_skin.iris(chart + 0.5, -1, 128), 0.557, atol=1e-6)

        rgb = np.array(
            [
                [[0.02, 0, 0.15], [0.81, 0.74, 0.62]],
                [[0.97, 0, 0.79], [0.12, 0.14, 0.15]],
                [[0.15, 0, 0.25], [0.22, 0.13, 0.11]],
            ]
        )
        attrs = dict(
            zip(("primvars:displayColor", "primvars:LookLeftPaint", "primvars:LookRightPaint"), rgb)
        )
        prim = SimpleNamespace(
            GetName=lambda: "RightEye",
            HasAttribute=attrs.__contains__,
            GetAttribute=lambda name: SimpleNamespace(Get=lambda: attrs[name]),
        )
        # A seam can repeat vertices or change their order in the export.
        index = [1, 0, 1]
        scene = SimpleNamespace(accessor=lambda a, target: a)
        for texture in (False, True):
            base, zero, changes = muse_gltf.tint_morphs(scene, prim, index, rgb[0, index], texture)
            high = rgb.max(axis=0)[index] if texture else 1.0
            np.testing.assert_allclose(high * (base + zero), rgb[0, index])
            for i, name in enumerate(muse_performance.GAZE, 1):
                self.assertIs(changes[name], changes["RightEye" + name])
                np.testing.assert_allclose(high * (base + changes[name]), rgb[i, index])
        del attrs["primvars:LookRightPaint"]
        self.assertIsNone(muse_gltf.tint_morphs(scene, prim, index, rgb[0, index], False))

    def test_inner_lip_keeps_each_meridian_in_the_smile_and_the_rest_pose(self):
        from types import SimpleNamespace

        from atelier import muse_gltf
        from atelier.forms import quad_grid

        # The lining returns into the face within a millimetre. Bridging
        # the first three rings with a chord exposes it through the skin.
        rows, cols = 102, 136
        quads = quad_grid((rows, cols), True)
        positions = np.arange(rows * cols * 3).reshape(-1, 3)
        attrs = {
            "faceVertexCounts": np.full(len(quads), 4),
            "faceVertexIndices": quads.ravel(),
            "normals": np.ones_like(positions),
        }
        prim = SimpleNamespace(
            GetName=lambda: "Mouth",
            GetAttribute=lambda name: SimpleNamespace(Get=lambda: attrs[name]),
        )
        points, _, faces, samples = muse_gltf.chart(prim, positions)
        np.testing.assert_array_equal(points, positions)
        np.testing.assert_array_equal(faces, quads)
        np.testing.assert_array_equal(samples, np.arange(len(positions)))

    def test_weight_moves_during_the_swing_only(self):
        loaded = np.ones((144, 2), dtype=bool)
        loaded[47:60, 1] = False
        loaded[62:75, 0] = False
        pelvis = np.zeros((144, 3))
        plant = muse_motion.catch_step(loaded, pelvis, 0.109)
        np.testing.assert_allclose(plant[:47], 0.0)
        np.testing.assert_allclose(plant[75:, :, 2], 0.109)
        np.testing.assert_allclose(pelvis[-1], [0.0, 0.0, 0.109])
        np.testing.assert_allclose(np.diff(plant, axis=0)[loaded[1:] & loaded[:-1]], 0.0)
        self.assertGreater(plant[60, 1, 2] - plant[60, 0, 2], 0.108)
        self.assertTrue(np.all(np.diff(pelvis[:, 2]) >= 0.0))

    def test_boot_correction_cannot_reverse_a_nearly_straight_knee(self):
        names = [
            n + ".R" for n in ("upperleg01", "upperleg02", "lowerleg01", "lowerleg02", "foot", "toe1-1")
        ]
        # A small bend before the heel plant. The fitting brings the ankle
        # back 59 mm, far enough to carry the old pole through the leg.
        hip = np.zeros(3)
        foot = np.array([0.006, -0.861, 0.246])
        for knee in (foot * 0.5, np.array([0.004, -0.433, 0.137])):
            original = np.array([hip, knee / 2, knee, (knee + foot) / 2, foot, foot + [0, -0.06, 0.15]])
            before = np.linalg.norm(np.diff(original, axis=0), axis=1)
            for amount in np.linspace(0.1, 1, 10):
                shift = np.array([0, -0.007, -0.059]) * amount
                points = original.copy()
                axes = np.repeat(np.eye(3)[None], len(names), axis=0)
                muse_motion.solve_leg(names, "R", points, axes, shift)
                np.testing.assert_allclose(points[-2:], original[-2:] + shift)
                np.testing.assert_allclose(np.linalg.norm(np.diff(points, axis=0), axis=1), before)
                np.testing.assert_allclose(np.linalg.det(axes), 1.0)
                self.assertGreater(np.cross(points[2], points[4])[0], 0.0)

    def test_cheek_return_preserves_the_hue_and_the_lip_corner(self):
        points = np.array(
            [
                [40.0, -49.0, 1.2],  # dark and intermediate pigment along the same fold
                [40.0, -49.0, 1.2],
                [40.0, -49.0, 1.2],
                [32.0, -55.0, 3.0],  # lip corner
                [40.0, -49.0, -68.0],  # back of head
                [-40.0, -49.0, 1.2],
            ]
        )
        base = np.tile([0.51, 0.23, 0.11], (len(points), 1))
        paint = base * np.array([0.15, 0.48, 1.22, 0.13, 0.2, 0.3])[:, None]
        adjusted = muse_performance.fold_colour(points, base, paint, 1.0)
        np.testing.assert_array_equal(adjusted[2:], paint[2:])
        ratio = adjusted[:2] / base[:2]
        self.assertTrue(0.45 < ratio[0, 0] < ratio[1, 0] < 0.8)
        np.testing.assert_allclose(ratio[:, 0], ratio[:, 2])

    def test_smile_and_closure_share_a_single_pose(self):
        for smile in np.linspace(0.0, 1.0, 7):
            for blink in np.linspace(0.0, 1.0, 5):
                w = muse_performance.expression(smile, blink, -11.0, 5.0, 0.7, 0.6)
                self.assertEqual(len(w), len(muse_performance.CONTROLS))
                self.assertGreaterEqual(w.min(), 0.0)
                self.assertLessEqual(w[:5].sum(), 1.000001)
                self.assertAlmostEqual(w[2:5].sum(), blink, places=6)
                self.assertAlmostEqual(w[0] + w[3] + 0.5 * (w[1] + w[4]), smile, places=6)
                # A blink has no effect on the brushwork, including at
                # the transition between the half and full smile.
                middle, full = muse_performance.tint_weights(w)
                np.testing.assert_allclose(
                    [middle * (1.0 - full), full], [w[1] + w[4], w[0] + w[3]], atol=1.0e-7
                )
        for frame in (17.5, 68.0, 107.0, 136.5):
            self.assertAlmostEqual(muse_performance.performance(frame)[2:5].sum(), 1.0, places=6)

    def test_tie_roll_keeps_the_knot_fixed_and_the_pattern_visible(self):
        bind = {
            "names": [
                "root",
                "spine05",
                "spine04",
                "spine03",
                "spine02",
                "spine01",
                "neck01",
                "neck02",
                "neck03",
                "head",
            ]
        }
        cuts = [muse_tailor.flying_silk(bind, 0.41, w) for w in (0.0, 0.5, 1.0)]
        for name in ("FreeBlade", "FreeKeeper"):
            prim = cuts[0][name]
            cols = int(np.sort(prim.faces[0])[2])
            source = prim.points.reshape(-1, cols, 3)
            for wind in np.linspace(-1.0, 1.0, 9):
                air, lift = muse_performance.expression(0.0, 0.0, 0.0, 0.0, breeze=wind)[-2:]
                self.assertGreaterEqual(min(air, lift, 1.0 - air - lift), 0.0)
                xyz = sum(
                    v * p[name].points for p, v in zip(cuts, (1.0 - air - lift, air, lift), strict=True)
                )
                a, b, c, d = xyz[prim.faces].transpose(1, 0, 2)
                self.assertTrue(
                    (np.sum(np.cross(b - a, c - a) * np.cross(c - a, d - a), axis=1) > 0.0).all()
                )
                sheet = xyz.reshape(source.shape)
                np.testing.assert_allclose(sheet[0], source[0], atol=0.00001)
                if name == "FreeBlade" and wind == 1.0:
                    width = sheet[-8, -1] - sheet[-8, 0]
                    self.assertGreater(np.linalg.norm(width[1:]), 0.04)

        # In the promenade the silk responds to the same gust as the
        # hair, with a small delay. The weights stay inside the three cuts.
        times = np.arange(51.0, 72.0, 0.25)
        wind, half, full = np.array([muse_performance.performance(t)[-3:] for t in times]).T
        self.assertLessEqual((half + full).max(), 1.0)
        self.assertGreater(full.max(), 0.80)
        lag = times[full.argmax()] - times[wind.argmax()]
        self.assertTrue(1.0 <= lag <= 3.0, lag)

    def test_knee_compression_follows_the_edited_leg(self):
        names = [f"{part}.{side}" for side in "LR" for part in ("upperleg01", "lowerleg01", "foot")]
        legs = np.array([[0, 2, 0], [0, 1, 0], [0, 0, 0], [1, 2, 0], [1, 1, 0], [1, 1, 1]], dtype=float)
        weights = muse_performance.drape(muse_performance.performance(61.5), names, legs)
        self.assertEqual(len(weights), len(muse_performance.CHANNELS))
        np.testing.assert_allclose(weights[-2:], [0.0, 1.0])
