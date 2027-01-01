"""Small numerical regressions for the Houdini rigs. No Houdini session needed."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from showcases.tests import pose, review

# isort: split
from atelier import (
    articulation,
    bite,
    clothshade,
    combing,
    correspondence,
    dentition,
    face,
    felt_survey,
    fibre,
    filbert,
    fit_clothshade,
    fit_combing,
    fit_hairshade,
    fit_modelling,
    fit_outline,
    fit_streaks,
    forms,
    hairshade,
    measure,
    millinery,
    modelling,
    occlusion,
    ocular_survey,
    oral_survey,
    photometry,
    pigment,
    pigment_survey,
    planes,
    rays,
    registration,
    sections,
    sitting,
    strand_map,
    streaks,
    tailoring,
    take,
    waves,
)


class Contour(unittest.TestCase):
    def test_multiple_intersections_keep_the_outer_fold(self):
        # A cut through a concavity has *four* crossings. The outer ones
        # are 250 and 350. Local maximization near the nose misses the
        # small bulge on the left and gives the inner boundary at 280.
        from unittest.mock import patch

        def bowed(p, theta, y):
            radius = np.sqrt(np.maximum(0.0, y + 108.0))
            u, v = radius * np.sin(theta), radius * np.cos(theta)
            boundary = -0.045 * (u + 5.0) * (u + 4.0) * (u + 2.0) * (u - 5.0)
            return np.stack([300.0 + 10.0 * u, 604.0 + boundary - 1.3 * (v - 0.2) ** 2], axis=-1), None

        with patch.object(registration, "meridian", bowed):
            points, _ = registration.boundary(None, [604.0, 604.0], 1, [-1.0, 1.0])
            np.testing.assert_allclose(points, [[250.0, 604.0], [350.0, 604.0]], atol=0.0002)
            with self.assertRaises(ValueError):
                registration.boundary(None, [800.0], 1, -1.0)

    def test_segment_extrema_include_disjoint_patches(self):
        a = np.array([[1.0, 3.0], [2.0, 5.0], [4.0, 5.0], [4.0, 3.0]])
        points = np.vstack([a, a + [5.0, 0.0]])
        polys = np.array([[0, 1, 2, 3], [7, 6, 5, 4]])
        x = sections.outer_cuts(points, polys, 1, [4.0, 4.5])
        np.testing.assert_allclose(x, [[1.5, 9], [1.75, 9]])
        with self.assertRaises(ValueError):
            sections.outer_cuts(points, polys, 1, [6.0])

    @review
    def test_fitted_widths_and_vertical_trace(self):
        for v in (False, True):
            p = pose(v)
            chords = sections.chords(p, v)
            tip = sections.bottom_marks(p, v)
            w = np.array([row["width_error"] for row in chords])
            y = np.array([row["offset_y"] for row in tip])
            self.assertLess(np.sqrt(np.mean(w * w)), 2.1)
            self.assertLess(np.sqrt(np.mean(y * y)), 1.1)
            expr = sitting.expression(p)
            grid, _, cuts = face.mask_chart(expr, 0.125)
            # Shared triangle vertices, both sides of the seams and both poles.
            ids = np.r_[
                0,
                (np.asarray(cuts)[:, None] * grid.shape[1] + [43, 62, 147]).ravel(),
                grid.size // 3 - 1,
                0,
            ]
            subset = face.mask_chart(expr, 0.125, vertices=ids)[0]
            np.testing.assert_allclose(subset, grid.reshape(-1, 3)[ids], rtol=0, atol=1e-11)


class Pinhole(unittest.TestCase):
    def test_camera_round_trip_and_depth_order(self):
        lens = pose().lens
        uv = np.array([[130.0, 40.0], [150.0, 40.0], [130.0, 60.0]])
        xyz = sitting.backproject(uv, np.array([800.0, 930.0, 1100.0]), lens)
        other, depth = sitting.project(xyz, lens)
        np.testing.assert_allclose(other, uv, atol=1.0e-10)
        np.testing.assert_allclose(depth, [800.0, 930.0, 1100.0])
        index = np.array([[0, 1, 2]])
        raster = rays.SurfaceMap(lens)
        raster.mesh("near", xyz, index)
        raster.mesh("far", sitting.backproject(uv, depth + 300.0, lens), index)
        maps = raster.arrays()
        cell = (46, 136)
        self.assertEqual(maps["paths"][maps["object_id"][cell]], "near")
        u, v = maps["weights"][cell]
        # Perspective-correct barycentric depth, checked from both directions.
        p = np.array([1.0 - u - v, u, v]) @ xyz
        xy, z = sitting.project(p, lens)
        np.testing.assert_allclose(xy, [136.5, 46.5], atol=0.0001)
        self.assertAlmostEqual(z, maps["depth_mm"][cell], places=3)
        self.assertEqual(maps["element"][0, 0], -1)
        self.assertEqual(maps["object_id"][0, 0], 0)

    def test_offset_shot_camera_has_its_own_pixel_grid(self):
        size = (92, 60)
        view = np.eye(4)
        view[3, :3] = [-1.0, -2.0, -4.0]
        projection = np.diag([2.4, 3.68, -1.0, 0.0])
        projection[2] = [0.25, -0.2, -1.0, -1.0]
        projection[3, 2] = -0.01
        lens = sitting.Pinhole.from_usd(view, projection, size)
        p = np.array([[1.0, 2.0, 1.0], [1.3, 2.06, 1.0], [1.14, 1.78, 1.1]])
        clip = np.column_stack([p, np.ones(3)]) @ view @ projection
        expected = size * (0.5 + clip[:, :2] / clip[:, 3:] * [0.5, -0.5])
        xy, depth = lens.project(p * 1000)
        np.testing.assert_allclose(expected, xy)
        np.testing.assert_allclose(lens.origin + lens.direction(xy) * depth[:, None], p * 1000)
        atlas = rays.SurfaceMap(lens)
        atlas.mesh("hand", p * 1000, np.array([[0, 1, 2]]))
        atlas.curves("strand", np.array([[1060, 1910, 2000], [1060, 2040, 2000]]), np.array([2]), 26.0)
        ids = atlas.arrays()["object_id"]
        self.assertEqual(ids.shape, (60, 92))
        self.assertEqual(ids[25, 37], 2)
        self.assertEqual(ids[25, 40], 1)
        with self.assertRaises(ValueError):
            sitting.Pinhole.from_usd(view, np.eye(4), size)

    def test_mixed_polygon_ids(self):
        tri = rays.triangles(np.arange(10), np.array([3, 4, 3]))
        np.testing.assert_array_equal(tri, [[0, 1, 2], [3, 4, 5], [3, 5, 6], [7, 8, 9]])
        with self.assertRaises(ValueError):
            rays.triangles(np.arange(5), np.array([5]))

    def test_fractional_pixel_groups_are_not_silently_rescaled(self):
        with self.assertRaises(ValueError):
            correspondence.cell_means(np.zeros((1536, 1152, 1), "u1"))


class Pigments(unittest.TestCase):
    def test_colour_metric(self):
        # Sharma, Wu and Dalal supplemental reference pair.
        a = np.array([50.0, 2.6772, -79.7751])
        b = np.array([50.0, 0.0, -82.7485])
        self.assertAlmostEqual(float(measure.de2000(a, b)), 2.0425, places=4)
        neutral = measure.lab(np.array([[0.0, 0.0, 0.0], [255.0, 255.0, 255.0]]))
        np.testing.assert_allclose(neutral, [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], atol=1.0e-5)
        np.testing.assert_allclose(measure.de2000(neutral, neutral), 0.0, atol=1.0e-9)

    def test_paint_change_reuses_only_verified_light(self):
        with tempfile.TemporaryDirectory() as tmp:
            study = Path(tmp)
            index = study / "levels.json"
            raw = study / "exposure.0001.exr"
            ink = study / "swatch.0001.png"
            raw.write_bytes(b"light")
            ink.write_bytes(b"ink")
            capture = {"samples": 60}
            take.write(index, {"files": take.sealed(study), "lighting": capture, "paint": "A"})

            def reuse(key, brush="A", lighting=capture):
                out = study / key
                out.mkdir()
                return photometry.restore(out, [index], lighting, brush, [raw.name], [ink.name])

            self.assertEqual(reuse("same"), "finished")
            self.assertEqual(reuse("changed", "B"), "light")
            self.assertFalse((study / "changed" / ink.name).exists())
            self.assertEqual(reuse("sampling", lighting={"samples": 84}), "none")
            ink.write_bytes(b"replaced")
            self.assertEqual(reuse("repaint"), "light")
            raw.write_bytes(b"replaced")
            self.assertEqual(reuse("rerender"), "none")
            self.assertEqual((study / "same" / raw.name).read_bytes(), b"light")

    def test_linear_response_with_clipped_bracket(self):
        levels = np.array([[0.9, 2.0], [1.0, 2.0], [0.9, 4.0], [0.4, 2.0], [0.9, 0.3]])
        slope = np.array([[10.0, -15.0, 21.0], [0.5, 3.0, -1.0]])
        zero = np.arange(180).reshape(12, 15, 1) + np.array([20.0, 30.0, 40.0])
        swatches = zero[None] + ((levels - levels[0]) @ slope)[:, None, None, :]
        mid, raw, fit = photometry.exposure_model(swatches, levels, radius=2)
        np.testing.assert_allclose(mid, zero, atol=0.0001)
        for gradients in (raw, fit):
            np.testing.assert_allclose(
                gradients, np.broadcast_to(slope[:, None, None], gradients.shape), atol=0.0002
            )
        with self.assertRaises(ValueError):
            photometry.exposure_model(swatches[:-1], levels[:-1])

    def test_lattice_partition_and_spline_round_trip(self):
        q = np.array([[0.0, 0.0, -5.0], [6.0, 7.5, 9.0], [0.0, 0.0, -80.0], [170.0, 8.0, 12.0]])
        idx, w = modelling.stencil(q)
        self.assertEqual(idx.shape, (4, 16))
        np.testing.assert_allclose(w.sum(1), [1.0, 1.0, 0.0, 0.0])
        a = np.zeros((2, modelling.SIZE, 3))
        a[:, idx[0]] = [0.12, -0.3, 0.1]
        with tempfile.TemporaryDirectory() as path:
            out = Path(path) / "coeff.csv"
            fit_modelling.write(out, a)
            np.testing.assert_allclose(modelling.read(out), a)
            with self.assertRaises(FileExistsError):
                fit_modelling.write(out, a)

    def test_no_fit_leakage_from_excluded_samples(self):
        y, x = np.indices((27, 36)).reshape(2, -1)
        q = np.column_stack(((x - 18) * 0.3, (y - 11) * 0.31, x * 0.0 + 17.0))
        b = np.full((27, 36, 3), 145.0)
        a = b + np.array([8.0, 6.0, -7.0])
        f = fit_modelling.samples(q, b, a, x, y)
        a[y[f["check"]], x[f["check"]]] = 9.0
        other = fit_modelling.samples(q, b, a, x, y)
        left = fit_modelling.solve([f, f], iterations=5)
        right = fit_modelling.solve([other, f], iterations=5)
        np.testing.assert_array_equal(left, right)
        self.assertGreater(abs(left).max(), 0.02)

    def test_all_material_derivatives(self):
        chart = np.array(
            [
                [0.0, 33.0, -7.0],
                [26.0, 6.0, 19.0],
                [0.0, -24.0, 31.0],
                [-34.0, -33.0, 1.0],
                [-29.0, -57.0, 12.0],
                [0.24, -63.0, 16.0],
                [0.0, -92.0, 2.0],
            ]
        )
        base = np.full((len(chart), 3), 0.5)
        knobs = list(pigment.LABELS)

        def display(lifts):
            return pigment.ink(base, pigment.densities(chart, 0.77, dict(zip(knobs, lifts))))

        h = np.linspace(-0.022, 0.023, len(knobs))
        c = display(1.0 + h * 0.0)
        expected = pigment_survey.derivatives(chart, 0.77, c)
        actual = (display(1.0 + h) - display(1.0 - h)) * 0.5
        np.testing.assert_allclose(np.einsum("i,ijk->jk", h, expected), actual, atol=2.0e-6)


class LoadedBrush(unittest.TestCase):
    def test_material_direction_returns_after_a_projection_and_its_inverse(self):
        rng = np.random.default_rng(743)
        edges = rng.normal(size=(147, 2, 2))
        uv = rng.normal(size=(147, 2, 2))
        d = rng.normal(size=(147, 2))
        moved = filbert.pull(d, edges, uv)
        np.testing.assert_allclose(filbert.pull(moved, uv, edges), d, atol=1e-10)
        np.testing.assert_allclose(filbert.pull(d, -edges, uv), moved)
        self.assertTrue(np.isfinite(filbert.pull(d, edges, 0 * uv)).all())
        np.testing.assert_array_equal(filbert.pull(d, edges, 0 * uv), 0.0)

    def test_field_sample_uses_same_band_at_a_lip_cut(self):
        # The two bands have the same slope. The large
        # arbitrary offset across the opening must not rotate a brush.
        y, x = np.indices((6, 5))
        chart = np.stack((x, y, 0.0 * x), axis=-1).reshape(-1, 3)
        screen = np.stack((x + y + 70 * (y >= 3), y + 67 * (y >= 3)), axis=-1).reshape(-1, 2)
        field = np.zeros((2, filbert.SIZE, 2))
        field[:, :, 0] = -1.0
        d = filbert.evaluate(chart, screen, 5, [2], 0.6, field).reshape(6, 5, 3)
        np.testing.assert_allclose(d[:, 1:-1, 0], 0.5)
        np.testing.assert_allclose(d[:, 1:-1, 1:], 1.0)
        self.assertTrue((np.linalg.norm(filbert.read(), axis=2) <= 1.00001).all())

    def test_correspondence_is_bounded_and_never_wraps(self):
        rng = np.random.default_rng(454)
        mask = rng.random((25, 19)) > 0.972
        y, x = [v.ravel() for v in np.indices(mask.shape)]
        a, b, found = fit_outline.closest(mask, y, x, limit=5)
        i, j = np.where(mask)
        best = ((i - y[:, None]) ** 2 + (j - x[:, None]) ** 2).min(axis=1)
        np.testing.assert_array_equal(found, best <= 25)
        got = (a - y) ** 2 + (b - x) ** 2
        np.testing.assert_array_equal(best[found], got[found])
        self.assertTrue(mask[a[found], b[found]].all())
        self.assertFalse(fit_outline.closest(~np.ones_like(mask), y, x)[-1].any())

    def test_reverse_match_requires_a_lock_behind_the_stray(self):
        lace = np.zeros((18, 18), int)
        lace[4, 1] = 1
        lace[4, 4] = 2
        trace = lace > 0
        trace[4, 5] = True
        paper = np.full(trace.shape + (3,), 193)
        matches = fit_outline.correspond(lace, 0.1 * lace, 1, trace, paper, paper - 110)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0, 0], 1)
        np.testing.assert_allclose(matches[0, -2:], [4, 0])

    def test_recording_two_curve_families_keeps_their_parameters_separate(self):
        pins = fit_outline.GroomMap(pose(False), np.full(768 * 1024, np.inf))
        f = pins.pending(None, 9)
        g = pins.pending(None, 13)
        f.record_guide([12], np.linspace(0.0, 1.0, 9))
        g.record_guide([14], np.linspace(0.0, 1.0, 13))
        self.assertEqual(pins.shapes[1][2].item(), 12)
        self.assertEqual(pins.shapes[2][2].item(), 14)
        self.assertEqual(len(pins.shapes[1][-1]), 9)


class Hair(unittest.TestCase):
    def test_open_curls_keep_both_incoming_and_outgoing_strands(self):
        guides = list(fit_outline.guides(False))
        one, two, free = [name for name, _ in guides[:3]]
        before = np.zeros((1024, 768), dtype=int)
        after = before.copy()
        before[400, 691] = 1
        after[400, 691] = 2
        t = np.full_like(before, 0.5, dtype=float)
        delta = np.tile([0.25, 0.0, 0.0], (15, 1))
        proposal = {name: delta for name in (one, two, free)}
        prior = {one: delta * 0.1}
        protected = fit_outline.protect_openings(False, prior, proposal, (before, t), (after, t))
        self.assertEqual(set(protected), set(proposal))
        for name, fraction in ((one, 0.1), (two, 0.0)):
            np.testing.assert_allclose(protected[name][7], delta[7] * fraction, atol=1.0e-6)
            np.testing.assert_allclose(protected[name][-1], delta[-1], atol=1.0e-6)
        np.testing.assert_array_equal(protected[free], delta)

    def test_no_crimp_or_flat_spot_at_or_beyond_the_fitted_pose(self):
        def shape(axis):
            velocity = np.diff(axis, axis=0)
            size = np.linalg.norm(velocity, axis=1)
            unit = velocity / size[:, None]
            turns = np.arccos(np.clip((unit[:-1] * unit[1:]).sum(axis=1), -1.0, 1.0))
            return size, np.degrees(turns)

        for hat in (False, True):
            p = pose(hat)
            controls = dict(fit_outline.guides(hat))
            for name in combing.load(hat):

                def axis(p, name=name, hat=hat, controls=controls):
                    if name in waves.bind(hat):
                        return waves.Lock(name, p, millinery.under_hat).axis[:, 0]
                    # The hand-combed wisps have their own, thinner bundles.
                    t = np.linspace(0.0, 1.0, 149)
                    q = waves.catmull(t, controls[name])[:, :3]
                    return combing.apply(p, name, t, q)

                p.combing = 0.0
                root = axis(p)
                step, turn = shape(root)
                for amount in (1.0, 1.28):
                    p.combing = amount
                    q = axis(p)
                    size, angle = shape(q)
                    self.assertGreater(np.min(size / step), 0.8, name)
                    self.assertLess(np.max(angle - turn), 7.0, name)
                    self.assertLess(np.linalg.norm(q - root, axis=1).max(), 3.0 * amount, name)

    def test_projected_direction_is_unchanged_by_reversing_a_curve(self):
        line = np.array([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], [[0.0, 0.0], [1.0, -1.0], [2.0, -2.0]]])
        flow = fibre.encode(line, 1)
        np.testing.assert_allclose(fibre.encode(line[:, ::-1], 1)[:, ::-1], flow)
        np.testing.assert_allclose(fibre.decode(flow)[0, 0], [0.0, 1.0, 1.0, 1.0])
        # Orthogonal strokes at a crossing have full coverage and no
        # preferred direction. Off the groom, coverage is zero.
        mix = fibre.decode(flow.mean(axis=0, keepdims=True))
        np.testing.assert_allclose(mix[0, 0], [0.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(fibre.decode(flow * 0.0), 0.0)
        target = np.zeros((2, 3, 5))
        target[:, :, [0, 2, 4]] = [1.0, 1.0, 5.0]
        angle, report = fibre.assess(target, fibre.decode(flow))
        np.testing.assert_allclose(angle, 45.0)
        self.assertEqual(report["support"], 6)
        self.assertEqual(fibre.assess(target, mix.repeat(2, axis=0))[1]["support"], 0)

    def test_combing_is_a_smooth_head_local_curve_with_an_exact_bypass(self):
        t = np.linspace(0.0, 1.0, 401)
        b, db = fit_combing.operators(t, 13)
        np.testing.assert_allclose(b.sum(axis=1), 1.0)
        np.testing.assert_allclose(db.sum(axis=1), 0.0, atol=1.0e-12)
        np.testing.assert_allclose(b @ (np.arange(16) - 1) / 13, t, atol=1e-10)
        np.testing.assert_allclose(db @ (np.arange(16) - 1) / 13, 1.0)
        for hat in (False, True):
            p = pose(hat)
            guides = combing.load(hat)
            controls = dict(fit_outline.guides(hat))
            self.assertGreater(len(guides), 12)
            for name in guides:
                q = waves.catmull(t, controls[name])[:, :3]
                p.combing = 0.0
                np.testing.assert_array_equal(combing.apply(p, name, t, q), q)
                p.combing = 1.0
                full = combing.apply(p, name, t, q)
                p.combing = 0.5
                mid = combing.apply(p, name, t, q)
                self.assertLess(np.linalg.norm(full - q, axis=1).max(), 3.0)
                np.testing.assert_allclose(mid, (q + full) * 0.5, atol=1.0e-10)

    def test_light_bands_converge_along_their_surveyed_axes(self):
        for hat in [False, True]:
            spec = waves.WINDOWS[int(hat)]
            chart = waves.calibration(hat)
            for (x, y, *_), (center, along, across, strength) in zip(spec, waves.window(hat), strict=True):
                axis = waves.lift(chart, [(x, y, z, 1.0) for z in (-46.0, 0.0, 73.0)])[:, :3] - center
                np.testing.assert_allclose(axis @ along, 0.0, atol=1e-10)
                np.testing.assert_allclose(axis @ across, 0.0, atol=1e-10)
                self.assertGreater(strength, 0.0)

    def test_light_across_locks_is_head_local_and_excludes_held_samples(self):
        # Trilinear interpolation must reproduce every affine RGB field.
        lattice = np.array(list(np.ndindex(5, 4, 6)), dtype=np.int32) - 2
        matrix = np.array([[0.04, -0.02, 0.03], [0.02, 0.083, 0.065], [-0.11, 0.012, 0.084]])
        field = hairshade.bake(lattice, lattice @ matrix)
        rng = np.random.default_rng(410)
        q = rng.uniform(-1.98, 0.97, (17, 8, 3)) * hairshade.PITCH
        np.testing.assert_allclose(hairshade.sample(field, q), (q / hairshade.PITCH) @ matrix, atol=2.0e-12)
        np.testing.assert_array_equal(
            hairshade.sample(field, np.array([[500.0, 0.2, 0.3]])), np.zeros((1, 3))
        )
        positions = q.reshape(-1, 3)
        desired = positions @ matrix / hairshade.PITCH
        coords, sites, weights, forward, adjoint = fit_hairshade.system(positions)
        self.assertEqual(sites.shape, (len(positions), 8))
        np.testing.assert_allclose(weights.sum(axis=1), 1.0)
        np.testing.assert_allclose(forward(coords @ matrix), desired, atol=1.0e-10)
        self.assertAlmostEqual(
            float(np.sum(desired**2)), float(np.sum((coords @ matrix) * adjoint(desired)))
        )
        confidence = np.ones(len(positions))
        confidence[::5] = 0.0
        keys, gains = fit_hairshade.estimate(positions, confidence, desired)
        self.assertTrue(np.any(gains != 0.0))
        desired[::5] = np.nan
        positions[::5] = np.inf
        same, again = fit_hairshade.estimate(positions, confidence, desired)
        np.testing.assert_array_equal(keys, same)
        np.testing.assert_array_equal(gains, again)

    def test_stops_reproduce_a_linear_gradient_and_holdouts_do_not_affect_fit(self):
        t = np.linspace(0.0, 1.0, 351)
        gradient = np.array([0.11, 0.15, -0.07])
        field = np.linspace(np.zeros(3), gradient, streaks.STOPS)
        np.testing.assert_allclose(streaks.sample(field, t), t[:, None] * gradient, atol=1.0e-12)
        weight = np.ones(len(t))
        weight[::4] = 0.0
        target = t[:, None] * gradient
        first = fit_streaks.fit_guide(t, weight, target)
        target[::4] = 200.0
        np.testing.assert_allclose(first, fit_streaks.fit_guide(t, weight, target), atol=1.0e-12)
        self.assertTrue(np.isfinite(first).all())
        for turn in (False, True):
            labels = set(streaks.palette(turn))
            self.assertEqual(labels, {name for name, _, _ in strand_map.sources(turn)})
            p = pose(turn)
            p.streak = 0.0
            base = np.tile([0.5, 0.3, 0.2], (len(t), 1))
            np.testing.assert_array_equal(streaks.ink(p, "WingL", t, base), base)

    def test_studio_brackets_cover_each_live_channel(self):
        for turn in (False, True):
            p = vars(pose(turn))
            names = list(photometry.BINDINGS)
            shots = photometry.exposures(p)
            count = len(names)
            self.assertEqual(shots.shape, (2 * count + 2, count))
            np.testing.assert_allclose(shots[0], [p[k] for k in names])
            hi = shots[1 : count + 1] - shots[0]
            lo = shots[count + 1 : -1] - shots[0]
            for i in range(count):
                self.assertGreater(hi[i, i], lo[i, i])
                self.assertEqual(np.flatnonzero(hi[i] - lo[i]).tolist(), [i])
            self.assertTrue(np.isfinite(shots).all())
            self.assertGreater(np.count_nonzero(shots[-1] - shots[0]), 1)

    def test_guides_are_in_head_space(self):
        for turn in (False, True):
            p = pose(turn)
            # Project every knot from the calibration head back to the sheet.
            cal = waves.calibration(turn)
            for _, _, keys in strand_map.sources(turn):
                rest = waves.lift(cal, keys)
                knots, _ = waves.spacing(rest)
                path = waves.catmull(knots / knots[-1], rest)
                np.testing.assert_allclose(path, rest, atol=1.0e-9)
                projected, _ = sitting.project(sitting.place(path[:, :3], sitting.head(cal)), cal.lens)
                np.testing.assert_allclose(projected, np.asarray(keys)[:, :2], atol=1.0e-9)
            # Moving a camera after binding must not keep the guide in place.
            a = np.array([v["dressed_x_px"] for v in strand_map.guide_table(p)])
            p.yaw += 8.0
            b = np.array([v["dressed_x_px"] for v in strand_map.guide_table(p)])
            self.assertGreater(float(abs(b - a).max()), 10.0)


class Millinery(unittest.TestCase):
    @review
    def test_projection_of_blocked_hat_and_keeper(self):
        p = pose()
        frame = rays.SurfaceMap(p.lens)

        class Sample:
            def grid(self, name, points, *args, wrap=False, **kw):
                faces = forms.quad_grid(points.shape[:2], wrap)
                tris = rays.triangles(faces.ravel(), np.full(len(faces), 4, np.int32))
                world = sitting.place(points.reshape(-1, 3), sitting.head(p))
                frame.mesh(name, world, tris)

            def lines(self, *args):
                pass

        millinery.fedora(Sample())
        data = frame.arrays()
        rows, q = felt_survey.report(data)
        self.assertEqual(q["visible"], q["stations"])
        self.assertLess(q["abs_mean_px"], 2.0)
        self.assertLessEqual(q["max_px"], 7)
        # The rear facing covers this wedge even with the hair removed.
        paths = data["paths"][data["object_id"]]
        for x, y in ((150, 321), (161, 302), (164, 292), (166, 289), (168, 286)):
            self.assertEqual(paths[y, x], "Underside", (x, y))
        # A missing edge is a missing observation. It must not become
        # a perfect match or a fabricated hit on a neighbouring face.
        keeper = next(i for i, name in enumerate(data["paths"]) if name == "Keeper")
        data["object_id"][data["object_id"] == keeper] = 0
        occluded, stats = felt_survey.report(data)
        self.assertEqual(len(rows), len(occluded))
        self.assertLess(stats["visible"], q["visible"])
        self.assertTrue(all(r["offset_px"] is None for r in occluded if r["profile"] == "Keeper"))
        # Hair can cover the far roll while leaving the near rim visible.
        data["object_id"][320, 384:] = 0
        data["object_id"][320, 25] = list(data["paths"]).index("TurnedEdge")
        occluded, _ = felt_survey.report(data)
        far = next(row for row in occluded if row["profile"] == "Far roll" and row["station"] == 320)
        self.assertIsNone(far["first_hit_edge"])


class Eyes(unittest.TestCase):
    @review
    def test_guide_fit_moves_only_upper_tips_and_respects_the_projector(self):
        from atelier import fit_lash_fan as fan
        from atelier import lash_fan

        stored = np.loadtxt(lash_fan.PATH, delimiter=",", skiprows=1)
        np.testing.assert_allclose(fan.fit(), stored, atol=5.1e-8, rtol=0)
        for i, p in enumerate(fan.rest()):
            world, rays = fan.trajectory(p)
            np.testing.assert_array_equal(world[0, :, 0], world[1, :, 0])
            errors = []
            for value in (0.0, 0.27, 1.0, 1.2):
                p.fan = value
                curves, widths = fan.upper(p)
                self.assertTrue(np.all(widths > 0))
                segment = np.diff(curves, axis=1)
                length = np.linalg.norm(segment, axis=-1)
                self.assertGreater(length.min(), 0.45)
                t = segment / length[..., None]
                self.assertGreater(np.sum(t[:, 1:] * t[:, :-1], axis=-1).min(), 0.92)
                measured = sitting.project(fan.sweep_world(curves, p), p.lens)[0]
                np.testing.assert_allclose(fan.trace(rays, value), measured, atol=1.0e-6, rtol=0)
                errors.append(np.median(np.linalg.norm(measured[:, -1] - fan.GUIDES[i], axis=-1)))
            self.assertLess(errors[2], 0.96)
            self.assertLess(errors[2], 0.21 * errors[0])
        # Old studies and the courier do not require this palette.
        del p.fan
        self.assertEqual(sitting.expression(p).fan, 0.0)

    @review
    def test_brow_pins_are_the_actual_lead_hair_roots_across_expressions(self):
        class Groom:
            def lines(self, key, positions, width, material, pigment):
                self.roots = positions[-4:, 0]
                self.widths = width[-4:, 0]

        for turn in (False, True):
            for arch in (-0.88, 0.0, 0.79):
                p = pose(turn)
                p.arch = arch
                expr = sitting.expression(p)
                draw = Groom()
                face.eyebrows(draw, expr)
                world = sitting.place(face.jaw_offset(draw.roots, expr), sitting.head(p))
                np.testing.assert_allclose(world, registration.guides(p)[22:26], atol=1e-9)
                self.assertTrue(np.all(draw.widths > 0.0))

    def test_inverse_cornea_fit_reproduces_control_polygons(self):
        for i, trace in enumerate(ocular_survey.TRACES):
            result = ocular_survey.fit_rims(i % 2 * 2 - 1, pose(i // 2), trace)
            np.testing.assert_allclose(result, face.RIMS[i // 2, i % 2], atol=0.00006)
            j, k, windows = ocular_survey.zones(i)
            self.assertGreaterEqual(j.min(), 0)
            self.assertLess(k.max(), sitting.WIDTH)
            self.assertTrue(np.array_equal(windows["opening"], windows["centre"] | windows["wings"]))
            self.assertFalse(np.any(windows["centre"] & windows["wings"]))

    @review
    def test_eye_rims_close_onto_the_cap_without_crossing(self):
        class Sample:
            def __init__(self):
                self.shapes = {}

            def grid(self, key, q, *args, **kwargs):
                self.shapes[key] = q

        for turn in (False, True):
            expr = sitting.expression(pose(turn))
            for blink in (0.0, 0.98, 1.0):
                d = Sample()
                face.eyes(d, replace(expr, blink=blink), 0.46)
                for side in ("Left", "Right"):
                    eye = d.shapes[side + "Eye"]
                    lo = d.shapes[side + "Waterline"]
                    hi = d.shapes[side + "Lid"]
                    np.testing.assert_allclose(lo[0], eye[0], atol=1.0e-8)
                    np.testing.assert_allclose(hi[0], eye[-1], atol=1.0e-8)
                    self.assertTrue((lo[..., 1] <= hi[..., 1] + 1.0e-10).all())
                    self.assertGreater(np.diff(lo[..., 2], axis=0).min(), 0.0)
                    self.assertGreater(np.diff(hi[..., 2], axis=0).min(), 0.0)
                    if blink == 1.0:
                        np.testing.assert_allclose(lo, hi, atol=1.0e-8)


class Probe(unittest.TestCase):
    def test_eye_pigment_uses_its_own_side_of_the_jacobian(self):
        from probe_portrait import pupil_response

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "Jacobian.csv").write_text(
                "id,name,control,unit,dx_per_unit,dy_per_unit\n"
                "1,Left pupil,gaze,deg,0.60,-0.03\n"
                "2,Right pupil,gaze,deg,0.44,0.07\n"
                "1,Left pupil,roll,deg,0.1,0.13\n",
                encoding="utf-8-sig",
            )
            out = pupil_response(path, "/World/Face/LeftEye", {"gaze": 0.5, "roll": -1})
            np.testing.assert_allclose(out["center_move_px"], [0.2, -0.145])
            self.assertIsNone(pupil_response(path, "/World/Face/RightLid", {}))

    def test_guide_signature_and_terminal_span(self):
        from probe_portrait import read_guide

        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "Hair.csv"
            for encoding in ("utf-8", "utf-8-sig"):
                file.write_text(
                    "id,guide,source,t\n1,A,waves,0\n1,A,waves,0.32\n1,A,waves,1\n", encoding=encoding
                )
                self.assertEqual(read_guide(file, 1, 0.0)["span"], [0, 1])
                self.assertEqual(read_guide(file, 1, 1.0)["span"], [1, 2])
                with self.assertRaisesRegex(ValueError, "Incomplete hair guide"):
                    read_guide(file, 3, 0.0)


class Jaw(unittest.TestCase):
    def test_foreground_strand_does_not_conceal_an_aperture_defect(self):
        def scene(path, z):
            return {
                "paths": np.array(["Paper", path]),
                "object_id": np.array([[1, 0]]),
                "depth_mm": np.array([[z, 0.0]]),
            }

        masks = {"L_eye": np.array([[True, False]])}
        first = scene("/World/Hair/Strand", 942.0)
        result, covered = oral_survey.aperture_hits(
            first, masks, lambda: scene("/World/Face/LeftEye", 948.0)
        )
        self.assertEqual(result["L_eye"], {"LeftEye": 1})
        self.assertEqual(covered[0]["foreground"], "/World/Hair/Strand")
        self.assertEqual(covered[0]["far_mm"] - covered[0]["near_mm"], 6.0)
        self.assertEqual(first["paths"][1], "/World/Hair/Strand")
        for bad in (
            scene("/World/Face/LeftEye", 912.0),
            scene("/World/Face/RightEye", 945.0),
            scene("/World/Neck", 1005.0),
        ):
            with self.assertRaises(ValueError):
                oral_survey.aperture_hits(first, masks, lambda bad=bad: bad)
        with self.assertRaises(ValueError):
            oral_survey.aperture_hits(first, masks)

    @review
    def test_aperture_ownership(self):
        openings = dict(oral_survey.apertures(pose()))
        self.assertEqual(len(openings), 5)
        self.assertGreater(int(openings["mouth"].sum()), 4000)
        oral_survey.validate_portals({"mouth": {"Tongue": 479, "LTooth0": 424}})
        for hole, bad in [("mouth", "Neck"), ("L_nostril", "Brushwork"), ("R_eye", "Paper")]:
            with self.assertRaisesRegex(ValueError, hole):
                oral_survey.validate_portals({hole: {bad: 1}})

    @review
    def test_oral_vault_clear_of_neck(self):
        for p in (pose(False), pose(True)):
            e = sitting.expression(p)
            vault = face.jaw_offset(face.oral_lining(e)[0], e)
            wall = occlusion.grid_triangles(vault, True, True)
            self.assertIsNone(occlusion.contacts(articulation.throat(p), wall, 0.25))

    def test_grouped_candidates_match_exhaustive_search_including_tails(self):
        rng = np.random.default_rng(44)
        a, b = rng.random((267, 3)), rng.random((291, 3))
        b[-1] = a[-1] + 0.125
        expected = np.argwhere((abs(a[:, None] - b) <= 0.125).all(2))
        actual = np.vstack([np.column_stack(p) for p in occlusion.pairs(a, a, b, b, 0.125)])
        np.testing.assert_array_equal(actual[np.lexsort(actual.T[::-1])], expected)

    @review
    def test_closure_and_fixed_lining_topology(self):
        shapes = set()
        for smile in (0.0, 0.125, 0.5, 0.93, 1.0):
            e = replace(sitting.expression(pose()), smile=smile)
            lo, hi, *_ = face.mouth(np.linspace(-48, 48, 212), e)
            self.assertTrue(np.all(hi >= lo - 1.0e-6))
            if not smile:
                np.testing.assert_allclose(hi, lo, atol=1.0e-6)
            else:
                self.assertGreater(np.max(hi - lo), smile * 9.0)
            lining, _ = face.oral_lining(e)
            self.assertTrue(np.isfinite(lining).all())
            shapes.add(lining.shape)
        self.assertEqual(len(shapes), 1)

    @review
    def test_occlusal_bound_and_ordered_arcades(self):
        # Check an interior edge/edge crossing with no vertex below a
        # vertex of the opposing triangle, then the actual closed rig.
        a = np.array([[[-1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 2.0, 0.2]]])
        b = np.array([[[0.0, 0.0, -2.0], [0.0, 0.0, 2.0], [0.2, 0.0, 0.0]]])
        self.assertAlmostEqual(float(bite.gap_on_pairs(a, b)[0]), 1.0)
        self.assertIsNone(occlusion.contacts(a, b, 0.001))
        self.assertIsNotNone(occlusion.contacts(a, b + [0.0, 1.0, 0.0], 0.001))
        e = sitting.expression(pose(False))
        cast = occlusion.Cast(e)
        self.assertEqual((len(cast.upper), len(cast.lower)), (14, 14))
        self.assertGreater(occlusion.adjacent(cast, e), 0.0)
        self.assertGreater(occlusion.closest(cast)[0], 0.25)

    @review
    def test_bite_stop_translates_the_rigid_jaw(self):
        e = sitting.expression(pose(False))
        self.assertEqual(dentition.release(e), 0.0)
        tight = replace(e, overjet=2.0)
        delta = dentition.release(tight)
        self.assertGreater(delta, 0.8)
        gap, _ = occlusion.closest(occlusion.Cast(tight))
        self.assertAlmostEqual(gap, dentition.MIN_GAP, places=9)
        q = np.array([[0.0, -93.0, 6.0], [0.0, 40.0, 0.1]])
        d = face.jaw_offset(q, tight) - face.jaw_offset(q, e)
        np.testing.assert_allclose(d[:, 1], [-delta, 0.0], atol=1.0e-9)

    @review
    def test_basal_motion_reaches_cheek_and_chin_without_shifting_cranium(self):
        e = sitting.expression(pose())
        q = np.array([[0.0, -102.0, 1.0], [-43.0, -48.0, -11.0], [29.0, 26.0, 0.0], [42.0, -24.0, -66.0]])
        # A backward change of both arches reaches the jaw. The chin
        # responds more strongly than the cheek. Hinge and brow stay put.
        move = face.jaw_offset(q, replace(e, maxilla=e.maxilla - 1.3)) - face.jaw_offset(q, e)
        self.assertLess(move[0, 2], -1.0)
        self.assertLess(move[1, 2], -0.28)
        self.assertGreater(move[1, 2], move[0, 2])
        np.testing.assert_allclose(move[2:], 0.0, atol=1.0e-10)
        retract = face.jaw_offset(q, replace(e, overjet=4.26)) - face.jaw_offset(q, e)
        self.assertLess(retract[0, 2], -0.89)
        self.assertGreater(retract[1, 2], -0.048)
        delta = dentition.transfer(q, replace(e, bite=0.88))
        self.assertGreater(delta[0, 1], 0.57)
        self.assertGreater(delta[1, 1], 0.29)

    def test_sections_weld_seams_and_require_closed_teeth(self):
        # Pyramid with a vertex and base edge through the section plane.
        q = np.array(
            [[-1.0, -1.0, 0.0], [0.0, -2.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 0.0], [0.0, -1.0, 1.0]]
        )
        indices = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [0, 3, 1], [1, 3, 2]])
        lines = list(planes.cut(q[indices], 0.0, closed=True))
        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0]), 4)
        np.testing.assert_array_equal(lines[0][-1], lines[0][0])
        with self.assertRaises(ValueError):
            list(planes.cut(q[indices[:-1]], 0.0, closed=True))

    @review
    def test_full_arch_sweep_visits_all_crowns(self):
        cast = occlusion.Cast(sitting.expression(pose()))
        picked = set()
        for name, triangles in (cast.upper | cast.lower).items():
            for x, loops in planes.sweep(triangles, closed=True):
                self.assertGreaterEqual(x, triangles[:, :, 0].min())
                self.assertLessEqual(x, triangles[:, :, 0].max())
                for path in loops:
                    self.assertGreaterEqual(len(path), 4)
                    self.assertEqual(path[0], path[-1])
                picked.add(name)
        self.assertEqual(len(picked), 28)
        self.assertEqual(set(planes.plan(cast)), picked)

    def test_low_lid_order_including_full_blink(self):
        x = np.linspace(-48.0, 48.0, 1093)
        for p in [pose(False), pose(True)]:
            for lid in [-1.5, 1.5]:
                for blink in (0.0, 0.63, 1.0):
                    e = replace(sitting.expression(p), lid=lid, blink=blink)
                    lo, hi = face.eyelid(x, e)
                    self.assertTrue((lo <= hi + 1.0e-8).all())
                    if blink == 1.0:
                        np.testing.assert_allclose(lo, hi, atol=1.0e-10)

    @review
    def test_forehead_and_chin_are_smooth_at_the_midline(self):
        y, x = np.meshgrid(
            [-101.0, -97.0, -92.0, -85.0, -59.0, 3.0, 16.0, 24.0, 37.0], [-0.01, 0.0, 0.01], indexing="ij"
        )
        for t in [0, 1]:
            e = sitting.expression(pose(t))
            z = face.anatomy(x, y, e)[0]
            q = face.jaw_offset(np.stack([x, y, z], axis=2), e)
            slopes = np.diff(q, axis=1) / 0.01
            self.assertLess(np.max(abs(slopes[:, 0] - slopes[:, 1])), 0.018)

    @review
    def test_anterior_relief_preserves_the_back_of_the_skull(self):
        e = sitting.expression(pose())
        y, x = np.mgrid[-50.0:-23.0:1.0, -26.0:26.0:1.0]
        for front in (False, True):
            side = np.full_like(x, front, dtype=bool)
            raw = face.anatomy(x, y, e, side, raw=True)[0]
            fair = face.anatomy(x, y, e, side)[0]
            if front:
                self.assertLess(abs(np.diff(fair, 2, axis=1)).max(), abs(np.diff(raw, 2, axis=1)).max())
                self.assertLess(np.max(abs(np.diff(fair, axis=1))), 3.6)
            else:
                np.testing.assert_array_equal(raw, fair)

    def test_dental_field_matches_every_stamp_including_half_cell_ties(self):
        rng = np.random.default_rng(39)
        cloud = rng.uniform((-16.0, -80.0, -16.0), (18.0, -64.0, 20.0), (640, 3))
        # A whole cluster in one cell, two half-cell ties and two border stamps.
        cloud[150:260, :2] = [-1.5, -69.0] + rng.uniform(-0.245, 0.245, (110, 2))
        cloud[:4, :2] = [[0.25, -70.25], [-0.25, -70.75], [-36.5, -89.5], [36.5, -40.5]]
        wanted = np.full((113, 161), -37.0)
        for x, y, z in cloud:
            i, j = np.rint([2 * x, 2 * y]).astype(int) + [80, 186]
            cols = i + np.arange(-7, 8)
            rows = j + np.arange(-7, 8)[:, None]
            layer = z - 0.164 * (cols - 80.0 - 2 * x) ** 2 - 0.164 * (rows - 186.0 - 2 * y) ** 2
            wanted[rows, cols] = np.maximum(wanted[rows, cols], layer)
        np.testing.assert_array_equal(face.arch_field(cloud), wanted)
        with self.assertRaisesRegex(ValueError, "outside"):
            face.arch_field(np.array([[38.0, -68.0, 1.0]]))

    def test_cast_retains_only_the_unposed_fit(self):
        e = sitting.expression(pose())
        first = replace(e, smile=0.0)
        # A fitting tool can cut the mesh and dye it for one actor.
        for part in (dentition.gum, lambda expr, lower: dentition.tooth(48, expr, lower, 0, 1)):
            original = part(first, False)
            expected = tuple(field.copy() for field in original)
            for field in original:
                field.fill(0)
            for field, ref in zip(part(e, False), expected, strict=True):
                np.testing.assert_array_equal(field, ref)
            self.assertGreater(np.max(abs(part(e, True)[0] - part(first, True)[0])), 1)
            wider = part(replace(e, arcspan=e.arcspan + 0.93), False)
            self.assertGreater(np.max(abs(wider[0] - expected[0])), 0.1)
        # The optional per-crown fit is independent of the shared jaw controls.
        plain = dentition.tooth(48, e, False, 0, 1)[0]
        trimmed = dentition.tooth(48, e, False, 0, 1, np.array([1.0, 0, 0, 0]))[0]
        self.assertGreater(np.max(abs(plain - trimmed)), 0.1)

    def test_mandible_is_rigid_and_chin_follows(self):
        e = sitting.expression(pose())
        a = np.array([[4.0, -66.0, 5.0], [-12.0, -71.0, -9.0], [17.0, -62.0, -22.0]])
        b = dentition.pose(a, e)
        np.testing.assert_allclose(np.linalg.norm(a - a[:1], axis=1), np.linalg.norm(b - b[:1], axis=1))
        q = np.array([[0.0, -92.0, 8.0], [0.0, 38.0, 9.0]])
        delta = face.jaw_offset(q, replace(e, hinge=5.0)) - face.jaw_offset(q, e)
        self.assertLess(delta[0, 1], -0.75)
        np.testing.assert_allclose(delta[1], 0.0, atol=1.0e-8)
        for lower in [False, True]:
            p1 = dentition.along(0.43, -65.0, 0.0, e, lower)
            p2 = dentition.along(0.43, -65.0, 0.0, replace(e, hinge=5.0), lower)
            if lower:
                self.assertLess(p2[1] - p1[1], -0.66)
            else:
                np.testing.assert_array_equal(p1, p2)


class Tailoring(unittest.TestCase):
    def test_wardrobe_light_follows_the_correct_joint_and_excludes_test_squares(self):
        q = np.array([[-89.7, 25.0, 1.0], [56.0, -130.0, 58.0]])
        for turn in (False, True):
            p = pose(turn)
            missing = set() if turn else {"Felt", "Ribbon"}
            self.assertEqual(set(clothshade.palette(turn)), set(clothshade.MEDIA) - missing)
            for name in clothshade.MEDIA:
                joint = sitting.head if name in ("Felt", "Ribbon") else sitting.costume
                world = sitting.place(q, joint(p))
                np.testing.assert_allclose(clothshade.local(world, p, name), q, atol=1e-10)
        base = np.full((64, 64, 3), 52, dtype=np.uint8)
        target = base + 1
        y, x = np.where(base[..., 0] > 0)
        test = (x // 9 + 3 * (y // 9)) % 5 == 2
        target[y[test], x[test]] = 232
        for name in clothshade.MEDIA:
            w, g = fit_clothshade.observations(target, base, x, y, name)
            self.assertFalse(w[test].any())
            self.assertGreater(w[~test].sum(), 1.0)
            self.assertTrue(np.isfinite(g).all())

    @review
    def test_knot_does_not_turn_inside_out_as_the_shoulder_turns(self):
        # The rolled edge used to pinch at 62% through the change of pose.
        # Include the last column where the wrapped silk meets itself.
        u = np.linspace(-np.pi, np.pi, 248)[None, :]
        v = np.linspace(0.0, 1.0, 345)[:, None]
        for turn in (0.0, 0.33, 0.55, 0.60, 0.61, 0.62, 0.64, 0.82, 1.0):
            q = tailoring.knot(u, v, 0.0, 0.0, 3.19998 + turn * (24.52631 - 3.19998))
            np.testing.assert_allclose(q[:, 0], q[:, -1], atol=1.0e-10, rtol=0)
            a, b, c, d = q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]
            for l, r in [
                (np.cross(b - a, d - a), np.cross(d - c, b - c)),
                (np.cross(c - b, a - b), np.cross(a - d, c - d)),
            ]:
                scale = np.linalg.norm(l, axis=-1) * np.linalg.norm(r, axis=-1)
                self.assertGreater(scale.min(), 1.0e-10)
                self.assertGreater(np.min(np.sum(l * r, axis=-1) / scale), 0.95)

    def test_tie_motif_never_pinches_or_reverses(self):
        x, y = np.meshgrid(np.linspace(-1.0, 1.0, 121), np.linspace(0.0, 1.0, 241))
        for part in tailoring.RESIST:
            for pull in (0.0, 0.5, 1.0):
                u, v, _, _ = tailoring.silk_chart(part, x, y, pull)
                du = np.gradient(u, axis=1) * 60
                dv = np.gradient(v, axis=0) * 240
                jac = du * dv - np.gradient(u, axis=0) * np.gradient(v, axis=1) * 60 * 240
                self.assertGreater(np.min(dv), 0.24, (part, pull))
                self.assertGreater(np.min(jac), 0.15, (part, pull))

    @staticmethod
    def drape(p):
        pieces = {}

        class Sample:
            def grid(self, name, q, *args, wrap=False, flip=False, **kwargs):
                pieces[name] = q, wrap, flip

            def lines(self, *args):
                pass

        tailoring.costume(Sample(), p.tie, p.drop, p.lapel, p.opening, p.lift, p.slope, p.shoulder)
        return pieces

    @review
    def test_collar_and_return_share_both_seams_and_keep_their_grain(self):
        # A partial turn is critical. The facing can briefly double
        # back against the chest even with both endpoints well formed.
        front, turn = pose(False), pose(True)

        class Cloth:
            def __init__(self):
                self.panels = {}

            def grid(self, name, q, *args, **kwargs):
                self.panels[name] = q

            def lines(self, *args):
                pass

        for amount in (0.0, 0.35, 0.375, 0.4, 0.73, 1.0):
            sample = Cloth()
            cut = [
                getattr(front, key) * (1.0 - amount) + getattr(turn, key) * amount
                for key in ("lapel", "opening", "lift")
            ]
            tailoring.collar(sample, *cut)
            for side in ("Left", "Right"):
                wing, back, hem = [sample.panels[k + side] for k in ("Wing", "Turnback", "Underfold")]
                np.testing.assert_allclose(wing[:, 0], back[:, 0], atol=1e-10, rtol=0)
                np.testing.assert_allclose(wing[-1], hem[0], atol=1e-10, rtol=0)
                for patch in (wing, back, hem):
                    # The diagonal chosen by the renderer must not
                    # decide whether a quad turns inside out.
                    a, b = patch[:-1, :-1], patch[:-1, 1:]
                    c, d = patch[1:, 1:], patch[1:, :-1]
                    for quad in ((a, b, c, d), (b, c, d, a)):
                        r, s, t, u = quad
                        n, m = np.cross(s - r, u - r), np.cross(u - t, s - t)
                        length = np.linalg.norm(n, axis=-1) * np.linalg.norm(m, axis=-1)
                        self.assertGreater(float(length.min()), 1e-9, (amount, side))
                        self.assertGreater(float(((n * m).sum(-1) / length).min()), 0.2, (amount, side))

    @review
    def test_shoulder_placket_and_bands_have_no_reversed_screen_patches(self):
        for turn in (False, True):
            p = pose(turn)
            pieces = self.drape(p)
            for name in (
                "ShirtSleeve",
                "WaistcoatLeft",
                "WaistcoatRight",
                "PlacketLeft",
                "PlacketRight",
                "UnderfoldRight",
                "BandL",
                "BandR",
                "Blade",
            ):
                points, _, flip = pieces[name]
                uv = sitting.project(sitting.place(points, sitting.costume(p)), p.lens)[0]
                valid = (uv[..., 0] > 0) & (uv[..., 0] < 768) & (uv[..., 1] < 1024)
                area = rays.cross(np.gradient(uv, axis=1), np.gradient(uv, axis=0))
                signed = area if flip else -area
                self.assertGreater(float(signed[valid].min()), 0.0, (turn, name))
                # A central difference can miss a locally reversed corner
                # even with all the sample centres facing the same way.
                du, dv = np.diff(uv, axis=1), np.diff(uv, axis=0)
                on_screen = valid[:-1, :-1] | valid[:-1, 1:] | valid[1:, :-1] | valid[1:, 1:]
                for along in (du[:-1], du[1:]):
                    for across in (dv[:, :-1], dv[:, 1:]):
                        area = rays.cross(along, across) * (1 if flip else -1)
                        self.assertGreater(float(area[on_screen].min()), 0.0, (turn, name))

    @review
    def test_cloth_layer_order_and_hidden_silk_ends(self):
        # Project the actual folded panels, using the same triangle order
        # as the USD author. This samples the two sittings at pixel centres.
        # The neckband may turn under the placket behind the collar or knot.
        for turn in (False, True):
            p = pose(turn)
            panels = self.drape(p)
            transform = sitting.costume(p)
            cache = {}

            def depth(name, cache=cache, panels=panels, transform=transform, p=p):
                if name not in cache:
                    grid, wrap, flip = panels[name]
                    world = sitting.place(grid.reshape((-1, 3)), transform)
                    quad = forms.quad_grid(grid.shape[:2], wrap)
                    if flip:
                        quad = quad[:, ::-1]
                    tri = rays.triangles(quad.ravel(), np.full(len(quad), 4, dtype=np.int32))
                    frame = rays.SurfaceMap(p.lens)
                    frame.mesh(name, world, tri)
                    cache[name] = frame.depth.reshape(sitting.HEIGHT, sitting.WIDTH)
                return cache[name]

            def check(near, far, covers=(), turn=turn, depth=depth):
                a, b = depth(near), depth(far)
                m = np.isfinite(a) & np.isfinite(b)
                for other in covers:
                    m &= depth(other) > np.minimum(a, b)
                where = turn, near, far
                self.assertTrue(m.any(), where)
                self.assertGreater(float((b[m] - a[m]).min()), 0.0, where)

            for side in ("Left", "Right"):
                coat = "Waistcoat" + side
                wing = "Wing" + side
                lining = "Underfold" + side
                check(wing, coat)
                check(lining, coat)
                check(coat, "Shirt" + side)
                check(coat, "Facing" + side)
                check("Blade", "Facing" + side)
                check("Band" + side[0], "Placket" + side, ("Knot", wing, lining))

            check("WingRight", "BandR")
            check("UnderfoldRight", "BandR")
            if turn:
                check("BandL", "UnderfoldLeft", ("WingLeft", "Knot", "TurnbackLeft"))
            else:
                check("UnderfoldLeft", "BandL")

            for name in ("BandL", "BandR", "Blade"):
                check("Knot", name)
                boundary = panels[name][0][0 if name == "Blade" else -1]
                uv, d = sitting.project(sitting.place(boundary, transform), p.lens)
                x, y = np.floor(uv).astype(int).T
                self.assertTrue(np.all(depth("Knot")[y, x] < d), (turn, name))


if __name__ == "__main__":
    unittest.main()
