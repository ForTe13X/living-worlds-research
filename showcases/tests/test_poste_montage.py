# SPDX-License-Identifier: MIT
"""The integrated cut must retain native framing, clocks and audio."""

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from showcases import houdini_master
from showcases.tests import review

# isort: split
from atelier import garden_cast, matinee, mise, montage, muse_performance, take


def programme():
    return [
        {
            "study": key,
            "stem": take.FILMS[key][0],
            "count": take.FILMS[key][1],
            "width": width,
            "height": height,
            "camera": lens,
        }
        for key, (width, height), lens in zip(
            montage.ORDER,
            [(2400, 1440), (2220, 1200), (2220, 1200)],
            ["/Cameras/Garden", "/Cameras/Passage", "/Cameras/Passage"],
            strict=True,
        )
    ]


class Tour(unittest.TestCase):
    def test_repeated_studio_inserts_keep_the_location_clock(self):
        import wave

        from atelier import muse_tour

        from showcases import muse_cut

        audio = {}
        for key, (_, study, _) in muse_cut.REELS.items():
            sound = np.zeros((take.SHOOTS[study][1] * 2000, 2), dtype="<i2")
            if key == "passante":
                sound[60 * 2000, 0] = 12000
            if key == "miroir":
                sound[53 * 2000, 1] = 7000
            audio[key] = sound.tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = muse_tour.mix(folder, audio, None)
            self.assertEqual(result["pairs"], 33 * 48000)
            with wave.open(str(folder / "Foley.wav"), "rb") as f:
                track = np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, 2)
            np.testing.assert_array_equal(np.flatnonzero(track[:, 0]), [(336 + 60) * 2000])
            np.testing.assert_array_equal(np.flatnonzero(track[:, 1]), [(480 + 53) * 2000])
            audio["bleue"] = audio["bleue"][:-4]
            with self.assertRaisesRegex(ValueError, "production sound"):
                muse_tour.mix(folder, audio, None)

    def test_printer_changes_only_at_cut_points_and_keeps_the_paper_across_the_walk(self):
        from atelier import emulsion

        from showcases import muse_cut

        for film in (muse_cut.TOUR, muse_cut.FIL):
            shots = list(muse_cut.plan(film))
            trims, stocks = emulsion.timing(shots)
            for track in (trims, stocks):
                self.assertEqual([f for f, _ in track], [shot["first"] for shot in shots])
            self.assertTrue(all(-0.5 <= t <= 0.5 for _, t in trims))
            self.assertTrue(all(0 <= s <= 1 for _, s in stocks))
            if film is muse_cut.FIL:
                self.assertEqual(len({s for _, s in stocks}), 1)
                self.assertGreater(stocks[0][1], 0)
                self.assertLess(trims[0][1], 0)
                self.assertGreater(trims[1][1], 0)
                self.assertGreater(trims[2][1], 0)

    def test_three_sets_share_one_right_heel_and_keep_their_own_stereo_positions(self):
        from atelier import fil_sound

        from showcases import muse_cut

        shots = list(muse_cut.plan(muse_cut.FIL))
        self.assertEqual([(s["first"], s["last"]) for s in shots], [(1, 115), (116, 233), (234, 360)])
        self.assertEqual(houdini_master.CUTS["fil"], ("Le-Fil-Rouge", 360))
        rows = {}
        for key, pan in zip(("verriere", "papillon", "relais"), (-0.31, 0.15, 0.23), strict=True):
            steps = [
                {"frame": f, "time_s": (f - 1) / 24, "side": "RL"[i % 2], "pan": pan}
                for i, f in enumerate((31, 46, 61, 76, 90, 105, 120, 139))
            ]
            rows[key] = {"count": 144, "sound": {"landings": steps}}
        events = fil_sound.footsteps(shots, rows)
        self.assertEqual("".join(e["side"] for e in events), "RL" * 11)
        self.assertEqual([e["frame"] for e in events[5:8]], [105, 120, 135])
        self.assertEqual([e["pan"] for e in events[5:8]], [-0.31, 0.15, 0.15])
        self.assertEqual([e["frame"] for e in events[13:16]], [228, 247, 262])
        self.assertTrue(all(round(e["time_s"] * 48000) == (e["frame"] - 1) * 2000 for e in events))
        self.assertEqual(rows["papillon"]["sound"]["landings"][0]["frame"], 31)
        # Moving the edit to expose both right heel contacts is an audible defect.
        shots[0]["last"] = 120
        with self.assertRaisesRegex(ValueError, "doubled"):
            fil_sound.footsteps(shots, rows)

    def test_paper_follows_the_fold_and_stays_quiet_on_the_moving_hand(self):
        from atelier import fil_sound

        shot = {"first": 116, "last": 125, "source": 1}
        sheet = {"names": ["Paper keel", "Left wing", "Right wing"], "size": [320, 160]}
        sheet["frames"] = [
            {"world": [f, 0, 0, f, 1, 0, f, -1, 0], "marks": [60, 90, 2] * 3} for f in range(10)
        ]
        self.assertFalse(np.any(fil_sound.paper(sheet, shot)))
        sheet["frames"][4]["world"][5] = 0.04
        wings = fil_sound.paper(sheet, shot)
        self.assertEqual(wings.shape, (20000, 2))
        self.assertGreater(wings[:, 0].std(), wings[:, 1].std())
        self.assertGreater(wings[:, 1].std(), 1.0e-4)
        self.assertFalse(np.any(wings[-4000:]))


class GardenPlayers(unittest.TestCase):
    def test_dolly_leaves_the_bench_focus_pull_and_wipe_intact(self):
        p = mise.direction()
        for t in (1, 48.17, 110, 122.25, 132.84, 133.17, 145, 166):
            for a, b in zip(matinee.tailoring(t, p), matinee.photograph(t, p), strict=True):
                np.testing.assert_allclose(a, b, atol=1e-12)
        for t in (49, 216):
            start, _, mm, distance, fstop = matinee.photograph(t, p)
            end, _, lens, focus, stop = matinee.tailoring(t, p)
            self.assertGreater(end[2] - start[2], 0.32)
            self.assertAlmostEqual(focus - distance, end[2] - start[2])
            self.assertEqual(lens, mm)
            self.assertLess(stop, fstop)

    def test_card_convergence_and_release_are_shared_by_skin_and_pupils(self):
        p = mise.direction()
        names = muse_performance.CHANNELS + muse_performance.GLANCE
        for frame, tracking in [(55, False), (112.25, True), (141, True), (179, False)]:
            hat = frame >= mise.WIPE
            face, eyes = garden_cast.expression(frame, hat, p)
            self.assertEqual(len(face), len(muse_performance.CONTROLS))
            values = np.r_[face, 0.0, 0.0, eyes]
            self.assertEqual(len(values), len(names))
            pupils = [values[i] for _, _, i in muse_performance.pupil_channels(names)]
            left, right = eyes.reshape(2, -1)
            np.testing.assert_allclose(pupils, np.r_[left[:2], right[:2]])
            if tracking:
                self.assertGreater(right[0] - left[0], 0.1)
            else:
                np.testing.assert_array_equal(left, right)

    def test_portable_mask_keeps_the_measured_vertices_and_open_incision_edges(self):
        from atelier import garden_view

        cuts = np.array([0, 154, 271, 430, 663])
        layout = cuts[-1], 800, True, cuts
        step = garden_view.step_sizes("Mask", "Face")
        landmarks = garden_view.lattice(layout, step, False)[0]
        kept, faces, y, x = garden_view.lattice(layout, step, False, refine=True)
        np.testing.assert_array_equal(kept[np.searchsorted(kept, landmarks)], landmarks)
        self.assertLess(len(kept) + len(y), 65535)
        bands = np.searchsorted(cuts, y, side="right")
        self.assertFalse(np.ptp(bands[faces // len(x)], axis=1).any())
        for cut in cuts[1:-1]:
            self.assertTrue(set(range(cut - 14, cut + 14)).issubset(y))

    def test_silk_follows_gust_without_changing_smile_or_aim(self):
        p = mise.direction()
        moving, gaze = garden_cast.expression(179, True, p)
        p.gust = 0.0
        still, fixed = garden_cast.expression(179, True, p)
        self.assertGreater(moving[0], 0.98)
        self.assertNotEqual(moving[muse_performance.CONTROLS.index("Breeze")], 0.0)
        np.testing.assert_array_equal(moving[:-3], still[:-3])
        np.testing.assert_array_equal(still[-3:], 0.0)
        np.testing.assert_array_equal(gaze, fixed)


class Montage(unittest.TestCase):
    def test_projected_gate_keeps_the_card_centred_and_raises_the_portrait(self):
        sources = programme()
        size, shots = montage.plan(sources)
        self.assertEqual(size, (2160, 1200))
        self.assertEqual([(s["first"], s["last"]) for s in shots], [(1, 216), (217, 288), (289, 432)])
        self.assertEqual(shots[-1]["last"], houdini_master.CUTS["dame"][1])
        self.assertEqual(shots[0]["tops"], [[1, 48], [49, 24]])
        for s, t in zip(shots, sources, strict=True):
            width, height = s["scale"]
            self.assertLessEqual(width, t["width"])
            self.assertEqual(width * t["height"], height * t["width"])
            self.assertIn((width - size[0]) // 2, (0, 30))
        with self.assertRaisesRegex(ValueError, "bookmark"):
            montage.plan(sources[::-1])
        sources[1]["width"] += 1
        with self.assertRaisesRegex(ValueError, "aperture"):
            montage.plan(sources)

    def test_mirror_continues_at_the_next_exposure_without_slipping_a_sample(self):
        sources = programme()
        mirror = dict(sources[-1], study="miroir", stem="Le-Miroir", count=120)
        _, shots = montage.plan([*sources, mirror])
        self.assertEqual((shots[-1]["first"], shots[-1]["last"]), (433, 552))
        self.assertEqual(shots[-1]["last"], houdini_master.CUTS["reprise"][1])
        self.assertEqual(shots[-1]["tops"], [[433, 0]])
        with self.assertRaisesRegex(ValueError, "bookmark"):
            montage.plan([sources[0], mirror, *sources[1:]])

    def test_editable_shots_need_the_sealed_cast_and_scripts(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name).resolve()
            script = path / "source/atelier/__init__.py"
            script.parent.mkdir(parents=True)
            for asset in [path / "Reader.usdc", path / "Conjuror.usdc", script]:
                asset.write_bytes(b"original")
            inputs = take.sealed(path)
            take_info = {"study": "poste", "files": inputs.copy(), "inputs": inputs}
            montage.verify_live(path, take_info)
            # The rendered film is still playable in both cases, but its
            # working branch would now read a different performance.
            script.with_name("extra.py").write_bytes(b"extra")
            with self.assertRaisesRegex(ValueError, "working data"):
                montage.verify_live(path, take_info)
            script.with_name("extra.py").unlink()
            (path / "Conjuror.usdc").write_bytes(b"another take")
            with self.assertRaisesRegex(ValueError, "working data"):
                montage.verify_live(path, take_info)

    def test_room_tone_covers_only_the_fades_and_respects_the_sample_offset(self):
        track = np.zeros((600, 2))
        garden = np.arange(1800).reshape(900, 2)
        montage.carry(track, 300, garden, 202, 0.002, 0.003, (1, 1, 1))
        np.testing.assert_array_equal(track[300], garden[202])
        np.testing.assert_array_equal(track[:204], 0)
        np.testing.assert_array_equal(track[444:], 0)
        self.assertGreater(track[299, 0], 399)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            montage.carry(track, 300, garden, 890, 0.002, 0.003, (1, 1, 1))

    @review
    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is needed for a frame conform")
    def test_read_back_actual_frame_at_each_gate_change(self):
        _, shots = montage.plan(programme())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            source = path / "Take"
            (source / "frames").mkdir(parents=True)
            (path / "frames").mkdir()
            # Paint distinct RGB coordinates and a frame counter into a test chart.
            for shot, width, height, limit, tops in [
                (shots[0], 360, 216, 49, [[1, 8], [49, 4]]),
                (dict(shots[1], source=3), 370, 200, 1, [[217, 0]]),
            ]:
                y, x = np.indices((height, width))
                chart = np.zeros((height, width, 3), np.uint8)
                chart[:, :, 0] = x
                chart[:, :, 1] = y
                for i in range(1, limit + shot.get("source", 1)):
                    chart[:, :, 2] = i
                    Image.fromarray(chart).save(source / f"frames/shot.{i:04d}.png")
                shot.update(scale=[width, height], tops=tops, last=shot["first"] + limit - 1)
                montage.conform(source, path, shot, (360, 200))
            for frame, colour in [(48, [0, 8, 48]), (49, [0, 4, 49]), (217, [5, 0, 3])]:
                with Image.open(path / f"frames/shot.{frame:04d}.png") as image:
                    self.assertEqual(image.size, (360, 200))
                    self.assertEqual(list(image.getpixel((0, 0))), colour)
