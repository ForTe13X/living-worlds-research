# SPDX-License-Identifier: MIT
"""Composition and resource checks on a short street take, without Houdini."""

import io
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import showcases.tests  # noqa: F401 -- Houdini import root
from showcases import houdini_master

# isort: split
import render_atelier
from atelier import continuity, passage, passante, take


class Passage(unittest.TestCase):
    def test_joinery_is_street_side_and_sign_reads_left_to_right(self):
        facing = passage.FRONT
        np.testing.assert_allclose(facing @ passage.Z, -passage.X, atol=1.0e-12)
        np.testing.assert_allclose(facing @ passage.X, passage.Z, atol=1.0e-12)
        self.assertAlmostEqual(np.linalg.det(facing), 1.0)

    def test_bookmark_and_macro_lens_arrive_on_the_opening_mark(self):
        from atelier import cues, grip, signet

        self.assertEqual(take.FILMS["signet"][1], grip.FRAMES)
        self.assertEqual(take.light_inputs("signet"), {"Theatre.usdc"})
        # Outer paper bounds, including the hand-cut corners, in metres.
        stock = np.array(
            [
                [x, y, z, 1.0]
                for x in (-0.033, 0.033)
                for z in (-0.048, 0.048)
                for y in (-0.000285, 0.000285)
            ]
        )
        stock[:, :3] += passage.BOOKMARK
        basis = passage.book_frame(passante.TABLE)
        margins = []
        for t in cues.shutter_times(1, grip.FRAMES, 135.0):
            sheet = stock @ grip.card(t, passage.BOOKMARK)
            if np.min(sheet[:, 2]) < 0.109:
                self.assertGreater(np.min(sheet[:, 1]), 0.0285)
                self.assertLess(np.max(sheet[:, 1]), 0.0297)
            eye, aim, focal, _, _ = signet.lens(t)
            forward = (aim - eye) / np.linalg.norm(aim - eye)
            right = np.cross(forward, passage.Y)
            right /= np.linalg.norm(right)
            ray = (sheet @ basis)[:, :3] - eye
            scale = focal / (ray @ forward)
            x = scale * (ray @ right) / 18.0
            y = scale * (ray @ np.cross(right, forward)) * passante.ASPECT / 18.0
            margins.append(1.0 - np.max(np.abs([x, y])))
        self.assertGreater(min(margins), 0.085)
        self.assertAlmostEqual(sheet[:, 2].min(), 0.1)
        # Match on both sides of the last exposure, not only its centre.
        for offset in (-0.1875, 0.0, 0.1875):
            eye, aim, focal, focus, iris = signet.lens(grip.FRAMES + offset)
            np.testing.assert_allclose([eye, aim], passante.tabletop(offset), atol=1.0e-12)
            np.testing.assert_allclose(
                [focal, focus, iris], [43.5, np.linalg.norm(aim - eye), 2.79], atol=1.0e-10
            )

    def test_focus_glides_from_table_to_the_actual_eye_mark(self):
        # Track a small head bob on a walking root. The rail must
        # reject the bob while focus still follows its optical depth.
        f = np.arange(144)
        root = np.column_stack([f * 0.0, f * 0.0 + 0.935, f * 0.022])
        eyes = root + [0.0, 0.73, 0.084]
        eyes[:, 2] += 0.013 * np.cos(f * 0.74)
        rails = passante.block(np.stack([root, eyes], axis=1))
        p = SimpleNamespace(**passante.VALUES)
        for i, t in enumerate((1, 11, 27, 61, 101, 132, 144)):
            camera, aim, lens, focus, stop = passante.lens(t, rails, p)
            mark = passante.TABLE + [-0.022, 0.051, 0.061] if i < 2 else eyes[t - 1]
            self.assertAlmostEqual(focus, (mark - camera) @ passante.unit(aim - camera), places=10)
            self.assertTrue(31.0 < lens < 72.0)
            self.assertGreater(stop, 2.0)
        p.prelude = 0.0
        wide = passante.lens(1, rails, p)
        for t in (1, 8, 15, 22, 27):
            camera, aim, _, depth, _ = passante.lens(t, rails, p)
            self.assertAlmostEqual(depth, (eyes[t - 1] - camera) @ passante.unit(aim - camera), places=10)
        p.prelude = 1.0
        close = passante.lens(1, rails, p)
        self.assertLess(close[3], 0.6 * wide[3])

    def test_answer_uses_the_same_opening_and_the_lens_returns_to_the_face(self):
        from atelier import looking_glass as glass
        from atelier import reflet

        shot = passante.staging("miroir")
        self.assertEqual(shot.cast, (passante.ACTOR, "/World/Cast/Answer"))
        self.assertEqual(take.FILMS["miroir"][1], glass.FRAMES)
        self.assertEqual(take.light_inputs("miroir"), {"Theatre.usdc"})
        p = SimpleNamespace(**shot.values)
        for t in (1, 46, 62.25, 85, 120):
            eyes = np.array([-0.018, 1.643, 0.43 + t * 0.0002])
            camera, aim, _, focus, _ = reflet.lens(t, p, eyes)
            forward = passante.unit(aim - camera)
            glass_plane = np.array([-0.222, 1.546, 0.0])
            mark = glass_plane if 46 <= t <= 62.25 else eyes
            self.assertAlmostEqual(focus, (mark - camera) @ forward, places=9)

    def test_each_bookshop_panel_exposes_exactly_the_controls_its_layers_read(self):
        for name in ("signet", "passante", "miroir"):
            with self.subTest(shot=name):
                shot = passante.staging(name)
                knobs = [key for _, rows in shot.dials for key, *_ in rows]
                reads = {key for *_, fields in shot.layers for key in fields.split()}
                self.assertCountEqual(knobs, shot.values.keys())
                self.assertEqual(reads, shot.values.keys())

    def test_brim_contact_uses_the_underside_and_the_eye_cue_leaves_the_grin_intact(self):
        from atelier import muse_performance as play
        from atelier import salute

        # A sloping millimetre patch, one point outside it and an edge-on triangle.
        felt = np.array([[[0, 1, 0], [2, 2, 0], [0, 1, 2]], [[0, 0, 0], [0, 0, 2], [0, 2, 2]]]) * 0.001
        nail = np.array([[0.8, 1.6, 0.5], [1.8, 2.6, 1.8]]) * 0.001
        self.assertAlmostEqual(salute.nail_clearance(nail, felt), 0.00029)
        self.assertEqual(salute.nail_clearance(nail - [0, 0.001, 0], felt), 0.0)
        self.assertEqual(salute.nail_clearance(nail + [1, 0, 0], felt), 0.0)

        aim = [play.CONTROLS.index(k) for k in play.AIM]
        original = play.expression(0.87, 0.33, 5.0, -0.5, 0.35)
        for t, expected in ((102, original), (119, None), (144, None)):
            values = original.copy()
            salute.glance(t, values, aim)
            if expected is None:
                yaw, pitch = salute.curve(t, salute.GLANCE)
                expected = play.expression(0.87, 0.33, yaw, pitch, 0.35)
            np.testing.assert_allclose(values, expected, atol=1.0e-7)

        # The independent greeting leaves the insert untouched. Her
        # eyes find the street before the turn of the shoulders.
        for t, amount in ((1, 0.0), (1, 1.0), (6, 0.5), (16, 0.0)):
            values = original.copy()
            salute.glance(t, values, aim, reveal=amount if t < 16 else 1.0)
            look = play.expression(0.87, 0.33, *salute.curve(t, salute.ACROSS), 0.35)
            np.testing.assert_allclose(values, original + amount * (look - original), atol=1.0e-7)

    def test_greeting_staggers_joint_rotations_on_the_short_arc(self):
        from atelier import salute
        from atelier.forms import rotation

        # A stationary shoulder, a wrist already turned and a finger passing 180°.
        a = np.array([rotation(), rotation(pitch=52), rotation(yaw=175)])
        b = np.array([a[0], rotation(80) @ a[1], rotation(yaw=-169)])
        half = salute.turn_between(a, b, np.array([0.3, 0.5, 0.25]))
        expected = [a[0], rotation(40) @ a[1], rotation(yaw=179)]
        np.testing.assert_allclose(half, expected, atol=1e-12)
        for weight, edge in [(0.0, a), (1.0, b)]:
            np.testing.assert_allclose(salute.turn_between(a, b, weight), edge, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            salute.turn_between(a[:1], rotation(180)[None], 0.5)

    def test_retake_uses_native_limits_and_keeps_switches_typed(self):
        from atelier import duet

        walk = take.direct("passante", ["fedora=0", "bloom=0", "lead=1.18"])
        self.assertIs(walk["fedora"], False)
        self.assertIs(type(walk["bloom"]), float)
        self.assertEqual(walk["lead"], 1.18)
        act = take.direct("passante", ["salute=1", "gather=.8"])
        self.assertIs(act["salute"], True)
        self.assertEqual(act["gather"], 0.8)
        self.assertFalse(passante.VALUES["salute"])
        self.assertEqual(take.direct("signet", ["delay=2.5"]), {"delay": 2.5})
        self.assertEqual(take.direct("poste", ["truck=.83"]), {"truck": 0.83})
        sync = take.direct("miroir", ["lag=0", "address=.55"])
        self.assertEqual(dict(duet.cues(sync))[76], "Retreat")
        self.assertEqual(dict(duet.cues({}))[76], "Hold")
        for invalid in (
            "lag=1",
            "fedora=.5",
            "iris",
            "iris=inf",
            "iris=nan",
            "salute=.5",
            "gather=1.1",
            "hero=1",
            "lead=1.3",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                take.direct("passante", [invalid])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            take.direct("miroir", ["lag=0", "lag=23"])

    def test_full_sculpture_keeps_the_character_and_both_turns_intact(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            folder = Path(tmp)
            for name, receipt in (
                ("actor", "manifest.json"),
                ("figure", "shoot.json"),
                ("hair", "shoot.json"),
                ("three", "package.json"),
                ("esbuild", "package.json"),
            ):
                (folder / name).mkdir()
                (folder / name / receipt).touch()
            cli = [
                "sculpture",
                "--avatar",
                str(folder / "actor"),
                "--figure",
                str(folder / "figure"),
                "--hair",
                str(folder / "hair"),
                "--modules",
                tmp,
            ]
            cmd = render_atelier.arguments(["--out-dir", str(folder / "Viewer"), *cli])
            self.assertEqual(cmd.hair, (folder / "hair").resolve())
            package = folder / "component"
            package.mkdir()
            (package / "manifest.json").touch()
            cli.extend(["--component", str(package)])
            cmd = render_atelier.arguments(["--out-dir", str(folder / "Viewer"), *cli])
            self.assertEqual(cmd.component, package.resolve())
            for key in ("avatar", "figure", "hair", "component"):
                with self.assertRaises(SystemExit):
                    render_atelier.arguments(["--out-dir", str(getattr(cmd, key) / "Viewer"), *cli])

    def test_repertoire_needs_the_same_cast_and_exposure_stage_even_while_printing(self):
        from atelier import muse_repertoire

        with tempfile.TemporaryDirectory() as tmp:
            role = Path(tmp)
            (role / "Cast").mkdir()
            take.write(role / "Cast/Source.json", {"receipt_sha256": "studio", "component_sha256": "mesh"})
            theatre = role / "Theatre.usdc"
            theatre.write_bytes(b"shot")
            files = take.sealed(role) | {"Cast/Rebel-Muse.usda": "mesh"}
            take.write(
                role / "shoot.json", {"study": "passante", "detail": "Hero", "count": 144, "inputs": files}
            )
            verify = muse_repertoire.inputs
            self.assertEqual(verify(role, "passante", "studio"), files["Theatre.usdc"])
            with self.assertRaisesRegex(ValueError, "Different character"):
                verify(role, "passante", "other")
            theatre.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "sealed Hero"):
                verify(role, "passante", "studio")

    def test_doublure_can_resume_but_keeps_one_cast_and_the_recorded_performance_ranges(self):
        from atelier import doublure, muse_repertoire

        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            root = Path(tmp).resolve()
            repo, stage = root / "Library", root / "Print"
            for name in passante.cast_files():
                stub = repo / "Cast" / name
                stub.parent.mkdir(exist_ok=True, parents=True)
                stub.write_bytes(b"component")
            component = take.digest(repo / "Cast/Rebel-Muse.usda")
            take.write(
                repo / "Cast/Source.json", {"receipt_sha256": "fitted", "component_sha256": component}
            )
            (repo / "Acting").mkdir()
            roles = {}
            for group in muse_repertoire.ROLES.values():
                for part in group:
                    (repo / "Acting" / (part.name + ".usdc")).write_bytes(b"performance")
                    roles[part.name] = {"first": part.first, "last": part.last}
            data = {
                "study": "repertoire",
                "avatar_sha256": "fitted",
                "performances": roles,
                "files": take.sealed(repo),
            }
            receipt = repo / "manifest.json"
            take.write(receipt, data)
            cmd = ["--out-dir", str(stage), "doublure"]
            new = ["--repertoire", str(repo)]
            args = render_atelier.arguments(cmd + new)
            portable = ["--component", str(repo)]
            recast = render_atelier.arguments(cmd + portable)
            self.assertEqual(recast.component, repo.resolve())
            self.assertIsNone(recast.repertoire)
            self.assertEqual(args.frames, list(range(1, 361)))
            self.assertEqual((args.width, args.shutter, args.samples), (2160, 135, 176))
            self.assertEqual(doublure.company(stage, repo), (take.digest(receipt), "fitted"))
            self.assertTrue(take.match(stage / "Company", data["files"]))
            (stage / "shoot.json").touch()
            self.assertTrue(render_atelier.arguments(cmd + ["--resume"]).resume)
            for flags in (
                new + ["--resume"],
                new + portable,
                portable + ["--resume"],
                new + ["--width", "1088"],
                new + ["--shutter", "140"],
                ["--resume", "--foley", str(repo)],
                ["--resume", "--frames", "361"],
            ):
                with self.assertRaises(SystemExit):
                    render_atelier.arguments(cmd + flags)
            take.write(receipt, dict(data, avatar_sha256="another"))
            with self.assertRaisesRegex(ValueError, "Different character"):
                doublure.company(stage, repo)
            roles["Salute"]["last"] -= 1
            take.write(receipt, data)
            with self.assertRaisesRegex(ValueError, "outside Salute"):
                doublure.company(stage, repo)

    def test_doublure_cuts_clear_the_exposure_and_keep_the_two_performances_independent(self):
        from atelier import doublure as db

        marks = np.tile([0, 0.92, 0, 0, 1.6, 0], (144, 1))
        for first, last, names in (
            (1, 72, ["Reader", "Conjuror"]),
            (73, 120, ["Bookmark"]),
            (121, 264, ["Salute"]),
            (265, 328, ["Answer", "Visitor"]),
            (329, 360, ["Answer", "Visitor"]),
        ):
            for t in (first - 135 / 720, last + 135 / 720):
                self.assertEqual([m.name for m in db.CAST if m.start - 0.5 <= t < m.end + 0.5], names)
                eye, aim, focal, stop, shift = db.lens(t, marks)
                self.assertTrue(np.linalg.norm(eye - aim) + shift > 0.2)
                self.assertTrue(55 <= focal < 100 and stop > 3)
                if names == ["Bookmark"]:
                    self.assertGreater(eye[1], aim[1])
                    self.assertLess(eye[2], aim[2])
                else:
                    self.assertGreater(eye[2], aim[2])
        # The actors keep moving on the same clock across the reverse angle.
        # Both shutter edges must stay inside their respective camera setup.
        for t in (328 + 135 / 720, 329 - 135 / 720):
            eye, aim, focal, _, _ = db.lens(t, marks)
            if t < 328.5:
                self.assertLess(abs(eye[0] - aim[0]), 0.4)
                self.assertLess(focal, 80)
            else:
                self.assertGreater(eye[0] - aim[0], 1.4)
                self.assertGreater(focal, 90)
        self.assertEqual([m.frame(77) for m in db.MEETING], [329, 329])
        left, right = db.MEETING
        self.assertEqual(left.yaw, -right.yaw)
        self.assertTrue(75 < left.yaw < 90)
        self.assertEqual([m.frame(54) for m in (left, right)], [306, 306])

    def test_avatar_and_sealed_take_are_distinct_entry_points(self):
        with tempfile.TemporaryDirectory() as d, redirect_stderr(io.StringIO()):
            folder = Path(d)
            (folder / "manifest.json").touch()
            (folder / "shoot.json").touch()
            cli = ["--out-dir", d, "passante"]
            args = render_atelier.arguments([*cli, "--avatar", d, "--stage", "--frames", "1,61-62,144"])
            self.assertTrue(args.stage)
            self.assertEqual((args.width, args.shutter, args.samples), (2220, 135.0, 168))
            self.assertEqual(args.frames, [1, 61, 62, 144])
            self.assertEqual(take.light_inputs(args.study), {"Theatre.usdc"})
            self.assertEqual(
                houdini_master.PRINTS, {k: v for k, v in take.SHOOTS.items() if k != "turntable"}
            )
            insert = render_atelier.arguments(["--out-dir", d, "signet", "--avatar", d])
            self.assertEqual(insert.frames, list(range(1, 73)))
            mirror = render_atelier.arguments(["--out-dir", d, "miroir", "--avatar", d])
            self.assertEqual(mirror.frames, list(range(1, 121)))
            (folder / "Parc.wav").touch()
            (folder / "Cast.json").touch()
            garden = ["--out-dir", d, "poste", "--foley", d, "--avatar", d]
            stage = render_atelier.arguments(garden)
            self.assertEqual((stage.avatar, stage.actors), (folder.resolve(), None))
            with self.assertRaises(SystemExit):
                render_atelier.arguments([*garden, "--actors", d])
            take2 = render_atelier.arguments(cli + ["--avatar", d, "--direct", "fedora=0", "iris=1.1"])
            self.assertEqual(take2.direct, {"fedora": False, "iris": 1.1})
            for flags in (
                ["--avatar", d, "--shutter", "181"],
                ["--avatar", d, "--width", "999"],
                ["--resume", "--avatar", d],
                ["--resume", "--stage"],
                ["--resume", "--direct", "iris=1.1"],
                ["--resume", "--frames", "145"],
            ):
                with self.assertRaises(SystemExit):
                    render_atelier.arguments(cli + flags)
            self.assertTrue(render_atelier.arguments(cli + ["--resume"]).resume)

            orbit = ["--out-dir", d, "turntable"]
            hair = render_atelier.arguments(orbit + ["--avatar", d, "--view", "hair", "--optix-only"])
            self.assertTrue(hair.optix_only)
            self.assertFalse(args.optix_only)
            self.assertEqual((hair.width, hair.samples, hair.frames), (1152, 160, list(range(1, 145))))
            for flags in (["--avatar", d, "--width", "100"], ["--resume", "--view", "hair"]):
                with self.assertRaises(SystemExit):
                    render_atelier.arguments(orbit + flags)

    def test_one_lease_for_a_small_proof_and_normal_schedule_for_large_exposures(self):
        queue = []

        @contextmanager
        def gpu(owner_tag):
            queue.append(owner_tag)
            try:
                yield
            finally:
                queue.append("released")

        info = {"study": "passante", "count": 144, "width": 888, "height": 480, "samples": 40}
        with take.shoot_session(info, range(1, 13), gpu) as (locked, batch):
            self.assertEqual(batch, 12)
            for step in ("light", "print"):
                with locked(owner_tag=step):
                    self.assertEqual(queue, ["passante proof"])
        self.assertEqual(queue, ["passante proof", "released"])
        for count, samples, forced in [(144, 40, None), (3, 800, None), (4, 40, 3)]:
            with take.shoot_session(dict(info, samples=samples), range(count), gpu, forced) as (
                lock,
                batch,
            ):
                self.assertIs(lock, gpu)
                self.assertEqual(batch, forced)

    def test_camera_uses_row_translation_projective_divide_and_top_left(self):
        view = np.eye(4)
        view[3, :3] = [-2, 1, -4]
        projection = np.eye(4)
        projection[:, 3] = [0, 0, -1, 0]
        points = np.array([[2, -1, 0, 1], [3, 0, 2, 1], [3, 0, 0, 1]])
        result = continuity.project(points, view, projection, [888, 480])
        np.testing.assert_allclose(result, [[444, 240, 4], [666, 120, 2], [555, 180, 4]])
        with self.assertRaisesRegex(ValueError, "behind"):
            continuity.project(np.array([[0, 0, 5, 1]]), view, projection, [888, 480])

    def test_rehearsal_needs_matching_cast_lens_and_film_but_no_light_plates(self):
        with tempfile.TemporaryDirectory() as d, redirect_stderr(io.StringIO()):
            root = Path(d)
            source = root / "Houdini"
            names = ["La-Passante.mp4", "Theatre.usdc", "Sound.json"]
            names.extend("Cast/" + path for path in passante.cast_files())
            names.extend(f"frames/shot.{n:04d}.png" for n in range(1, 145))
            for name in names:
                path = source / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.touch()
            component = "Cast/Rebel-Muse.usda"
            origin = {
                "component_sha256": take.digest(source / component),
                "clip": {"name": "Promenade", "start": 1, "end": 144, "fps": 24, "samples": 573},
            }
            take.write(source / "Cast/Source.json", origin)
            data = {
                "study": "passante",
                "component": component,
                "camera": passante.CAMERA,
                "clip": "Promenade",
                "styling": "Fedora",
                "count": 144,
                "width": 888,
                "height": 480,
                "movie": {"mp4_path": "La-Passante.mp4"},
                "files": take.sealed(source),
            }
            take.write(source / "manifest.json", data)
            self.assertEqual(continuity.verified_cast(source), data)
            # A different animation and camera range on exactly the same actor.
            (source / "Le-Signet.mp4").touch()
            short = data | {
                "study": "signet",
                "count": 72,
                "clip": "Bookmark",
                "movie": {"mp4_path": "Le-Signet.mp4"},
                "files": take.sealed(source),
            }
            take.write(source / "manifest.json", short)
            self.assertEqual(continuity.verified_cast(source), short)
            take.write(source / "manifest.json", short | {"clip": "Promenade"})
            with self.assertRaisesRegex(ValueError, "Bookmark"):
                continuity.verified_cast(source)
            (source / "Le-Miroir.mp4").touch()
            pair = data | {
                "study": "miroir",
                "count": 120,
                "clip": "Touch",
                "camera": "/Cameras/Glass",
                "styling": ["Fedora", "Loose"],
                "movie": {"mp4_path": "Le-Miroir.mp4"},
                "files": take.sealed(source),
            }
            take.write(source / "manifest.json", pair)
            self.assertEqual(continuity.verified_cast(source), pair)
            take.write(source / "manifest.json", pair | {"styling": "Loose"})
            with self.assertRaisesRegex(ValueError, "Touch"):
                continuity.verified_cast(source)
            take.write(source / "manifest.json", data)
            for module in ("three", "esbuild"):
                (root / module).mkdir()
                (root / module / "package.json").touch()
            # The live shoot can be inspected before a single PNG exists.
            preview = {k: v for k, v in pair.items() if k not in ("movie", "files")}
            mix = source / "Foley.wav"
            mix.write_bytes(b"clock")
            preview["inputs"] = {
                key: value
                for key, value in take.sealed(source).items()
                if key.startswith("Cast/") or key in ("Theatre.usdc", "Foley.wav", "Sound.json")
            }
            take.write(source / "shoot.json", preview)
            self.assertEqual(continuity.verified_cast(source, layout="miroir"), preview)
            with self.assertRaisesRegex(ValueError, "Muse"):
                continuity.verified_cast(source, layout="signet")
            mix.write_bytes(b"another track")
            with self.assertRaisesRegex(ValueError, "changed"):
                continuity.verified_cast(source, layout="miroir")
            mix.write_bytes(b"clock")
            (source / "Cast/Players.usda").write_bytes(b"roles")
            (source / "Cast.json").touch()
            garden = preview | {
                "study": "poste",
                "camera": "/Cameras/Garden",
                "count": 216,
                "turn": 49,
                "wipe": 133,
                "clip": "Garden",
                "styling": ["Loose", "Fedora"],
                "width": 900,
                "height": 540,
                "inputs": take.sealed(source),
            }
            take.write(source / "shoot.json", garden)
            self.assertEqual(continuity.verified_cast(source, layout="poste"), garden)
            (source / "Cast/Players.usda").write_bytes(b"swapped")
            with self.assertRaisesRegex(ValueError, "changed"):
                continuity.verified_cast(source, layout="poste")
            take.write(source / "shoot.json", preview)
            layout = render_atelier.arguments(
                ["--out-dir", str(source), "miroir", "--resume", "--layout", d]
            )
            self.assertEqual(layout.modules, root.resolve())
            argv = ["continuity", "--take", str(source), "--modules", d]
            parsed = render_atelier.arguments(["--out-dir", str(root / "Set"), *argv])
            self.assertEqual(parsed.take, source.resolve())
            with self.assertRaises(SystemExit):
                render_atelier.arguments(["--out-dir", str(root / "Other" / "Set"), *argv])
            for asset in ["Theatre.usdc", "frames/shot.0144.png", "Cast/Parts/Promenade.usdc"]:
                path = source / asset
                path.write_bytes(b"wrong take")
                with self.assertRaisesRegex(ValueError, "changed"):
                    continuity.verified_cast(source)
                path.write_bytes(b"")
            origin["clip"]["fps"] = 30
            take.write(source / "Cast/Source.json", origin)
            data["files"]["Cast/Source.json"] = take.digest(source / "Cast/Source.json")
            take.write(source / "manifest.json", data)
            with self.assertRaisesRegex(ValueError, "Component"):
                continuity.verified_cast(source)
