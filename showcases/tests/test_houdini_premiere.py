# SPDX-License-Identifier: MIT
"""Exercise portable review packages without a Houdini installation or media encoders."""

import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch
from urllib.parse import unquote

from PIL import Image

from showcases import casting_room
from showcases import houdini_premiere as premiere
from showcases.tests import review


def png(size, value=0):
    buffer = io.BytesIO()
    Image.new("RGB", size, (value, 0, 0)).save(buffer, format="PNG")
    return buffer.getvalue()


def record(folder, assets, *, manifest="manifest.json", **fields):
    files = {}
    for parent in {(folder / name).parent for name in assets}:
        parent.mkdir(parents=True, exist_ok=True)
    for name, data in assets.items():
        path = folder / name
        path.write_bytes(data)
        files[name] = hashlib.sha256(data).hexdigest()
    receipt = folder / manifest
    receipt.write_text(json.dumps(dict(fields, files=files)), encoding="utf8")
    return premiere.file_digest(receipt)


def bookends(folder, data, names, verify=premiere.verify_prints):
    """Exercise both ends of a join. Film tests check the entire sequence."""
    if len(names) != data["count"]:
        raise ValueError("Unexpected number of prints")
    verify(folder, data, [names[0], names[-1]])


def film(folder, stem="Basalt-Steps", study="courtyard", size=(32, 18), *, count=144, ends_only=False):
    scene = "Stage.hiplc" if study == "poste" else f"{stem}-02.hiplc"
    clip = f"{stem}.mp4"
    assets = {
        clip: b"test movie",
        scene: b"selected native scene",
        f"{stem}.hiplc": b"superseded print",
        "Exposure.csv": b"exposure log",
    }
    if study == "poste":
        assets.update({"Foley.wav": b"stereo mix", "Theatre.usdc": b"stage"})
    selected = (1, count) if ends_only else range(1, count + 1)
    assets.update({f"frames/shot.{n:04d}.png": png(size, n) for n in selected})
    record(
        folder,
        assets,
        width=size[0],
        height=size[1],
        study=study,
        stem=stem,
        scene=scene,
        count=count,
        movie={"mp4_path": clip},
    )


def portrait(folder):
    studies = {}
    for index, view in enumerate(("front", "turn")):
        assets = {"Portrait.png": png((9, 12), index), "Portrait.hiplc": b"scene", "Clay.png": png((9, 12))}
        studies[view] = record(folder / view, assets, study=view, width=9, height=12)
    survey = folder / "Survey"
    record(
        survey,
        {"Anchor.png": png((6, 4))},
        manifest="survey_manifest.json",
        studies=studies,
        reference_rgb_sha256=hashlib.sha256(bytes(6 * 4 * 3)).hexdigest(),
        grid=[3, 4],
    )
    for name in ("Survey.html", "Smile.html"):
        (folder / name).write_text("<!doctype html>", encoding="utf8")


class PremiereTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.programme = premiere.Programme(self.root, "ffprobe")
        media = patch.object(premiere, "inspect_master")
        self.probe = media.start()
        self.addCleanup(media.stop)

    def test_shared_cast_checked_once_per_publication_and_again_if_replaced(self):
        for name in ("Hair.usdc", "Cards/1/2.js"):
            with self.subTest(name=name):
                room = premiere.Programme(self.root, "ffprobe", batch_links=True)
                path = self.root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"groom")
                receipt = {"files": {name: premiere.file_digest(path)}}
                with patch.object(premiere, "file_digest", wraps=premiere.file_digest) as digest:
                    for _ in range(3):
                        self.assertEqual(room.asset(self.root, receipt, name), path)
                    with self.assertRaisesRegex(ValueError, "Conflicting receipts"):
                        room.asset(self.root, {"files": {name: "other"}}, name)
                    digest.assert_not_called()
                    room.verify_links()
                    digest.assert_called_once_with(path)
                room.asset(self.root, receipt, name)
                path.write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, path.name):
                    room.verify_links()

    def test_cut_tracks_the_same_sibling_takes_after_relocation(self):
        sources = {key: Path(key) / "Houdini" for key in ("poste", "signet", "passante")}
        entries = {}
        shots = []
        frame = 1
        folder = self.root / "Screen" / "Houdini"
        for key, n in zip(sources, (216, 72, 144), strict=True):
            entries[key] = {"frames": [None] * n}
            receipt = record(self.root / sources[key], {"Theatre.usdc": key.encode()})
            shots.append(
                {
                    "first": frame,
                    "last": frame + n - 1,
                    "study": key,
                    "directory": "../../" + sources[key].as_posix(),
                    "manifest_sha256": receipt,
                }
            )
            frame += n
        entries["passante"].update(rehearsal="On-Set.html", avatar="Fitting-Room.html")

        def assemble(study="dame"):
            roll = {"size": [720, 400], "fps": 24, "shots": shots}
            record(folder, {"Cuts.json": json.dumps(roll).encode()}, study=study)
            work = {"size": (720, 400), "files": []}
            with patch.object(self.programme, "film", return_value=work):
                return self.programme.edit(Path("Screen"), sources, entries)

        item = assemble()
        self.assertEqual(item["stages"], [{"key": "passante", "first": 289, "last": 432}])
        self.assertEqual(item["avatar"], "Fitting-Room.html")
        self.assertEqual(item["files"], [["Cut list", "Screen/Houdini/Cuts.json"]])
        for change in (
            {"first": 218},
            {"directory": str(self.root / sources["signet"])},
            {"directory": "../../poste/Houdini"},
            {"manifest_sha256": "stale"},
        ):
            with (
                self.subTest(change=change),
                patch.dict(shots[1], change),
                self.assertRaisesRegex(ValueError, "signet"),
            ):
                assemble()
        sources["miroir"] = Path("Window") / "Houdini"
        self.assertEqual(assemble()["reels"], ["poste", "signet", "passante"])
        shots.append(
            {
                "first": 433,
                "last": 552,
                "study": "miroir",
                "directory": "../../Window/Houdini",
                "manifest_sha256": record(self.root / sources["miroir"], {"Theatre.usdc": b"mirror"}),
            }
        )
        with self.assertRaisesRegex(ValueError, "miroir"):
            assemble("reprise")
        entries["miroir"] = {"frames": [None] * 120, "rehearsal": "Window/On-Set.html"}
        edition = assemble("reprise")
        self.assertEqual(edition["reels"], list(sources))
        self.assertEqual(edition["stages"][-1], {"key": "miroir", "first": 433, "last": 552})
        with self.assertRaisesRegex(ValueError, "number of shots"):
            assemble()
        shots.pop()
        record(self.root / sources["passante"], {"Theatre.usdc": b"later"})
        with self.assertRaisesRegex(ValueError, "passante"):
            assemble()

    @review
    def test_editing_master_must_come_from_the_selected_plates(self):
        folder = self.root / "Basalt-Steps"
        film(folder / "Houdini")
        source = folder / "Houdini/manifest.json"

        def user_view():
            return self.programme.film(folder, "courtyard", "Basalt-Steps", (16, 9))["files"]

        record(
            folder / "Edit",
            {"Basalt-Steps.mov": b"native editor export"},
            manifest="Delivery.json",
            source_manifest_sha256=premiere.file_digest(source),
            source_stem="Basalt-Steps",
            fps=24,
            count=144,
        )
        with patch("showcases.houdini_master.streams") as inspect:
            links = dict(user_view())
            self.assertEqual(links["ProRes 4444 XQ · MOV"], "Basalt-Steps/Edit/Basalt-Steps.mov")
            self.assertEqual(links["Editing checks"], "Basalt-Steps/Edit/Delivery.json")
            inspect.assert_called_once()
            body = source.read_bytes()
            source.write_bytes(body + b" ")
            with self.assertRaisesRegex(ValueError, "does not belong"):
                user_view()
            source.write_bytes(body)
            (folder / "Edit/Basalt-Steps.mov").write_bytes(b"other take")
            with self.assertRaisesRegex(ValueError, "changed"):
                user_view()

    @review
    def test_poste_leads_with_its_own_duration_poster_and_shot_boundaries(self):
        film(self.root / "Basalt-Steps")
        film(self.root / "Crosswind", "Crosswind", "crosswind", (24, 10))
        portrait(self.root / "Rebel-Muse-V")
        package = self.root / "Poste-Restante"
        take = package / "Houdini"
        film(take, "Poste-Restante", "poste", (30, 18), count=216)
        record(
            package / "Edit",
            {"Poste-Restante.mov": b"editor export"},
            manifest="Delivery.json",
            source_manifest_sha256=premiere.file_digest(take / "manifest.json"),
            source_stem="Poste-Restante",
            fps=24,
            count=216,
        )
        with patch("showcases.houdini_master.streams") as streams:
            page = premiere.build(self.root)
            streams.assert_called_once_with(
                package / "Edit/Poste-Restante.mov", (30, 18), "ffprobe", frame_count=216
            )
        self.probe.assert_any_call(take / "Poste-Restante.mp4", (30, 18), 0.0, "ffprobe", frame_count=216)
        html = page.read_text(encoding="utf8")
        programme = json.loads(html.split('id="programme">', 1)[1].split("</script>", 1)[0])
        self.assertEqual(list(programme), ["poste", "basalt", "crosswind", "muse"])
        first = programme["poste"]
        self.assertEqual(first["title"], "Poste restante")
        self.assertEqual(first["poster"], 179)
        self.assertEqual([n for n, _ in first["cues"]], [1, 33, 49, 94, 131, 145, 180])
        self.assertEqual(len(first["frames"]), 216)
        self.assertEqual(first["frames"][-1], "Poste-Restante/Houdini/frames/shot.0216.png")
        self.assertEqual(dict(first["files"])["Stage.hiplc"], "Poste-Restante/Houdini/Stage.hiplc")
        self.assertNotIn("autoplay", html)
        (take / "Theatre.usdc").write_bytes(b"recast")
        with patch("showcases.houdini_master.streams"), self.assertRaisesRegex(ValueError, "Theatre.usdc"):
            premiere.build(self.root, poste=package)
        self.assertEqual(page.read_text(encoding="utf8"), html)
        (take / "Theatre.usdc").write_bytes(b"stage")
        (take / "frames/shot.0216.png").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "shot.0216.png"):
            premiere.build(self.root, poste=package)
        self.assertEqual(page.read_text(encoding="utf8"), html)

    @review
    def test_all_links_portable_and_numbered_from_the_same_take(self):
        basalt = self.root / "Basalt-Steps"
        crosswind = self.root / "Crosswind"
        muse = Path("Atelier #3") / "Musée 50% & prints"
        film(basalt / "Houdini")
        (basalt / "Basalt-Steps.mp4").write_bytes(b"test movie")
        film(crosswind / "Houdini", "Crosswind", "crosswind", (24, 10))
        portrait(self.root / muse)
        # An in-progress optional render must not block the earlier programme.
        (self.root / "Poste-Restante/Houdini/frames").mkdir(parents=True)
        page = premiere.build(self.root, portrait=muse, ffprobe="local-probe")
        self.assertEqual(page, self.root / "Houdini-Premiere.html")
        self.assertEqual(
            self.probe.call_args_list,
            [
                call(basalt / "Basalt-Steps.mp4", (32, 18), 0.0, "local-probe", frame_count=144),
                call(
                    crosswind / "Houdini" / "Crosswind.mp4", (24, 10), 0.0, "local-probe", frame_count=144
                ),
            ],
        )
        html = page.read_text(encoding="utf8")
        self.assertNotIn(self.root.as_posix(), html)
        self.assertNotIn("autoplay", html)
        self.assertIn("playsinline muted", html)
        programme = json.loads(html.split('id="programme">', 1)[1].split("</script>", 1)[0])
        self.assertEqual(list(programme), ["basalt", "crosswind", "muse"])
        links = [url for work in programme.values() for _, url in work["files"]]
        for key, stem in (("basalt", "Basalt-Steps"), ("crosswind", "Crosswind")):
            work = programme[key]
            self.assertEqual(work["fps"], 24)
            self.assertEqual(
                work["frames"], [f"{stem}/Houdini/frames/shot.{n:04d}.png" for n in range(1, 145)]
            )
            self.assertIn(f"{stem}/Houdini/{stem}-02.hiplc", links)
            self.assertNotIn(f"{stem}/Houdini/{stem}.hiplc", links)
            self.assertIn(f"{stem}/Houdini/Exposure.csv", links)
            links.extend([work["movie"], *work["frames"]])
        work = programme["muse"]
        prefix = "Atelier%20%233/Mus%C3%A9e%2050%25%20%26%20prints/"
        self.assertEqual(work["prints"], [prefix + view + "/Portrait.png" for view in ("front", "turn")])
        self.assertEqual(work["grid"], [3, 4])
        self.assertEqual(work["size"], [9, 12])
        self.assertEqual(work["anchor"], prefix + "Survey/Anchor.png")
        self.assertEqual(work["survey"], prefix + "Survey.html")
        self.assertEqual(work["smile"], prefix + "Smile.html")
        self.assertNotIn("movie", work)
        links.extend([work["anchor"], work["survey"], work["smile"], *work["prints"]])
        for url in links:
            self.assertTrue((self.root / unquote(url)).resolve(strict=True).is_relative_to(self.root))
            self.assertNotRegex(url, r"[#: ?\\]")
        self.assertEqual(premiere.build(self.root, portrait=muse).read_text(encoding="utf8"), html)

    @review
    def test_stale_movie_and_missing_last_png_preserve_the_previous_room(self):
        page = self.root / premiere.PAGE
        page.write_bytes(b"previous")
        folder = self.root / "Basalt-Steps"
        archive = folder / "Houdini"
        film(archive)
        duplicate = folder / "Basalt-Steps.mp4"
        duplicate.write_bytes(b"other edit")
        with self.assertRaisesRegex(ValueError, "Missing or changed file"):
            premiere.build(self.root)
        self.probe.assert_not_called()
        duplicate.write_bytes(b"test movie")
        (archive / "frames/shot.0144.png").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "shot.0144.png"):
            premiere.build(self.root)
        self.assertEqual(page.read_bytes(), b"previous")

    def test_manifest_cannot_substitute_wrong_geometry_or_an_incomplete_clip(self):
        folder = self.root / "Basalt-Steps"
        film(folder)
        with self.assertRaisesRegex(ValueError, "Unexpected frame shape"):
            self.programme.film(folder, "courtyard", "Basalt-Steps", (12, 5))
        self.probe.side_effect = ValueError("failed master checks for frame count")
        with self.assertRaisesRegex(ValueError, "frame count"):
            premiere.build(self.root)
        self.probe.side_effect = None
        frame = "frames/shot.0002.png"
        (folder / frame).write_bytes(png((16, 9)))
        # Neither failure below may be masked by a later broken frame.
        (folder / "frames/shot.0003.png").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "changed file .*shot.0002.png"):
            premiere.build(self.root)
        receipt = folder / "manifest.json"
        data = premiere.manifest(receipt)
        data["files"][frame] = premiere.file_digest(folder / frame)
        receipt.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "frame 2"):
            premiere.build(self.root)

    def test_portrait_receipts_are_bound_to_the_painting_and_both_sittings(self):
        folder = self.root / "Rebel-Muse-V"
        portrait(folder)
        receipt = folder / "Survey/survey_manifest.json"
        data = premiere.manifest(receipt)
        original = data["reference_rgb_sha256"]
        data["reference_rgb_sha256"] = "0" * 64
        receipt.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Reference differs"):
            self.programme.portrait(folder)
        data["reference_rgb_sha256"] = original
        receipt.write_text(json.dumps(data), encoding="utf8")
        (folder / "turn/manifest.json").write_text("{}", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Missing or changed file"):
            self.programme.portrait(folder)

    def test_mirror_preserves_the_two_casts_and_measures_both_hands(self):
        package = self.root / "Le-Miroir"
        archive = package / "Houdini"
        style = ["Fedora", "Loose"]
        movie = "Le-Miroir.mp4"
        clip = b"duet"
        model = b"actor"
        source = record(
            archive,
            {
                "Cast/Source.json": json.dumps(
                    {"component_sha256": hashlib.sha256(model).hexdigest()}
                ).encode(),
                "Cast/Rebel-Muse.usda": model,
            },
            component="Cast/Rebel-Muse.usda",
            clip="Touch",
            camera="/Cameras/Glass",
            styling=style,
            study="miroir",
            movie={"mp4_path": movie},
        )
        hands = [{"mesh": role + "_RightHand"} for role in ("Visitor", "Answer")]
        shot = {
            "take": "../Houdini/",
            "movie": movie,
            "styling": style,
            "size": [888, 480],
            "names": [str(i) for i in range(20)],
            "mirror": [p for h in hands for p in [h] + [{}] * 9],
            "frames": [{"marks": [0.0] * 60, "separation": 0.11}],
        }

        def show():
            record(
                package / "Rehearsal",
                {"On-Set.html": b"stage", "Le-Miroir.glb": clip, "Camera.json": json.dumps(shot).encode()},
                study="continuity",
                take="Houdini",
                page="On-Set.html",
                count=1,
                points=20,
                source_manifest_sha256=source,
                styling=style,
                glb_sha256=hashlib.sha256(clip).hexdigest(),
            )
            entry = {"size": (888, 480), "frames": [None], "files": []}
            self.programme.performance(package, entry, None, clip="Touch")
            return entry

        entry = show()
        self.assertEqual(entry["rehearsal"], "Le-Miroir/Rehearsal/On-Set.html")
        self.assertIn("Le-Miroir/Rehearsal/Le-Miroir.glb", [url for _, url in entry["files"]])
        hands[1]["mesh"] = hands[0]["mesh"]
        with self.assertRaisesRegex(ValueError, "both hands"):
            show()

    def test_garden_rejects_a_substituted_role_at_the_wipe(self):
        package = self.root / "Garden"
        archive = package / "Houdini"
        rehearsal = package / "Rehearsal"
        movie = "Poste-Restante.mp4"
        data = {
            "study": "poste",
            "turn": 49,
            "wipe": 133,
            "camera": "/Cameras/Garden",
            "movie": {"mp4_path": movie},
        }
        source = record(archive, {"Theatre.usdc": b"stage"}, **data)
        models = {role: role.encode() for role in ("Billet", "Reader", "Conjuror")}
        frames = (
            [{"active": ["Billet"]}] * 48
            + [{"active": ["Billet", "Reader"]}] * 84
            + [{"active": ["Billet", "Conjuror"]}] * 13
            + [{"active": ["Conjuror"]}] * 71
        )
        style = "Loose / Fedora"
        shot = {
            "take": "../Houdini/",
            "movie": movie,
            "size": [840, 504],
            "styling": style,
            "names": [str(i) for i in range(11)],
            "roles": {k: {} for k in models},
            "frames": [dict(q, marks=[0.0] * 33) for q in frames],
        }

        def show():
            files = {k + ".glb": v for k, v in models.items()}
            files.update({"On-Set.html": b"On set", "Camera.json": json.dumps(shot).encode()})
            record(
                rehearsal,
                files,
                study="continuity",
                take="Houdini",
                page="On-Set.html",
                count=216,
                points=11,
                source_manifest_sha256=source,
                styling=style,
                glb_sha256={k: hashlib.sha256(v).hexdigest() for k, v in models.items()},
            )
            entry = {"size": (840, 504), "frames": [None] * 216, "files": []}
            self.programme.rehearsal(package, entry, data)
            return entry

        entry = show()
        self.assertEqual(entry["rehearsal"], "Garden/Rehearsal/On-Set.html")
        self.assertEqual(sum(url.endswith(".glb") for _, url in entry["files"]), 3)
        shot["frames"][132]["active"] = ["Billet", "Reader"]
        with self.assertRaisesRegex(ValueError, "frame 133"):
            show()

    def test_stage_walk_and_directed_brim_rehearsal_use_their_own_models(self):
        from atelier import continuity

        avatar = self.root / "Muse"
        package = self.root / "Salute"
        take = package / "Houdini"
        stage = "Stage/Fedora.glb"
        source = record(avatar, {"Fedora.glb": b"hero", stage: b"stage"})
        style = "Fedora"
        portable = avatar / stage
        film = record(take, {"Cast/Source.json": json.dumps({"receipt_sha256": source}).encode()})
        self.assertEqual(
            continuity.walking_model(take, avatar, style), (portable, premiere.file_digest(portable))
        )
        changed = self.root / "Older"
        record(changed, {"Fedora.glb": b"other"})
        with self.assertRaisesRegex(ValueError, "filmed cast"):
            continuity.walking_model(take, changed, style)
        actor = {"data": premiere.manifest(avatar / "manifest.json")}
        data = {"clip": "Promenade", "styling": style, "movie": {"mp4_path": "Film.mp4"}}
        view = {"size": (888, 480), "files": [], "frames": [None]}
        camera = {
            "take": "../Houdini/",
            "movie": "Film.mp4",
            "styling": style,
            "size": view["size"],
            "names": list(range(104)),
            "frames": [{"marks": [0] * 312}],
        }
        rehearsal = package / "Rehearsal"
        items = {"Camera.json": json.dumps(camera).encode(), "On-Set.html": b"3D"}

        def check(model):
            record(
                rehearsal,
                items,
                study="continuity",
                take="Houdini",
                source_manifest_sha256=film,
                page="On-Set.html",
                count=1,
                styling=style,
                joints=104,
                glb_sha256=hashlib.sha256(model).hexdigest(),
            )
            self.programme.rehearsal(package, view, data, actor)

        check(b"stage")
        with self.assertRaisesRegex(ValueError, "Rehearsal"):
            check(b"hero")
        data["direction"] = {"salute": True}
        items["Le-Salut.glb"] = b"gesture"
        check(b"gesture")
        self.assertIn(["Directed walk · GLB", "Salute/Rehearsal/Le-Salut.glb"], view["files"])
        with self.assertRaisesRegex(ValueError, "directed walk"):
            check(b"stage")

    def test_film_rehearsal_and_fitting_room_share_the_same_cast(self):
        # Only the seam between packages needs a fixture. Frame decoding is
        # already covered by the film tests.
        avatar = self.root / "Muse #1"
        scene, model = "Rebel-Muse.hiplc", "Rebel-Muse.usda"
        viewer, movement = "Fitting-Room.html", "Parts/Promenade.usdc"
        clip = {"name": "Promenade", "start": 1, "end": 144, "fps": 24, "samples": 573}
        parts = {model: b"actor", movement: b"walk"}
        study = png((1024, 1536))
        actor_digest = record(
            avatar,
            {**parts, scene: b"scene", viewer: b"viewer", "Loose.glb": b"loose", "Fedora.glb": b"hat"},
            study="avatar",
            study_sha256=hashlib.sha256(study).hexdigest(),
            hip=scene,
            component=model,
            viewer=viewer,
            clip=clip,
            joints=104,
        )
        cast = self.programme.actor(avatar)
        package = self.root / "La-Passante"
        take = package / "Houdini"
        source = {
            "receipt_sha256": actor_digest,
            "component_sha256": premiere.file_digest(avatar / model),
            "clip": clip,
        }
        assets = {"Cast/" + name: data for name, data in parts.items()}
        assets["Cast/Source.json"] = json.dumps(source).encode()
        movie = "La-Passante.mp4"
        film_digest = record(
            take,
            assets,
            component="Cast/" + model,
            styling="Fedora",
            camera="/Cameras/Passage",
            clip="Promenade",
            movie={"mp4_path": movie},
        )
        rehearsal = package / "Rehearsal"
        shot = {
            "take": "../Houdini/",
            "movie": movie,
            "styling": "Fedora",
            "size": [888, 480],
            "frames": [{}] * 144,
            "names": [str(n) for n in range(104)],
        }
        info = {
            "study": "continuity",
            "source_manifest_sha256": film_digest,
            "take": "Houdini",
            "page": "On-Set.html",
            "styling": "Fedora",
            "count": 144,
            "joints": 104,
            "glb_sha256": premiere.file_digest(avatar / "Fedora.glb"),
        }

        def load():
            record(rehearsal, {"Camera.json": json.dumps(shot).encode(), "On-Set.html": b"3D"}, **info)
            view = {"frames": [None] * 144, "size": (888, 480), "files": []}
            self.programme.performance(package, view, cast)
            return view

        entry = load()
        self.assertEqual(entry["rehearsal"], "La-Passante/Rehearsal/On-Set.html")
        self.assertEqual(entry["avatar"], "Muse%20%231/Fitting-Room.html")
        for field in ("source_manifest_sha256", "glb_sha256"):
            with (
                self.subTest(field=field),
                patch.dict(info, {field: "older"}),
                self.assertRaisesRegex(ValueError, "Rehearsal"),
            ):
                load()
        with patch.dict(shot, {"size": [2220, 1200]}), self.assertRaisesRegex(ValueError, "camera"):
            load()
        studio = self.root / "Fittings"
        coords = {"row": 22, "edges": [80.0, 264.4], "width": 184.4}
        pose = {
            "joints": dict.fromkeys(shot["names"], (0.0, 0.0)),
            "garment": {"waist": coords, "hip": coords},
        }
        registration = {"grid": [1024, 1536], "figures": {"Standing": pose, "Walking": pose}}
        assets.update(
            {
                "Study.png": study,
                "Tailoring.png": png((64, 96)),
                "Fittings.hiplc": b"studio",
                "Notes.md": b"notes",
            }
        )

        def fitting():
            assets["Registration.json"] = json.dumps(registration).encode()
            record(
                studio,
                assets,
                study="fittings",
                width=64,
                height=96,
                camera="/Cameras/Portrait",
                scene="Fittings.hiplc",
                cast=actor_digest,
            )
            out = {"files": []}
            self.programme.fittings(studio, cast, out)
            return out["figure"]

        guide = fitting()
        self.assertEqual(guide["print"], "Fittings/Tailoring.png")
        self.assertEqual(guide["guides"][0], ["Standing", "waist", 22, 80.0, 264.4])
        self.assertEqual(guide["heads"], {})
        with patch.dict(
            pose,
            {
                "chin": 242.0,
                "bounds": [23.0, 44.0, 443.0, 1464.0],
                "joints": {"head": (238.0, 186.0), **dict.fromkeys(list(shot["names"])[1:], (0.0, 0.0))},
            },
        ):
            self.assertEqual(fitting()["heads"]["Standing"], [238.0, 44.0, 242.0, 1464.0])
            with patch.dict(pose, {"chin": 36.0}), self.assertRaisesRegex(ValueError, "head measurement"):
                fitting()
        fitting()
        refit = self.root / "Revised"
        props = {"headsize": 97.69, "rise": 3.5, "waist": -1.9, "back": 33.0, "longhem": True}
        revised = {
            **parts,
            model: b"fitted",
            scene: b"switch",
            viewer: b"studio",
            "Loose.glb": b"loose",
            "Fedora.glb": b"hat",
            "Parts/Cut.usdc": b"change",
        }

        def refitted():
            record(
                refit,
                revised,
                study="avatar",
                study_sha256=cast["data"]["study_sha256"],
                clip=clip,
                fit=props,
                source_avatar_sha256=actor_digest,
                hip=scene,
                joints=104,
                component=model,
                viewer=viewer,
            )
            return self.programme.refit(refit, cast)

        with (
            patch.dict(revised, {movement: b"unrelated"}),
            self.assertRaisesRegex(ValueError, "original parts"),
        ):
            refitted()
        alternate = refitted()
        self.assertIs(
            self.programme.select_actor(take, premiere.manifest(take / "manifest.json"), cast, alternate),
            cast,
        )
        second = self.root / "Other plate"

        def printed():
            record(
                second,
                assets,
                study="fittings",
                width=64,
                height=96,
                camera="/Cameras/Portrait",
                scene="Fittings.hiplc",
                cast=actor_digest,
                fit=props | {"offset": -8.5},
            )
            page = {"figure": guide, "files": []}
            self.programme.comparison(second, cast, alternate, page)
            return page

        with patch.dict(props, {"back": 11.0}), self.assertRaisesRegex(ValueError, "controls"):
            printed()
        page = printed()
        self.assertEqual(page["refit"]["avatar"], alternate["viewer"])
        self.assertEqual(page["refit"]["print"], "Other%20plate/Tailoring.png")
        self.assertEqual(page["figure"]["print"], "Fittings/Tailoring.png")
        with patch.dict(coords, {"width": 220}), self.assertRaisesRegex(ValueError, "section"):
            fitting()
        with (
            patch.dict(assets, {"Study.png": png((1024, 1536), 5)}),
            self.assertRaisesRegex(ValueError, "painting|painted"),
        ):
            fitting()
        (take / "Cast" / movement).write_bytes(b"other walk")
        with self.assertRaisesRegex(ValueError, "Promenade"):
            load()

        fitting()
        package.rename(self.root / "Earlier walk")
        # The character-only programme can open the two fittings before a film is ready.
        page = premiere.build(
            self.root, character=True, avatar=avatar, studio_avatar=refit, studio_print=second
        )
        self.assertEqual(page.name, "Rebel-Muse.html")
        html = page.read_text(encoding="utf8")
        payload = json.loads(html.split('id="programme">', 1)[1].split("</script>", 1)[0])
        self.assertEqual(list(payload), ["muse"])
        self.assertTrue(payload["muse"]["figureOnly"])
        self.assertEqual(payload["muse"]["refit"]["avatar"], alternate["viewer"])

    @patch.object(premiere, "verify_prints", bookends)
    def test_rotation_join_matches_the_held_cast_and_reuses_the_original_prints(self):
        move = "Parts/Promenade.usdc"
        component = "Rebel-Muse.usda"
        assets = {component: b"fitted", move: b"motion", "Parts/Cut.usdc": b"cut"}
        clip = {"name": "Promenade"}
        source = self.root / "Studio"
        digest = record(source, assets, component=component, clip=clip, fit={"rise": 3.5})
        actor = {
            "receipt": digest,
            "data": premiere.manifest(source / "manifest.json"),
            "folder": source,
            "files": [],
            "viewer": "Studio/view.html",
        }
        origin = {
            "receipt_sha256": digest,
            "component_sha256": premiere.file_digest(source / component),
            "clip": clip,
        }
        common = {
            **assets,
            "Source.json": json.dumps(origin).encode(),
            "Stage.hiplc": b"scene",
            "Foley.wav": b"silence",
            "Theatre.usdc": b"studio",
            "Turntable.mp4": b"film",
            **{f"frames/shot.{n:04d}.png": png((16, 20), n) for n in (1, 144)},
        }

        def roll(folder, view, styling, pose):
            record(
                self.root / folder,
                common,
                study="turntable",
                stem="Turntable",
                count=144,
                width=16,
                height=20,
                movie={"mp4_path": "Turntable.mp4"},
                scene="Stage.hiplc",
                camera="/Cameras/Fitting",
                detail="Hero",
                fit=actor["data"]["fit"],
                view=view,
                styling=styling,
                pose=pose,
            )

        join = self.programme.in_the_round
        roll("Revolution", "figure", "Fedora", 61.5)
        self.assertIsNone(join(actor))
        roll("Coiffure", "hair", "Loose", 61.5)
        with self.assertRaisesRegex(ValueError, "held pose"):
            join(actor)
        roll("Coiffure", "hair", "Loose", 118.0)
        with patch.object(premiere, "encode_plates") as encoder:
            encoder.side_effect = lambda _, path, *args, **opts: path.write_bytes(b"both")
            joined = join(actor)
            self.assertEqual(joined["size"], (32, 20))
            self.assertEqual(joined["frames"][-1], "Revolution/frames/shot.0144.png")
            self.assertEqual(joined["mate"][-1], "Coiffure/frames/shot.0144.png")
            self.assertEqual(join(actor), joined)
            encoder.assert_called_once()
            self.assertEqual(encoder.call_args.kwargs["partner"], self.root / "Coiffure")
            (self.root / joined["movie"]).write_bytes(b"wrong film")
            with self.assertRaisesRegex(ValueError, "changed file"):
                join(actor)
            (self.root / "Coiffure" / move).write_bytes(b"other pose")
            with self.assertRaisesRegex(ValueError, "Promenade"):
                join(actor)

    def test_tour_follows_subclips_into_their_original_rehearsals(self):
        from showcases import muse_cut

        assemblies = {}
        takes = {}
        for key, (name, _, _) in muse_cut.REELS.items():
            takes[key] = record(self.root / name / "Houdini", {"Stage.hiplc": key.encode()})
            assemblies[key] = {"frames": [None] * 360, "rehearsal": key + "/On-Set.html"}
        camera = {
            "size": [2280, 1368],
            "names": ["Centre", "Left eye", "Right eye"],
            "frames": [{"marks": [1140, 684, 1, 1090, 684, 1, 1190, 684, 1]}] * 216,
        }
        assemblies["poste"]["centres"] = muse_cut.detail_path("poste", camera)
        script = list(muse_cut.plan())
        for cut in script:
            key = cut["key"]
            name = muse_cut.REELS[key][0]
            cut.update(directory=f"../../{name}/Houdini", manifest_sha256=takes[key])
        path = self.root / muse_cut.STEM / "Houdini"

        def project():
            sheet = {"fps": 24, "size": muse_cut.SIZE, "shots": script}
            record(path, {"Cuts.json": json.dumps(sheet).encode()}, avatar_sha256="studio", sound={})
            film = {"files": []}
            with patch.object(self.programme, "film", return_value=film):
                return self.programme.tour({"receipt": "studio"}, assemblies)

        view = project()
        self.assertTrue(view["foleyOnly"])
        self.assertEqual(len(view["centres"]), 792)
        self.assertIsNone(view["centres"][47])
        self.assertAlmostEqual(view["centres"][95][1], (576 - 82) / 1024)
        self.assertAlmostEqual(view["centres"][96][1], (576 - 24) / 1024)

        def local(f):
            item = next(s for s in view["stages"] if s["first"] <= f <= s["last"])
            return item["key"], f - item["first"] + item["source"]

        self.assertEqual(local(375), ("passante", 39))
        self.assertEqual(local(376), ("encore", 160))
        self.assertEqual(local(522), ("encore", 294))
        self.assertEqual(local(745), ("sourire", 49))
        self.assertEqual(local(792), ("sourire", 96))
        # A replacement has to supply both halves, hashes, the same
        # frame addresses and the actual close-up target in the viewer.
        key, name = muse_cut.source_for("sourire", sculpt=True)
        changed = record(self.root / name / "Houdini", {"Stage.hiplc": b"refit"})
        assemblies[key] = {
            "frames": [None] * 96,
            "rehearsal": key + "/On-Set.html",
            "centres": [[0.62, 0.39]] * 96,
        }
        for cue in (script[0], script[-1]):
            cue.update(directory=f"../../{name}/Houdini", manifest_sha256=changed)
            if cue is script[0]:
                with self.assertRaisesRegex(ValueError, "source frame"):
                    project()
        view = project()
        self.assertEqual(local(1), ("visage", 1))
        self.assertEqual(local(754), ("visage", 58))
        self.assertEqual(local(792), ("visage", 96))
        self.assertAlmostEqual(view["centres"][753][0], (0.62 * 1926 - 3) / 1920)
        # A correct digest alone cannot establish the selected gesture.
        script[4]["source"] += 1
        with self.assertRaisesRegex(ValueError, "source frame"):
            project()

    def test_fil_rouge_carries_the_camera_marks_and_rejects_a_changed_cast(self):
        picture = premiere.muse_cut.FIL
        script = list(premiere.muse_cut.plan(picture))
        entries = {}
        for cut in script:
            key = cut["key"]
            name = picture.reels[key][0]
            stamp = record(self.root / name / "Houdini", {"Stage.hiplc": key.encode()})
            cut.update(directory=f"../../{name}/Houdini", manifest_sha256=stamp)
            paper = key == "papillon"
            tracks = {
                "labels": ["Right heel", "Index nail"] if paper else ["Right heel"],
                "links": [[0, 1]] if paper else [],
                "samples": [
                    [[f, 280, 1.3], [350, 130]] if paper else [[f, 340, 0.2]] for f in range(1, 145)
                ],
            }
            entries[key] = {
                "frames": [None] * 144,
                "casting": name + "/Casting.html",
                "entrances": [{"player": "Muse", "first": 1, "last": 144}],
                "size": (3200, 1600) if paper else picture.size,
                "centres": [[0.47, 0.27]] * 144,
                "survey": tracks,
            }
        path = self.root / picture.stem / "Houdini"
        sheet = {"fps": 24, "size": picture.size, "shots": script}
        record(
            path,
            {"Cuts.json": json.dumps(sheet).encode(), "Sound.json": b"{}"},
            avatar_sha256="studio",
            sound={},
        )
        with patch.object(self.programme, "film", side_effect=lambda *a, **kw: {"files": []}):
            work = self.programme.tour({"receipt": "studio"}, entries, picture=picture)
            self.assertEqual(work["centres"], [[0.47, 0.27]] * 360)
            samples = work["survey"]["samples"]
            self.assertEqual(work["survey"]["links"], [[0, 1]])
            self.assertEqual(samples[114], [[115, 340, 0.2], None])
            # Coordinates are in the new gate. The third component stays in millimetres.
            self.assertEqual(samples[115], [[16.2, 168, 1.3], [210, 78]])
            self.assertEqual(samples[192][0], [62.4, 168, 1.3])
            self.assertEqual(samples[233], [[18, 340, 0.2], None])
            self.assertEqual(samples[-1], [[144, 340, 0.2], None])
            record(self.root / "Le-Papillon" / "Houdini", {"Stage.hiplc": b"recast"})
            with self.assertRaisesRegex(ValueError, "source frame.*papillon"):
                self.programme.tour({"receipt": "studio"}, entries, picture=picture)

    def test_hero_download_and_animation_match_the_stage_fitting(self):
        source = {
            "url": "La-Compagnie/Casting.html",
            "receipt": "native",
            "cards": [{"key": "Muse", "name": "Rebel Muse", "height": 177.97}],
            "data": {
                "files": {"Muse.usdc": "walk"},
                "players": {"Muse": {"layer": "Muse.usdc", "fit_sha256": "tailored"}},
            },
        }
        self.assertNotIn("hero", casting_room.combine([source])[0])
        actor = {
            "name": "Rebel Muse",
            "layer_sha256": "walk",
            "fit_sha256": "tailored",
            "glb": {"file": "Actor-Muse.glb", "detail": "Hero", "skin_size": 8192, "joints": 104},
        }
        header = {
            "study": "cast-models",
            "company_sha256": "native",
            "viewer": "Casting.html",
            "players": {"Muse": actor},
        }
        card = dict(source["cards"][0], size=4, pages=1, sha256=hashlib.sha256(b"hero").hexdigest())

        def read():
            page = '<script type="application/json" id="players">' + json.dumps([card]) + "</script>"
            record(
                self.root / "La-Compagnie-Hero",
                {
                    "Casting.html": page.encode(),
                    "Cards/1/1.js": b"card",
                    "Players/Actor-Muse.glb": b"hero",
                },
                **header,
            )
            return self.programme.cast_models("La-Compagnie", "Hero", source)

        source["hero"] = read()
        item = casting_room.combine([source])[0]
        self.assertEqual(item["index"], "La-Compagnie/Cards/1/")
        self.assertEqual(item["hero"]["index"], "La-Compagnie-Hero/Cards/1/")
        self.assertEqual(item["hero"]["download"], "La-Compagnie-Hero/Players/Actor-Muse.glb")
        self.assertEqual(item["hero"]["pages"], 1)
        self.assertEqual(item["hero"]["skinSize"], 8192)
        for mapping, k, v in [
            (header, "company_sha256", "unrelated"),
            (actor, "layer_sha256", "other walk"),
            (actor, "fit_sha256", "other player"),
            (card, "height", 155),
            (actor["glb"], "detail", "Stage"),
            (actor["glb"], "skin_size", 1234),
        ]:
            with self.subTest(k=k), patch.dict(mapping, {k: v}), self.assertRaisesRegex(ValueError, "Hero"):
                read()

    def test_theatre_registers_each_dolly_with_its_native_actor_and_shoot(self):
        self.assertIsNone(self.programme.theatre([]))
        a, b, c = (hashlib.sha256(code).hexdigest() for code in (b"A", b"B", b"C"))
        appearances = {"A": {"layer": "a.usdc"}, "B": {"layer": "b.usdc"}, "C": {"layer": "c.usdc"}}
        casts = [{"data": {"players": appearances, "files": {"a.usdc": a, "b.usdc": b, "c.usdc": c}}}]
        paths = {b: [[2, 1, 0, 0, 0, 0, 45]] * 144, a: [[1, 1, 0, 0, 0, 0, 42]] * 144}
        room = self.root / "Theatre"
        theatre = b"room"
        glb = {"file": "Theatre.glb", "size": 4, "pages": 1, "sha256": hashlib.sha256(theatre).hexdigest()}

        def publish():
            record(
                room,
                {"Cards/1.js": b"card", "Theatre.glb": theatre, "Dolly.json": json.dumps(paths).encode()},
                glb=glb,
                study="theatre",
                count=144,
                players=2,
                source_sha256=a,
            )

        publish()
        rehearsal = self.programme.theatre(casts)
        self.assertEqual(rehearsal["cameras"], [paths[a], paths[b], None])
        self.assertEqual(rehearsal["index"], "Theatre/Cards/")
        self.assertEqual(rehearsal["download"], "Theatre/Theatre.glb")
        # A glasshouse uses the same actors and clock. The eighth
        # value is signed lead room, and can cross zero during the turn.
        daylight = {b: [row + [-0.061] for row in paths[b]]}

        def solo(venue="garden", rails=daylight):
            study, folder = premiere.SETS[venue]
            name = folder + ".glb"
            record(
                self.root / folder,
                {"Cards/1.js": b"card", name: theatre, "Dolly.json": json.dumps(rails).encode()},
                glb=dict(glb, file=name),
                study="theatre",
                set=study,
                count=144,
                players=1,
                source_sha256=b,
            )

        # Keep both contact solves on the same performer even in a partial roster.
        camera = [step + [0, 1.37, 2.4, 2.78] for step in daylight[b]]
        solo("passage", {b: {"Stage": camera, "Hero": camera}})
        paper = self.programme.theatre(casts, venue="passage")
        self.assertEqual(paper["layers"], [a, b, c])
        self.assertEqual(paper["cameras"][1]["Stage"][103][-1], 2.78)
        solo("passage", {b: {"Hero": camera}})
        with self.assertRaisesRegex(ValueError, "Both fittings"):
            self.programme.theatre(casts, venue="passage")

        solo()
        window = self.programme.theatre(casts, venue="garden")
        self.assertEqual(window["cameras"], [None, daylight[b], None])
        self.assertEqual(window["download"], "Glasshouse/Glasshouse.glb")
        daylight[b][57].pop()
        solo()
        with self.assertRaisesRegex(ValueError, "camera"):
            self.programme.theatre(casts, venue="garden")
        daylight[b][57].append(0.0)
        solo()
        record(self.root / "La-Verriere" / "Houdini", {"Backstage.usdc": b"A"})
        with self.assertRaisesRegex(ValueError, "different sets"):
            self.programme.theatre(casts, venue="garden")
        (room / "Dolly.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "changed file"):
            self.programme.theatre(casts)
        paths[b][28] = [2, 1, 0, 0, 0, 0, 0]
        publish()
        with self.assertRaisesRegex(ValueError, "camera"):
            self.programme.theatre(casts)
        paths[b][28] = paths[b][0]
        publish()
        film = self.root / "Le-Relais" / "Houdini"
        record(film, {"Backstage.usdc": b"A"})
        self.assertEqual(self.programme.theatre(casts), rehearsal)
        record(film, {"Backstage.usdc": b"different"})
        with self.assertRaisesRegex(ValueError, "different sets"):
            self.programme.theatre(casts)

    def test_cast_payload_cannot_expand_template_words_or_close_a_script(self):
        with patch.object(casting_room.muse_viewer, "bundle_script", return_value="@@THEATRE@@"):
            page = casting_room.write_page(
                self.root, [{"name": "</script>@@THEATRE@@"}], self.root, theatre={"note": "@@PLAYERS@@"}
            )
        text = (self.root / page).read_text(encoding="utf8")
        self.assertIn(r"\u003c/script>@@THEATRE@@", text)
        self.assertIn('{"note":"@@PLAYERS@@"}', text)
        self.assertIn("<script>@@THEATRE@@</script>", text)

    def test_combined_roster_preserves_each_recording_and_local_card_number(self):
        first = {"url": "La-Compagnie/Casting.html", "cards": [{"key": "Muse"}, {"key": "Anais"}]}
        second = {"url": "Spectrum/Casting.html", "cards": [{"key": "Muse"}, {"key": "Lou"}]}
        joint = casting_room.combine([first, second])
        self.assertEqual([p["key"] for p in joint], ["Muse", "Anais", "Muse-2", "Lou"])
        self.assertEqual(joint[2]["index"], "Spectrum/Cards/1/")
        self.assertEqual(joint[2]["download"], "Spectrum/Players/Actor-Muse.glb")
        self.assertEqual(joint[1]["index"], "La-Compagnie/Cards/2/")
        self.assertEqual(second["cards"][0], {"key": "Muse"})

    def test_landmarks_follow_visible_roles_and_the_numbered_camera_gate(self):
        camera = {
            "size": [320, 180],
            "names": ["Reader · Left iris", "Reader · Incisor", "Visitor · Chin", "Reader · eye.L"],
            "frames": [
                {"active": [name], "marks": [160.0132, 117.586, 1.3, 320, 34, 1.8, 8, 91, 1.7, 1, 2, 3]}
                for name in ("Reader", "Visitor")
            ],
        }
        chart = premiere.muse_marks.survey("smile", camera)
        self.assertEqual(chart["labels"], camera["names"][:3])
        self.assertEqual(chart["samples"], [[[160.01, 117.59], None, None], [None, None, [8, 91]]])
        camera["frames"][0]["marks"][2] = -1
        self.assertIsNone(premiere.muse_marks.survey("smile", camera)["samples"][0][0])

    @patch.object(premiere, "verify_prints", bookends)
    def test_each_entrance_returns_to_the_photographed_actor(self):
        name = "La-Compagnie"
        folder = self.root / name
        base = self.root / "Tailored"
        release = record(base, {"Rebel-Muse.usdz": b"body"})
        keys = ("Muse", "Anais", "Maurice", "Esther", "Lou")
        players = {}
        cards = []
        props = {
            "Company/Rebel-Muse.usdz": b"body",
            "Company/manifest.json": (base / "manifest.json").read_bytes(),
            "Company/Anatomy.usdc": b"sculpt",
            "Cast.usda": b"assembly",
            "Measurements.json": json.dumps([{"role_id": key} for key in keys]).encode(),
        }
        desk = {"Casting.hiplc": b"cast", "Notes.md": b"measurements"}
        for i, key in enumerate(keys, 1):
            stem = f"Actor-{key}"
            layer = f"Players/{stem}.usdc"
            props[layer] = key.encode()
            model = f"{stem}.glb"
            payload = b"glb" + key.encode()
            players[key] = {"name": key, "layer": layer, "glb": {"file": model, "joints": 104}}
            desk[f"Players/{model}"] = payload
            desk[f"Cards/{i}/1.js"] = b"card"
            cards.append(
                {
                    "key": key,
                    "name": key,
                    "pages": 1,
                    "size": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )

        def prepare():
            desk["Casting.html"] = (
                '<script type="application/json" id="players">' + json.dumps(cards) + "</script>"
            ).encode()
            return record(
                folder,
                {**props, **desk},
                study="cast",
                viewer="Casting.html",
                asset="Cast.usda",
                scene="Casting.hiplc",
                component_sha256=release,
                players=players,
                structure="Company/Anatomy.usdc",
            )

        receipt = prepare()
        company = self.programme.casting(name)
        self.assertEqual(company["url"], "La-Compagnie/Casting.html")
        self.assertEqual(company["receipt"], receipt)
        # A studio can join two sealed rosters away from the shoot,
        # with just the component receipts inside the portable copies.
        studio = self.root / "Promenade"
        shutil.copytree(folder, studio / "Studio")
        shutil.copytree(folder, studio / "Second cast")
        modules = self.root / "fixture"
        with patch.object(casting_room.muse_viewer, "bundle_script", return_value=""):
            page = premiere.audition(studio, ["Studio", "Second cast"], modules)
            self.assertEqual(page, studio / "Casting.html")
            original = page.read_text(encoding="utf8")
            rows = json.loads(original.partition('id="players">')[2].partition("</script>")[0])
            self.assertEqual([rows[k]["key"] for k in (0, 5)], ["Muse", "Muse-2"])
            self.assertEqual(rows[5]["index"], "Second%20cast/Cards/1/")
            self.assertEqual(rows[5]["download"], "Second%20cast/Players/Actor-Muse.glb")
            with self.assertRaises(ValueError):
                premiere.audition(studio, ["../La-Compagnie"], modules)
            (studio / "Studio" / "Cards/1/1.js").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                premiere.audition(studio, ["Studio"], modules)
            self.assertEqual(page.read_text(encoding="utf8"), original)
        archive = self.root / "Le-Relais" / "Houdini"
        film(archive, "Le-Relais", "relais", (40, 20), ends_only=True)
        path = archive / "manifest.json"
        data = json.loads(path.read_bytes())
        recorded = {k: (archive / k).read_bytes() for k in data.pop("files")}
        recorded.update(props)
        recorded.update(
            {
                "Cast.json": (folder / "manifest.json").read_bytes(),
                "Backstage.usdc": b"set",
                "shoot.json": b"clock",
                **{f"Pass{i}.usda": b"entrance" for i in range(1, 7)},
            }
        )
        order = (*keys, keys[0])
        data.update(
            cast_sha256=receipt,
            component_sha256=release,
            detail="Hero",
            camera="/Cameras/Dolly",
            entrances=[
                {"first": 1 + i * 24, "last": (i + 1) * 24, "player": k} for i, k in enumerate(order)
            ],
            players=order,
            centres=[[0.53, 0.41]] * 144,
            blocking="Blocking.json",
        )
        marks = [21.2, 8.2, 4.1] * 110
        row = {"marks": marks, "world": [0.1, 0.0012, -0.4] * 110}
        survey = {
            "size": [40, 20],
            "names": [
                "root",
                "neck01",
                *[str(k) for k in range(102)],
                "sole.L",
                "sole.R",
                "heel.L",
                "heel.R",
                "gaze.L",
                "gaze.R",
            ],
            "frames": [dict(row, player=order[i // 24]) for i in range(144)],
        }
        tracked = json.dumps(survey).encode()
        recorded[data["blocking"]] = tracked
        recorded["shoot.json"] = json.dumps(
            dict(data, inputs={"Blocking.json": hashlib.sha256(tracked).hexdigest()})
        ).encode()
        record(archive, recorded, **data)
        entry = self.programme.relay(company)
        self.assertEqual([x["name"] for x in entry["entrances"]], list(order))
        self.assertEqual(len(entry["frames"]), len(entry["centres"]))
        self.assertEqual(entry["casting"], company["url"])
        self.assertEqual(entry["survey"]["samples"][39][2], [21.2, 8.2, 1.2])
        self.assertEqual(entry["survey"]["links"], [[0, 1]])
        self.assertEqual(entry["survey"]["labels"][2], "Left sole")

        # A solo uses the same cast contract and one continuous survey.
        # It has no isolated curtain passes to publish or validate.
        def solo_take(study):
            stem = premiere.muse_cut.STILLS[study][0]
            day = self.root / stem / "Houdini"
            film(day, stem, study, (40, 20), ends_only=True)
            solo = json.loads((day / "manifest.json").read_bytes())
            items = {k: (day / k).read_bytes() for k in solo.pop("files")}
            for k in ("component_sha256", "cast_sha256", "camera", "detail", "centres", "blocking"):
                solo[k] = data[k]
            solo.update(players=[keys[0]], entrances=[{"first": 1, "last": 144, "player": keys[0]}])
            names = survey["names"][:]
            if study == "papillon":
                names[104:104] = premiere.muse_marks.PAPER
            elif study == "secret":
                names[104:104] = premiere.muse_marks.REACTION
                items["source/atelier/secret_set.py"] = b"surface"
                solo.update(samples=64, houdini="22")
            point = {k: v[:3] * len(names) for k, v in row.items()}
            one = dict(survey, names=names, frames=[dict(point, player=keys[0]) for _ in range(144)])
            payload = json.dumps(one).encode()
            items.update(props)
            items.update(
                {
                    "Cast.json": recorded["Cast.json"],
                    "Backstage.usdc": b"glass",
                    "Blocking.json": payload,
                    "shoot.json": json.dumps(
                        dict(solo, inputs={"Blocking.json": hashlib.sha256(payload).hexdigest()})
                    ).encode(),
                }
            )
            record(day, items, **solo)
            return items, one, solo

        _, butterfly, shoot = solo_take("papillon")
        scene = self.programme.relay(company, study="papillon")
        self.assertIn("Paper keel", scene["survey"]["labels"])
        self.assertIn("Left wing", scene["survey"]["labels"])
        with self.assertRaisesRegex(ValueError, "fingernail at frame 104"):
            # Move the keel independently of the finger during the held pose.
            offset = butterfly["names"].index("Paper keel") * 3
            sample = butterfly["frames"][103]
            world = sample["world"][:]
            world[offset] += 0.0002
            sample["world"] = world
            premiere.muse_marks.relay(butterfly, shoot)

        secret, gesture, shot = solo_take("secret")
        photo = "frames/shot.0083.png"
        for key in premiere.muse_cut.SURFACES:
            record(
                self.root / ("Le-Secret-" + key.capitalize()),
                {photo: png((40, 20))},
                frames=[83],
                source_shoot_sha256=hashlib.sha256(secret["shoot.json"]).hexdigest(),
                finish_source_sha256=hashlib.sha256(b"surface").hexdigest(),
                component_sha256=release,
                finish="CloseUp",
                take="secret",
                surface=key,
                width=40, height=20, samples=64, houdini="22",
            )
        view = self.programme.relay(company, study="secret")
        self.assertEqual(view["surfaces"]["bare"][83], "Le-Secret-Bare/" + photo)
        self.assertIn("Left upper lid", view["survey"]["labels"])
        with self.assertRaisesRegex(ValueError, "held smile at frame 83"):
            lower = gesture["names"].index("Lower lip") * 3
            frame = gesture["frames"][82]
            frame["world"] = frame["world"][:]
            frame["world"][lower + 1] -= .0001
            premiere.muse_marks.relay(gesture, shot)

        items, _, _ = solo_take("verriere")
        plate = self.root / "La-Verriere-Stills"
        frame = "frames/shot.0061.png"
        record(
            plate,
            {frame: png((3840, 1920))},
            frames=[61],
            source_shoot_sha256=hashlib.sha256(items["shoot.json"]).hexdigest(),
            component_sha256=release,
            finish="CloseUp",
            take="verriere",
        )
        solo_film = self.programme.relay(company, study="verriere")
        self.assertEqual(solo_film["stillSize"], (3840, 1920))
        self.assertEqual(solo_film["stills"], {61: "La-Verriere-Stills/" + frame})
        self.assertIn("Glasshouse 061 · 3840 × 1920", dict(solo_film["files"]))
        with self.assertRaisesRegex(ValueError, "Different take"):
            self.programme.print_set(
                plate,
                shot=hashlib.sha256(recorded["shoot.json"]).hexdigest(),
                release=release,
                take="verriere",
            )
        self.assertEqual(solo_film["entrances"][0]["last"], 144)
        self.assertEqual(solo_film["survey"]["samples"][143][2], [21.2, 8.2, 1.2])
        with self.assertRaisesRegex(ValueError, "cast does not belong"):
            self.programme.relay(dict(company, receipt="later cast"), study="verriere")
        current = dict(company, receipt="later cast", url="Casting.html")
        with patch.object(self.programme, "casting", return_value=company) as fitting:
            replay = self.programme.relay(current, study="verriere")
            fitting.assert_called_once_with("La-Verriere-Cast/Studio", independent=True)
            self.assertEqual(replay["casting"], company["url"])
        archived = dict(company, files=[], hero={"url": "original"})
        garden = {"cameras": [True] * len(archived["cards"]), "download": "Gallery.glb"}
        with (
            patch.dict(self.programme.rooms, {"Casting.html": ([current], {})}),
            patch.object(self.programme, "casting", return_value=archived),
            patch.object(self.programme, "theatre", return_value=garden) as stage,
        ):
            replay = self.programme.relay(current, study="verriere")
            stage.assert_called_once_with([archived], prefix="La-Verriere-Cast", venue="garden")
            self.assertEqual(replay["fitting"], {"view": "garden", "hero": True})
            self.assertEqual(replay["casting"], "La-Verriere-Casting.html")
            casts, stages = self.programme.rooms[replay["casting"]]
            self.assertEqual(casts[0]["url"], company["url"])
            self.assertEqual(stages, {"garden": garden})
            self.assertEqual(current["url"], "Casting.html")
        with (
            patch.object(self.programme, "casting", return_value=current),
            self.assertRaisesRegex(ValueError, "cast does not belong"),
        ):
            self.programme.relay(company, study="verriere")
        with (
            patch.dict(survey["frames"][24], player=keys[0]),
            self.assertRaisesRegex(ValueError, "frame 25"),
        ):
            premiere.muse_marks.relay(survey, data)
        with (
            patch.dict(survey["frames"][41], marks=marks[:-3] + [21.4, 8.2, 4.1]),
            self.assertRaisesRegex(ValueError, "frame 42"),
        ):
            premiere.muse_marks.relay(survey, data)
        info = json.loads(path.read_bytes())
        info["entrances"][3]["first"] -= 1
        path.write_text(json.dumps(info), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "change of player"):
            self.programme.relay(company)
        info["entrances"][3]["first"] += 1
        info["centres"][40] = [0.21, 0.62]
        path.write_text(json.dumps(info), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "recorded by the camera"):
            self.programme.relay(company)
        recorded[layer] = b"earlier face"
        record(archive, recorded, **data)
        with self.assertRaisesRegex(ValueError, "different fitting"):
            self.programme.relay(company)
        for field in ("index", "download", "hero"):
            cards[0][field] = "../mismatch/"
            prepare()
            with self.assertRaisesRegex(ValueError, "player menu"):
                self.programme.casting(name)
            del cards[0][field]
        cards[-1]["sha256"] = cards[0]["sha256"]
        prepare()
        with self.assertRaisesRegex(ValueError, "mismatched fitting"):
            self.programme.casting(name)

    @patch.object(premiere, "verify_prints", bookends)
    def test_short_films_bind_each_glb_to_the_same_actor_and_exposure_clock(self):
        actor = {"receipt": "studio"}
        for study, stem, count, size, cast, kind, model in (
            ("smile", "Le-Sourire", 96, (36, 20), ["Reader", "Conjuror"], "pair", "Close-Up"),
            ("bleue", "Heure-Bleue", 144, (40, 20), ["Promenade"], "passage", "Tailored"),
        ):
            with self.subTest(study=study):
                company = {"Rebel-Muse.usdz": b"actor"}
                extra = {}
                if study == "smile":
                    company["La-Doublure.usdc"] = b"stage"
                else:
                    extra.update({"Arcade.usdc": b"set", "Sound.json": b"steps"})
                folder = self.root / model
                receipt = record(folder, company, finish="CloseUp", tieFit="Fitted" if extra else None)
                archive = self.root / stem / "Houdini"
                film(archive, stem, study, size, count=count, ends_only=True)
                data = json.loads((archive / "manifest.json").read_bytes())
                files = data["files"]
                for path, value in {
                    **extra,
                    **{"Company/" + key: payload for key, payload in company.items()},
                    "Company/manifest.json": (folder / "manifest.json").read_bytes(),
                    "shoot.json": b"sealed clock",
                }.items():
                    output = archive / path
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(value)
                    files[path] = hashlib.sha256(value).hexdigest()
                data.update(avatar_sha256="studio", component_sha256=receipt, finish="CloseUp")
                (archive / "manifest.json").write_text(json.dumps(data), encoding="utf8")
                pack = self.root / (stem + "-Stage")
                asset = stem + ".glb"
                release = {
                    "study": kind,
                    "asset": asset,
                    "shoot_sha256": files["shoot.json"],
                    "component_sha256": receipt,
                    "count": count,
                    "fps": 24,
                    "roles": cast,
                    "detail": "Stage",
                    "skin_size": 2048,
                    "camera": "Dolly",
                    "samples": count * 3,
                }
                payloads = {asset: b"scene", "Notes.md": b"notes"}
                record(pack, payloads, **release)
                if study == "bleue":
                    photo = self.root / (stem + "-Stills")
                    name = "Heure-Bleue-143.png"
                    image = {name: png((3840, 1920))}
                    record(
                        photo,
                        image,
                        source_shoot_sha256=files["shoot.json"],
                        component_sha256=receipt,
                        finish="CloseUp",
                        take=study,
                    )
                entry = self.programme.short(actor, study)
                self.assertEqual(len(entry["frames"]), count)
                self.assertIn(f"{stem}-Stage/{asset}", dict(entry["files"]).values())
                if study == "bleue":
                    self.assertIn("Arcade · USD", dict(entry["files"]))
                    self.assertEqual(entry["stills"], {143: f"{stem}-Stills/{name}"})
                    self.assertEqual(entry["stillSize"], (3840, 1920))
                    record(pack, payloads, **dict(release, samples=144))
                    with self.assertRaisesRegex(ValueError, "GLB"):
                        self.programme.short(actor, study)
                if study == "smile":
                    refit = self.root / "Le-Sourire-Refit"
                    shutil.copytree(archive, refit / "Houdini")
                    with self.assertRaisesRegex(ValueError, "own fitted head"):
                        self.programme.short(actor, study, refit=True)
                    head = "Company/Anatomy.usdc"
                    (refit / "Houdini" / head).write_bytes(b"revision")
                    data["structure"] = head
                    files[head] = hashlib.sha256(b"revision").hexdigest()
                    (refit / "Houdini" / "manifest.json").write_text(json.dumps(data), encoding="utf8")
                    revision = self.programme.short(actor, study, refit=True)
                    self.assertTrue(revision["frames"][57].startswith("Le-Sourire-Refit/"))
                    self.assertNotIn(f"{stem}-Stage/{asset}", dict(revision["files"]).values())
                    # Both sittings have the same title. Only the revised cast belongs on this set.
                    revised = self.root / f"{stem}-Refit-Stage"
                    record(revised, {**payloads, asset: b"revised pair"}, **release)
                    camera = {
                        "take": "../Houdini/",
                        "movie": data["movie"]["mp4_path"],
                        "size": size,
                        "styling": "Loose / Fedora",
                        "pair": True,
                        "silent": True,
                        "loop": True,
                        "names": list(range(26)),
                        "studio": dict.fromkeys(cast),
                        "frames": [{"active": cast, "marks": [0] * 78}] * count,
                    }
                    for models in (revised, pack):
                        record(
                            refit / "Rehearsal",
                            {"Camera.json": json.dumps(camera).encode(), "On-Set.html": b"pair"},
                            study="continuity",
                            take="Houdini",
                            page="On-Set.html",
                            source_manifest_sha256=premiere.file_digest(refit / "Houdini/manifest.json"),
                            count=count,
                            styling=camera["styling"],
                            points=26,
                            surface_points=20,
                            ensemble_sha256=premiere.file_digest(models / "manifest.json"),
                            glb_sha256={"model": premiere.file_digest(models / asset)},
                        )
                        if models == revised:
                            shown = self.programme.short(actor, study, refit=True)
                            self.assertIn(f"{stem}-Refit-Stage/{asset}", dict(shown["files"]).values())
                            self.assertEqual(shown["rehearsal"], "Le-Sourire-Refit/Rehearsal/On-Set.html")
                        else:
                            with self.assertRaisesRegex(ValueError, "filmed cast"):
                                self.programme.short(actor, study, refit=True)
                record(pack, payloads, **dict(release, shoot_sha256="other"))
                with self.assertRaisesRegex(ValueError, "GLB"):
                    self.programme.short(actor, study)

        with self.assertRaisesRegex(ValueError, "Different take"):
            self.programme.print_set(self.root / "Heure-Bleue-Stills", shot="other", take="bleue")

    def test_close_ups_pair_by_exposure_and_favour_the_larger_matching_print(self):
        library = record(self.root / "Repertoire", {"Repertoire.usda": b"library"})
        issue = record(
            self.root / "Close-Up",
            {"Rebel-Muse.usdz": b"actor", "Notes.md": b"guide"},
            study="component",
            asset="Rebel-Muse.usdz",
            finish="CloseUp",
            avatar_sha256="studio",
            repertoire_sha256=library,
            source_shoot_sha256="original",
        )
        record(
            self.root / "Studies/Close-Up",
            {"F072.png": b"a", "F240.png": b"b"},
            component_sha256=issue,
            source_shoot_sha256="original",
            frames=[240, 72],
            finish="CloseUp",
        )
        folder = self.root / "Close-Up-Stills"

        def issue_print(receipt):
            record(
                folder,
                {"La-Doublure-072.png": b"large"},
                component_sha256=receipt,
                source_shoot_sha256="new",
                take="doublure",
                finish="CloseUp",
            )

        actor, roles = {"receipt": "studio"}, {"stills": {72: "front.png"}, "player": "layout.html"}
        issue_print(issue)
        with patch.object(premiere, "image_size", side_effect=[(3888, 2160), (2484, 1380)]):
            result = self.programme.detail(actor, roles)
        self.assertEqual(
            result["frames"], ["Close-Up-Stills/La-Doublure-072.png", "Studies/Close-Up/F240.png"]
        )
        self.assertEqual(result["exposures"], [72, 240])
        self.assertEqual(result["filmed"], ["front.png", None])
        self.assertEqual(result["original"], "layout.html")
        issue_print("another")
        with self.assertRaisesRegex(ValueError, "studio prints"):
            self.programme.detail(actor, roles)

    def test_portable_set_and_rehearsal_belong_to_the_shown_actor(self):
        actor = {"receipt": "current"}
        source = self.root / "Repertoire" / "manifest.json"
        library = record(source.parent, {"Repertoire.usda": b"library"})
        folder = self.root / "Component"
        role = "Rebel-Muse.usdz"
        record(
            folder,
            {role: b"actor", "Notes.md": b"guide", "La-Doublure.usdc": b"stage"},
            study="component",
            asset=role,
            avatar_sha256="current",
            repertoire_sha256=library,
            scene="La-Doublure.usdc",
            source_shoot_sha256="set",
        )
        record(
            self.root / "Studio-Layout",
            {"Camera.json": json.dumps({"foley_sha256": "mix", "size": [2160, 1200]}).encode()},
            source_shoot_sha256="set",
            glb_sha256={"model": "rig"},
        )

        def issue(mix):
            record(
                self.root / "Rushes",
                {"La-Doublure-Rehearsal.mp4": b"mp4"},
                manifest="Rushes.json",
                source_shoot_sha256="set",
                model_sha256={"model": "rig"},
                source_mix_sha256=mix,
                camera_grid=[2160, 1200],
            )

        issue("mix")
        entry = {"files": []}
        with patch.object(premiere, "inspect_master"):
            self.programme.studio_files(actor, source, entry)
        self.assertEqual(entry["files"][0][1], "Component/Rebel-Muse.usdz")
        self.assertEqual(entry["rushes"], "Rushes/La-Doublure-Rehearsal.mp4")
        issue("earlier")
        with self.assertRaisesRegex(ValueError, "mix"):
            self.programme.studio_files(actor, source, {"files": []})
        (folder / role).write_bytes(b"another")
        with self.assertRaisesRegex(ValueError, "changed file"):
            self.programme.studio_files(actor, source, {"files": []})

    def test_performance_pairs_follow_the_actual_shot_and_share_the_studio_cast(self):
        folder = self.root / "Repertoire"
        actor = {"receipt": "Studio"}
        plays = ("Reader", "Conjuror", "Salute", "Bookmark", "Visitor", "Answer")
        files = {"Repertoire.usda": b"actor", "Repertoire.hiplc": b"scene"}
        for role in plays:
            files["Acting/" + role + ".usdc"] = role.encode()
            files["Prints/" + role + ".png"] = png((16, 20))
        take = self.root / "Film"
        record(take, {"Theatre.usdc": b"camera"})
        record(
            folder,
            files,
            study="repertoire",
            scene="Repertoire.hiplc",
            component="Repertoire.usda",
            avatar_sha256="Studio",
            prints={"width": 16, "height": 20},
            stages={"poste": premiere.file_digest(take / "Theatre.usdc")},
            performances={role: {"first": 1, "cue": 1, "last": 2} for role in plays},
        )
        with patch.object(self.programme, "cast") as cast:
            clips = {
                "Fedora.glb": ["Promenade", "Salute", "Conjuror", "Visitor"],
                "Loose.glb": ["Promenade", "Reader", "Answer"],
                "Bookmark.glb": ["Bookmark"],
            }
            record(
                self.root / "Ensemble",
                {**{k: b"model" for k in clips}, "Notes.md": b"notes"},
                study="ensemble",
                avatar_sha256="Studio",
                repertoire_sha256=premiere.file_digest(folder / "manifest.json"),
                clips=clips,
            )
            pages = self.programme.repertoire(actor, {"poste": take})
            self.assertIn("Ensemble/Loose.glb", [link for label, link in pages["files"]])
            self.assertEqual(pages["size"], (32, 20))
            self.assertEqual(pages["mate"][1], "Repertoire/Prints/Bookmark.png")
            self.assertIs(cast.call_args.args[2], actor)
            record(take, {"Theatre.usdc": b"recast"})
            with self.assertRaisesRegex(ValueError, "performance stage"):
                self.programme.repertoire(actor, {"poste": take})
            (folder / "Acting/Answer.usdc").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed file"):
                self.programme.repertoire(actor, {})

    def test_two_sittings_keep_the_same_stage_performance_and_fitted_actor(self):
        company = self.root / "Repertoire"
        action = {"Acting/Reader.usdc": b"reading", "Cast/Reader.usdc": b"reader"}
        library = record(company, action)
        stage = {"Studio.usdc": b"set", "Foley.wav": b"sound"}
        report = {
            "avatar_sha256": "studio",
            "repertoire_sha256": library,
            "camera": "/Cameras/Dolly",
            "detail": "Hero",
            "width": 2160,
            "height": 1200,
            "samples": 208,
            "shutter": 135,
            "cast": ["Reader"],
            "marks": [2, 3],
        }
        first = self.root / "La-Doublure" / "Houdini"
        record(
            first,
            {**stage, "shoot.json": b"photograph", **{"Company/" + n: t for n, t in action.items()}},
            **report,
        )
        model = self.root / "Close-Up"
        component = record(
            model,
            {"Rebel-Muse.usdz": b"actor"},
            finish="CloseUp",
            source_shoot_sha256=premiere.file_digest(first / "shoot.json"),
        )
        report.update(finish="CloseUp", component_sha256=component)
        package = self.root / "Second-Sitting"
        data = {
            **stage,
            "Company/manifest.json": (model / "manifest.json").read_bytes(),
            "Company/Rebel-Muse.usdz": b"actor",
        }
        actor = {"receipt": "studio"}

        def screen():
            record(package, data, **report)
            return self.programme.screen_test(actor, close_up=True)

        with patch.object(self.programme, "film", side_effect=lambda folder, *args, **kwargs: folder):
            self.assertEqual(self.programme.screen_test(actor), Path("La-Doublure"))
            self.assertEqual(screen(), Path("Second-Sitting"))
            report["marks"] = [2, 4]
            with self.assertRaisesRegex(ValueError, "timing"):
                screen()
            report["marks"] = [2, 3]
            data["Foley.wav"] = b"retimed"
            with self.assertRaisesRegex(ValueError, "timing"):
                screen()
            data.update(stage)
            data["Company/Rebel-Muse.usdz"] = b"different actor"
            with self.assertRaisesRegex(ValueError, "Rebel-Muse.usdz"):
                screen()

    def test_studio_rehearsal_follows_each_cut_and_the_issued_card(self):
        from atelier import doublure, muse_repertoire

        package = self.root / "La-Doublure"
        cues = {name: {"cue": part.cue} for name, part in muse_repertoire.BY_NAME.items()}
        cast = [m._asdict() for m in doublure.CAST]
        movie = "La-Doublure.mp4"
        archive = package / "Houdini"
        source = record(archive, {movie: b"film"}, study="doublure", cast=cast, movie={"mp4_path": movie})
        ensemble = record(self.root / "Ensemble", {"Bookmark.glb": b"prop"})
        shot = {
            "take": "../Houdini/",
            "movie": movie,
            "styling": "Loose / Fedora",
            "size": [2160, 1200],
            "names": [str(i) for i in range(44)],
            "studio": {m.name: {**m._asdict(), "cue": m.frame(cues[m.name]["cue"])} for m in doublure.CAST},
            "frames": [
                {"active": [m.name for m in doublure.CAST if m.start <= f <= m.end], "marks": [0.0] * 132}
                for f in range(1, 361)
            ],
        }

        def screen():
            record(
                package / "Rehearsal",
                {"Camera.json": json.dumps(shot).encode(), "On-Set.html": b"3D"},
                study="continuity",
                take="Houdini",
                page="On-Set.html",
                count=360,
                points=len(shot["names"]),
                surface_points=sum(len(m.get("surfaces", ())) for m in shot["studio"].values()),
                source_manifest_sha256=source,
                ensemble_sha256=ensemble,
                styling=shot["styling"],
                glb_sha256={
                    "hand": hashlib.sha256(b"prop").hexdigest(),
                    "model": "figure",
                    "room": "studio",
                },
            )
            entry = {"size": (2160, 1200), "frames": [None] * 360, "files": []}
            self.programme.rehearsal(package, entry, premiere.manifest(archive / "manifest.json"))
            return entry["rehearsal"]

        page = screen()
        self.assertTrue(page.endswith("On-Set.html"))
        self.assertEqual(self.programme.closeups(cues)["player"], page)
        # The smile is printed at source 179. The studio edit enters on 140.
        self.assertEqual(shot["studio"]["Conjuror"]["cue"], 40)
        cues["Conjuror"]["cue"] -= 1
        with self.assertRaisesRegex(ValueError, "cue for Conjuror"):
            self.programme.closeups(cues)
        # Upgrade the earlier joint-only camera with two pad tracks.
        for name in ("Visitor", "Answer"):
            shot["studio"][name]["surfaces"] = [{"mesh": "RightHand", "index": 1}]
            shot["names"].append(name + " · Index pad")
        for row in shot["frames"]:
            row["marks"].extend([0.0] * 6)
        shot["frames"][305]["separation"] = 2.6
        with self.assertRaisesRegex(ValueError, "index pads"):
            screen()
        shot["frames"][305]["separation"] = 0.001
        self.assertEqual(screen(), page)
        # A close-up rehearsal needs its own animated meshes even when the camera is identical.
        source = record(
            archive,
            {movie: b"film"},
            study="doublure",
            cast=cast,
            finish="CloseUp",
            movie={"mp4_path": movie},
        )
        issued = record(
            self.root / "Close-Up-Ensemble", {"Bookmark.glb": b"prop", "Reader.glb": b"close-up"}
        )
        with self.assertRaisesRegex(ValueError, "original performances"):
            screen()
        ensemble = issued
        self.assertEqual(screen(), page)
        shot["frames"][72]["active"] = ["Reader"]
        with self.assertRaisesRegex(ValueError, "frame 73"):
            screen()

    def test_sculpture_needs_the_same_held_poses_and_camera_stages(self):
        actor = {"receipt": "Studio"}
        stages = {}
        lenses = {}
        for roll, view, pose in (("Revolution", "figure", 61.5), ("Coiffure", "hair", 118.0)):
            record(self.root / roll, {"Theatre.usdc": view.encode()})
            stages[view] = premiere.file_digest(self.root / roll / "Theatre.usdc")
            lenses[view] = {"pose": pose, "camera": [[0] * 16] * 144}

        def inspect(component=None):
            record(
                self.root / ("Dressing-Room" if component else "Sculpture"),
                {"Sculpture.html": b"page", "Lenses.json": json.dumps(lenses).encode()},
                study="sculpture",
                avatar_sha256="Studio",
                page="Sculpture.html",
                detail="Hero",
                joints=104,
                skin_size=8192,
                stages=stages,
                **(
                    {"component_sha256": component, "finish": "CloseUp", "tieFit": "Fitted"}
                    if component
                    else {}
                ),
            )
            return self.programme.sculpture(actor, True, component=component)

        self.assertEqual(inspect()["url"], "Sculpture/Sculpture.html")
        library = record(self.root / "Repertoire", {"Roles": b"walk"})
        tailored = record(
            self.root / "Tailored",
            {"Rebel-Muse.usdz": b"actor", "Notes.md": b"notes"},
            study="component",
            asset="Rebel-Muse.usdz",
            avatar_sha256=actor["receipt"],
            repertoire_sha256=library,
            finish="CloseUp",
            tieFit="Fitted",
        )
        inspect(tailored)
        self.assertEqual(self.programme.dressing_room(actor, True)["url"], "Dressing-Room/Sculpture.html")
        inspect("earlier fit")
        with self.assertRaisesRegex(ValueError, "release"):
            self.programme.dressing_room(actor, True)
        with patch.dict(actor, {"receipt": "Original"}), self.assertRaisesRegex(ValueError, "release"):
            inspect()
        with patch.dict(lenses["figure"], {"pose": 118}), self.assertRaisesRegex(ValueError, "lens"):
            inspect()
        with patch.dict(stages, {"hair": stages["figure"]}), self.assertRaisesRegex(ValueError, "stages"):
            inspect()

    def test_unsafe_scene_links_are_rejected_even_with_a_valid_digest(self):
        folder = self.root / "Houdini"
        folder.mkdir()
        foreign = self.root / "outside.hiplc"
        foreign.write_bytes(b"scene")
        name = "../outside.hiplc"
        with self.assertRaisesRegex(ValueError, "Unsafe take asset"):
            self.programme.asset(folder, {"files": {name: premiere.file_digest(foreign)}}, name)
        with self.assertRaises(ValueError):
            self.programme.url(self.root.parent)
