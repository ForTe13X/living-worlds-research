# SPDX-License-Identifier: MIT
"""Build the offline companion to the completed Houdini studies.

    python -B showcases/houdini_premiere.py <review-dir>
    python -B showcases/houdini_premiere.py <room-dir> --cast-only Studio --cast-modules <node_modules>
    python -B showcases/houdini_premiere.py <character-dir> --character [--cast-modules <node_modules>]

La dame de cœur leads the programme when the cut and all its sources are present.
The character programme opens on À ton tour when the complete edit is available.
Pause Le sourire or La doublure to compare the two sittings on the same frame.
Select an individual take to inspect the original framing. Use --without-poste
to omit the opening and the combined cut.
The film directories each contain a Houdini take. The portrait directory
contains two sittings, their Survey and the two browser studies. After a
move, keep the HTML and these directories together. No server is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from PIL import Image

if __package__:
    from . import muse_cut, muse_marks
    from .muse_viewer import walk_file
    from .showcase_media import FPS, encode_plates, file_digest, inspect_master, write_report
else:
    import muse_cut
    import muse_marks
    from muse_viewer import walk_file
    from showcase_media import FPS, encode_plates, file_digest, inspect_master, write_report

PAGE = "Houdini-Premiere.html"

SETS = {
    "theatre": ("relais", "Theatre"),
    "garden": ("verriere", "Glasshouse"),
    "passage": ("papillon", "Passage"),
}

# Keep the shot list beside the poster selection. Every frame number is one-based,
# just like the source sequence, including the first frame after a cut.
NOTES = {
    "fil": {
        "title": "Le fil rouge",
        "synopsis": "Red poppies, a folded butterfly, a velvet curtain. Her next step brings someone else onstage.",
        "tech": "Houdini  ·  2:1  ·  Original score",
        "poster": 193,
        "shots": True,
        "cues": [
            (1, "The glasshouse"),
            (61, "A smile"),
            (116, "Across the threshold"),
            (193, "Paper wings"),
            (208, "Lift"),
            (234, "The stage"),
            (274, "A change of face"),
            (357, "The last look"),
        ],
    },
    "secret": {
        "title": "Le secret",
        "synopsis": "She catches your eye, looks away and tries to keep a straight face.",
        "tech": "Karma XPU  ·  2:1  ·  Original score",
        "poster": 60,
        "shots": True,
        "cues": [
            (1, "The corridor"),
            (17, "A blink"),
            (39, "She notices"),
            (60, "Eye contact"),
            (83, "Holding it in"),
            (107, "A pause"),
            (124, "She looks back"),
            (142, "Caught"),
        ],
    },
    "papillon": {
        "title": "Le papillon",
        "synopsis": "A paper butterfly slips out of a natural history display. She offers it a finger.",
        "tech": "Karma XPU  ·  2:1  ·  Original score",
        "poster": 104,
        "shots": True,
        "cues": [
            (1, "The passage"),
            (25, "A flicker"),
            (58, "The turn"),
            (82, "An open hand"),
            (96, "Landing"),
            (104, "On the nail"),
            (119, "Lift"),
            (142, "The last look"),
        ],
    },
    "verriere": {
        "title": "La verrière",
        "synopsis": "A smile gives her away. As she walks on, the light catches the glasshouse above the rooftops.",
        "tech": "Karma XPU  ·  2:1  ·  Original score",
        "poster": 58,
        "shots": True,
        "cues": [
            (1, "First light"),
            (26, "A step forward"),
            (45, "The turn"),
            (58, "Recognition"),
            (68, "The blink"),
            (88, "Across the panes"),
            (112, "On the tiles"),
            (143, "The last look"),
        ],
    },
    "relais": {
        "title": "Le relais",
        "synopsis": "Five players cross a moonlit stage in a single stride. Watch the boots as the curtains pass.",
        "tech": "Karma XPU  ·  2:1  ·  Original score",
        "poster": 141,
        "shots": True,
    },
    "tour": {
        "title": "À ton tour",
        "synopsis": "A card drifts onto a bench. By nightfall, the woman in the hat has borrowed her walk.",
        "tech": "Houdini  ·  Stereo  ·  Original score",
        "poster": 743,
        "shots": True,
        "cues": [
            (1, "Two sitters"),
            (49, "The calling card"),
            (265, "Between the pages"),
            (376, "A change of scene"),
            (522, "The touch"),
            (601, "The arcade"),
            (745, "Your turn"),
        ],
    },
    "bleue": {
        "title": "L’heure bleue",
        "synopsis": "The lamps come on as she passes. By the second light, she knows who is following her.",
        "tech": "Karma XPU  ·  2:1  ·  Stereo foley",
        "poster": 143,
        "shots": True,
        "cues": [
            (1, "Under cover"),
            (22, "First light"),
            (61, "Over her shoulder"),
            (81, "Second light"),
            (92, "In passing"),
            (117, "Recognition"),
            (134, "The smile"),
            (143, "The last look"),
        ],
    },
    "sourire": {
        "title": "Le sourire",
        "synopsis": "She glances at the woman in the hat. Two blinks later, the smile has changed hands.",
        "tech": "Karma XPU  ·  9:5  ·  Silent loop",
        "poster": 1,
        "silent": True,
        "shots": True,
        "cues": [
            (1, "The sitting"),
            (20, "A glance"),
            (32, "The blink"),
            (50, "The borrowed smile"),
            (69, "The reply"),
            (92, "The return"),
        ],
    },
    "closeup": {
        "title": "Close-ups",
        "synopsis": "A smile gathers. Fingers slip a card between the pages. A hand rises to the brim.",
        "tech": "Karma XPU  ·  Rebel Muse  ·  Two finishes",
        "shots": True,
    },
    "dame": {
        "title": "La dame de cœur",
        "synopsis": "A card on a bench, a hat out of thin air. She slips the trick between the pages of a book.",
        "tech": "Houdini  ·  9:5  ·  Stereo foley",
        "poster": 179,
        "shots": True,
        "cues": [
            (1, "The calling card"),
            (49, "The reader"),
            (131, "A gust of red"),
            (179, "She laughs"),
            (217, "The bookmark"),
            (289, "Past the bookshop"),
            (379, "Over her shoulder"),
        ],
    },
    "miroir": {
        "title": "Le miroir",
        "synopsis": "She takes her hand away. For one second, the woman in the mirror has other plans.",
        "tech": "Houdini  ·  1.85:1  ·  Stereo foley",
        "poster": 113,
        "shots": True,
        "cues": [
            (1, "A familiar face"),
            (33, "The reach"),
            (48, "At the glass"),
            (76, "One hand stays"),
            (86, "The answer"),
            (113, "A knowing smile"),
        ],
    },
    "signet": {
        "title": "Le signet",
        "synopsis": "A ring catches the light. For a moment her hand hides the answer.",
        "tech": "Houdini  ·  KineFX  ·  Stereo foley",
        "poster": 38,
        "shots": True,
        "cues": [
            (1, "The ring"),
            (17, "Over the table"),
            (28, "Between the pages"),
            (43, "Release"),
            (52, "The little hat"),
            (69, "A wider view"),
        ],
    },
    "poste": {
        "title": "Poste restante",
        "synopsis": "A playing card on a garden bench predicts a stranger’s hat.",
        "tech": "Houdini  ·  5:3  ·  Stereo foley",
        "poster": 179,
        "shots": True,
        "cues": [
            (1, "Wind at the bench"),
            (33, "Hat emblem"),
            (49, "The reader"),
            (94, "A gust"),
            (131, "Red card at the lens"),
            (145, "A hat appears"),
            (180, "She laughs"),
        ],
    },
    "passante": {
        "title": "La passante",
        "synopsis": "She leaves a card between the pages. Halfway past the bookshop, she catches you looking.",
        "tech": "KineFX  ·  USD  ·  Karma  ·  Copernicus",
        "poster": 61,
        "shots": True,
        "cues": [
            (1, "A card for a bookmark"),
            (31, "Past the bookshop"),
            (61, "In stride"),
            (91, "A second look"),
            (120, "Under the brim"),
            (144, "A smile"),
        ],
    },
    "doublure": {
        "title": "La doublure",
        "synopsis": "Two women sit for the same photograph. A shutter clicks. Only one of them crosses the studio floor.",
        "tech": "Houdini  ·  Six performances  ·  Stereo foley",
        "poster": 72,
        "shots": True,
        "cues": [
            (1, "The sitting"),
            (73, "The card"),
            (121, "Across the floor"),
            (265, "The touch"),
            (329, "The reply"),
        ],
    },
    "repertoire": {
        "title": "Repertoire",
        "synopsis": "Six performances on the same 104-joint rig. Choose a pair to inspect the expression, the ring hand and the timing of the reply.",
        "tech": "Houdini  ·  Hero model  ·  Native USD animation",
        "cues": [(1, "The two looks"), (2, "The ring hand"), (3, "The reply")],
    },
    "turns": {
        "title": "In the round",
        "synopsis": "The brim slips past her cheek. Follow the line of her jaw, then the loose ends of the bob at the nape.",
        "tech": "Houdini  ·  Two held poses  ·  Silent",
        "cues": [(1, "The gaze"), (37, "Profile"), (73, "The nape"), (109, "Opposite profile")],
    },
    "basalt": {
        "title": "Basalt Steps",
        "synopsis": "A courier crosses the courtyard after rain. His gaze drifts from the lanterns to a shower of ginkgo leaves.",
        "tech": "KineFX  ·  Solaris  ·  Karma  ·  Copernicus",
        "cues": [(31, "First footfall"), (111, "A glance"), (139, "Last step")],
    },
    "crosswind": {
        "title": "Crosswind",
        "synopsis": "A crane escapes a fold of silk and reappears in the glaze of a falling vase. Step from frame 48 to 49 to catch the cut.",
        "tech": "Vellum  ·  Bullet  ·  Solaris  ·  Karma  ·  Copernicus",
        "cues": [(48, "Silk"), (49, "Glaze"), (101, "Shards")],
    },
    "muse": {
        "title": "Rebel Muse",
        "synopsis": "A level gaze, then a flash of mischief beneath the brim. Look at the lower eyelid where the cheek rises to meet it.",
        "tech": "Houdini  ·  Two still portraits after the reference painting",
    },
}


def take_folder(package: Path) -> Path:
    return package / "Houdini" if (package / "Houdini").is_dir() else package


def manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        raise TypeError(f"Expected a completed take at {path}")
    return data


def checked(path: Path, expected: str) -> Path:
    if not path.is_file() or path.stat().st_size == 0 or file_digest(path) != expected:
        raise ValueError(f"Missing or changed file {path}")
    return path


def recorded(root: Path, data: dict, name: str) -> Path:
    """Resolve each entry inside its already resolved take, including nested frames."""
    if not isinstance(name, str) or name not in data["files"]:
        raise ValueError(f"Unrecorded take asset {name!r} in {root}")
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.relative_to(root).as_posix() != name:
        raise ValueError(f"Unsafe take asset {name!r}")
    return path


def image_size(path: Path, content: bytes | None = None) -> tuple[int, int]:
    with Image.open(path if content is None else io.BytesIO(content)) as image:
        if image.format != "PNG" or image.n_frames != 1 or image.mode not in ("RGB", "RGBA"):
            raise ValueError(f"Expected a still RGB or RGBA print at {path}")
        size = image.size
        image.verify()
    return size


def verify_prints(folder, data, names):
    """Check each numbered PNG once, using the same bytes for both checks."""
    size = data["width"], data["height"]

    def check(item):
        i, name = item
        frame = recorded(folder, data, name)
        content = frame.read_bytes() if frame.is_file() else b""
        if not content or hashlib.sha256(content).hexdigest() != data["files"][name]:
            raise ValueError(f"Missing or changed file {frame}")
        if image_size(frame, content) != size:
            raise ValueError(f"Unexpected dimensions at frame {i} of {data['stem']}")

    # Keep two compressed images in flight. Surface the first broken
    # frame in projection order, even when a later read finishes first.
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(check, enumerate(names, 1)))


class Programme:
    """Resolve local assets without embedding machine paths or copying artwork."""

    def __init__(self, root: Path, ffprobe: str, *, batch_links=False):
        self.root = root.resolve(strict=True)
        self.ffprobe = ffprobe
        self.links = {} if batch_links else None
        self.rooms = {}

    def url(self, path: Path) -> str:
        path = path.resolve(strict=True)
        relative = path.relative_to(self.root)
        if not path.is_dir() and (not path.is_file() or path.stat().st_size == 0):
            raise ValueError(f"Empty or unavailable file {path}")
        return quote(relative.as_posix(), safe="/") + ("/" if path.is_dir() else "")

    def asset(self, folder: Path, data: dict, name: str) -> Path:
        path = recorded(folder.resolve(), data, name)
        expected = data["files"][name]
        # Resolve every use inside its own take. Batch the digest of each
        # distinct link, including the split JS payloads for offline GLBs.
        if self.links is not None and path.suffix.lower() in (".usdc", ".usdz", ".glb", ".html", ".js"):
            if self.links.setdefault(path, expected) != expected:
                raise ValueError(f"Conflicting receipts for {path}")
            return path
        return checked(path, expected)

    def verify_links(self):
        if not self.links:
            return
        with ThreadPoolExecutor(max_workers=4) as pool:
            # Propagate failures in programme order. Nothing survives this build.
            list(pool.map(checked, self.links, self.links.values()))
        self.links.clear()

    def film(
        self, folder: Path, study: str, stem: str, aspect: tuple[int, int], *, frame_count: int = 144
    ) -> dict:
        package = self.root / folder
        archive = take_folder(package).resolve(strict=True)
        archive_url = self.url(archive)
        path = archive / "manifest.json"
        data = manifest(path)
        if (data.get("study"), data.get("stem"), data.get("count")) != (study, stem, frame_count):
            raise ValueError(f"Expected the complete {stem} film in {archive}")
        size = (data["width"], data["height"])
        if size[0] * aspect[1] != size[1] * aspect[0]:
            raise ValueError(f"Unexpected frame shape in {path}")
        scene = self.asset(archive, data, data["scene"])
        if scene.suffix.lower() not in (".hip", ".hiplc", ".hipnc"):
            raise ValueError(f"Expected a Houdini scene in {path}")
        name = data["movie"]["mp4_path"]
        if name != f"{stem}.mp4":
            raise ValueError(f"Unexpected movie name in {path}")
        movie = self.asset(archive, data, name)
        # A presentation copy must belong to precisely the same set of prints.
        if package != archive and (package / name).exists():
            movie = checked(package / name, data["files"][name])
        inspect_master(movie, size, 0.0, self.ffprobe, frame_count=frame_count)
        names = [f"frames/shot.{i:04d}.png" for i in range(1, frame_count + 1)]
        verify_prints(archive, data, names)
        frames = [archive_url + name for name in names]
        files = [
            ["Take folder", archive_url],
            [scene.name, self.url(scene)],
            ["Take manifest", self.url(path)],
        ]
        editorial = package / "Edit"
        if editorial.exists():
            if __package__:
                from .houdini_master import streams
            else:
                from houdini_master import streams

            receipt = editorial / "Delivery.json"
            record = manifest(receipt)
            if (
                record.get("source_stem") != stem
                or record.get("source_manifest_sha256") != file_digest(path)
                or record.get("count") != frame_count
                or record.get("fps") != FPS
            ):
                raise ValueError(f"Editing master does not belong to {stem}")
            edit = self.asset(editorial, record, f"{stem}.mov")
            streams(edit, size, self.ffprobe, frame_count=frame_count)
            files.extend(
                [
                    ["ProRes 4444 XQ · MOV", self.url(edit)],
                    ["Editing checks", self.url(receipt)],
                ]
            )
        for label, item in (
            ("Direction notes", "Notes.md"),
            ("Ground contact", "Contact.csv"),
            ("Exposure log", "Exposure.csv"),
            ("Silk simulation", "Brocade/Brocade.hiplc"),
            ("Porcelain simulation", "Kiln/Kiln.hiplc"),
            ("Foley mix", "Foley.wav"),
            ("Render stage · USD", "Theatre.usdc"),
        ):
            if item in data["files"] and not (item == "Foley.wav" and study in ("smile", "turntable")):
                files.append([label, self.url(self.asset(archive, data, item))])
        entry = {"size": size, "movie": self.url(movie), "frames": frames, "fps": FPS, "files": files}
        return entry

    def edit(self, package: Path, sources: dict, entries: dict) -> dict:
        """The timeline references these exact sister stages, even after relocation."""
        if __package__:
            from .houdini_master import CUTS
        else:
            from houdini_master import CUTS

        archive = take_folder(self.root / package)
        data = manifest(archive / "manifest.json")
        study = "reprise" if data.get("study") == "reprise" else "dame"
        stem, count = CUTS[study]
        entry = self.film(package, study, stem, (9, 5), frame_count=count)
        if study == "dame":
            sources = {k: p for k, p in sources.items() if k != "miroir"}
        elif "miroir" not in sources:
            raise ValueError("Missing source for the edit: miroir")
        path = self.asset(archive, data, "Cuts.json")
        cuts = json.loads(path.read_text(encoding="utf8"))
        if tuple(cuts["size"]) != entry["size"] or cuts["fps"] != FPS or len(cuts["shots"]) != len(sources):
            raise ValueError("Unexpected gate, cadence or number of shots")
        start = 1
        for shot, (study, folder) in zip(cuts["shots"], sources.items(), strict=True):
            source = take_folder(self.root / folder).resolve()
            if study not in entries:
                raise ValueError(f"Missing source for the edit: {study}")
            length = len(entries[study]["frames"])
            if (
                shot["study"] != study
                or shot["first"] != start
                or shot["last"] != start + length - 1
                or Path(shot["directory"]).is_absolute()
                or (archive / shot["directory"]).resolve() != source
                or shot["manifest_sha256"] != file_digest(source / "manifest.json")
            ):
                raise ValueError(f"Different take or cut point in the edit: {study}")
            start += length
        if start != count + 1:
            raise ValueError("Incomplete cut list")
        entry["files"].append(["Cut list", self.url(path)])
        entry["reels"] = list(sources)
        walk = entries["passante"]
        entry["stages"] = [
            {"key": s["study"], "first": s["first"], "last": s["last"]}
            for s in cuts["shots"]
            if "rehearsal" in entries[s["study"]]
        ]
        if "avatar" in walk:
            entry["avatar"] = walk["avatar"]
        return entry

    def actor(self, folder: Path) -> dict:
        folder = self.root / folder
        receipt = folder / "manifest.json"
        data = manifest(receipt)
        if (
            data.get("study") != "avatar"
            or data.get("component") != "Rebel-Muse.usda"
            or data.get("hip") != "Rebel-Muse.hiplc"
            or data.get("viewer") != "Fitting-Room.html"
            or data.get("joints") != 104
            or data.get("clip") != {"name": "Promenade", "start": 1, "end": 144, "fps": FPS, "samples": 573}
        ):
            raise ValueError(f"Expected the walking Muse at {receipt}")
        files = [["Character folder", self.url(folder)], ["Character manifest", self.url(receipt)]]
        for label, name in (
            ("Character scene", data["hip"]),
            ("Character · USD", data["component"]),
            ("Fedora · GLB", "Fedora.glb"),
            ("Loose hair · GLB", "Loose.glb"),
        ):
            files.append([label, self.url(self.asset(folder, data, name))])
        for style in ("Fedora", "Loose"):
            stage = walk_file(data["files"], style)
            if stage.startswith("Stage/"):
                files.append([style + " · Stage GLB", self.url(self.asset(folder, data, stage))])
        viewer = self.url(self.asset(folder, data, data["viewer"]))
        return {
            "viewer": viewer,
            "files": files,
            "receipt": file_digest(receipt),
            "data": data,
            "folder": folder,
        }

    def refit(self, folder: Path, source: dict | None) -> dict:
        """An alternate fitting must descend from this character and share all original parts."""
        alternate = self.actor(folder)
        record = alternate["data"]
        if source is None or record.get("source_avatar_sha256") != source["receipt"]:
            raise ValueError("Studio character needs its original Muse release")
        original = source["data"]
        layer = "Parts/Cut.usdc"
        parts = {n for n in original["files"] if n.startswith("Parts/")}
        used = {n for n in record["files"] if n.startswith("Parts/")}
        if (
            used != parts | {layer}
            or layer in parts
            or not parts
            or set(record.get("fit", {})) != {"headsize", "rise", "waist", "back", "longhem"}
            or any(record.get(k) != original.get(k) for k in ("clip", "input_sha256", "study_sha256"))
            or any(record["files"][n] != original["files"][n] for n in parts)
        ):
            raise ValueError("Studio character must retain the original parts, motion and painted study")
        for key in sorted(used):
            self.asset(alternate["folder"], record, key)
        return alternate

    def select_actor(self, archive: Path, data: dict, original: dict | None, alternate: dict | None):
        """Choose by receipt. The full cast verification still runs for the selected release."""
        if alternate:
            source = self.asset(archive, data, "Cast/Source.json")
            if json.loads(source.read_text(encoding="utf8")).get("receipt_sha256") == alternate["receipt"]:
                return alternate
        return original

    def cast(self, archive: Path, data: dict, actor: dict | None, *, prefix="Cast/") -> Path:
        cast = self.asset(archive, data, prefix + "Source.json")
        source = json.loads(cast.read_text(encoding="utf8"))
        if source["component_sha256"] != data["files"][prefix + "Rebel-Muse.usda"]:
            raise ValueError("Cast receipt differs from the USD component")
        if actor:
            original = actor["data"]
            if source["receipt_sha256"] != actor["receipt"] or source["clip"] != original["clip"]:
                raise ValueError("Character release differs from the cast")
            parts = {name for name in original["files"] if name.startswith("Parts/")}
            used = {
                name.removeprefix(prefix) for name in data["files"] if name.startswith(prefix + "Parts/")
            }
            if parts != used or "Parts/Promenade.usdc" not in parts:
                raise ValueError("Character layers differ from the cast")
            for name in sorted(parts | {original["component"]}):
                item = prefix + name
                if data["files"][item] != original["files"][name]:
                    raise ValueError(f"Character and cast differ at {name}")
                self.asset(archive, data, item)
                self.asset(actor["folder"], original, name)
        return cast

    def closeups(self, performances: dict) -> dict:
        """Match the numbered studio exposure of each role to its printed pose."""
        layout = self.root / "Studio-Layout"
        if (layout / "manifest.json").is_file():
            folder, page = layout, "Layout.html"
        else:
            folder, page = self.root / "La-Doublure" / "Rehearsal", "On-Set.html"
        if not (folder / "manifest.json").is_file():
            return {}
        record = manifest(folder / "manifest.json")
        camera = json.loads(self.asset(folder, record, "Camera.json").read_bytes())
        roles = camera.get("studio", {})
        # Releases before the role picker still link directly to the PNGs.
        if not any("cue" in r for r in roles.values()):
            return {}
        ensemble = self.root / "Ensemble" / "manifest.json"
        if (
            record.get("page") != page
            or record.get("ensemble_sha256") != file_digest(ensemble)
            or roles.keys() != performances.keys()
        ):
            raise ValueError("The 3D close-ups need the same studio cast")
        for name, part in roles.items():
            cue = part.get("cue")
            if (
                not isinstance(cue, int)
                or not 1 <= part["start"] <= cue <= part["end"] <= len(camera["frames"])
                or name not in camera["frames"][cue - 1]["active"]
                or part["source"] + cue - part["start"] != performances[name]["cue"]
            ):
                raise ValueError(f"Different 3D cue for {name}")
        path = self.asset(folder, record, page)
        return {"player": self.url(path), "playerMB": round(path.stat().st_size / 1e6)}

    def portable(self, component, actor, library):
        record = manifest(component / "manifest.json")
        if (
            record.get("study") != "component"
            or record.get("asset") != "Rebel-Muse.usdz"
            or record.get("avatar_sha256") != actor["receipt"]
            or record.get("repertoire_sha256") != file_digest(library)
        ):
            raise ValueError("The portable character belongs to a different performance library")
        pack = self.asset(component, record, record["asset"])
        files = [
            [f"Rebel Muse · USDZ · {round(pack.stat().st_size / 1e6)} MB", self.url(pack)],
            ["Reference in Solaris", self.url(self.asset(component, record, "Notes.md"))],
        ]
        return record, files

    def print_set(self, folder, *, shot=None, release=None, take="doublure", surface=None, negative=None):
        stem, count, size = muse_cut.STILLS[take]
        if not (folder / "manifest.json").is_file():
            return {}
        photos = manifest(folder / "manifest.json")
        if (
            photos.get("take") != take
            or photos.get("surface") != surface
            or not photos.get("source_shoot_sha256")
            or (shot and photos.get("source_shoot_sha256") != shot)
            or (
                release and (photos.get("component_sha256") != release or photos.get("finish") != "CloseUp")
            )
        ):
            raise ValueError("Different take for the studio prints")
        if surface:
            size = negative["width"], negative["height"]
            if (
                photos.get("finish_source_sha256") != negative["files"]["source/atelier/secret_set.py"]
                or any(photos.get(key) != negative[key] for key in ("width", "height", "samples", "houdini"))
                or "frames" not in photos
            ):
                raise ValueError("The surface print differs from the film gate or shader")
        if "frames" in photos:
            selection = photos["frames"]
            if (
                not selection
                or selection != sorted(set(selection))
                or any(type(n) is not int or not 1 <= n <= count for n in selection)
            ):
                raise ValueError("Invalid frame selection in the stills")
            names = {f"frames/shot.{n:04d}.png": n for n in selection}
            if names.keys() != photos["files"].keys():
                raise ValueError("Still selection differs from the print index")
        else:
            # Earlier folios carry the title on each print.
            names = {f"{stem}-{n:03d}.png": n for n in range(1, count + 1)}
            if not photos["files"].keys() <= names.keys():
                raise ValueError("Unexpected studio print name")
        return {names[key]: self.plate(folder, photos, key, size) for key in sorted(photos["files"])}

    def plate(self, folder, record, name, size):
        path = recorded(folder.resolve(), record, name)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != record["files"][name] or image_size(path, data) != size:
            raise ValueError(f"Unexpected studio print {name}")
        return self.url(path)

    def performances(self, ensemble, actor, index, files, release=None):
        if (ensemble / "manifest.json").is_file():
            pack = manifest(ensemble / "manifest.json")
            actions = {
                "Fedora.glb": ["Promenade", "Salute", "Conjuror", "Visitor"],
                "Loose.glb": ["Promenade", "Reader", "Answer"],
                "Bookmark.glb": ["Bookmark"],
            }
            if (
                pack.get("study") != "ensemble"
                or pack.get("avatar_sha256") != actor["receipt"]
                or pack.get("repertoire_sha256") != file_digest(index)
                or pack.get("clips") != actions
                or (
                    release and (pack.get("component_sha256") != release or pack.get("finish") != "CloseUp")
                )
            ):
                raise ValueError("Animated models differ from this performance library")
            for name, clips in actions.items():
                path = self.asset(ensemble, pack, name)
                mb = round(path.stat().st_size / 1e6)
                files.append([" / ".join(clips[1:] or clips) + f" · GLB · {mb} MB", self.url(path)])
            files.append(["Animation cues", self.url(self.asset(ensemble, pack, "Notes.md"))])

    def retake(self, folder, record, receipt, files):
        """Keep the editable rigs with the exact portable release used to pose them."""
        retake = self.root / folder
        if (retake / "manifest.json").is_file():
            rig = manifest(retake / "manifest.json")
            if (
                rig.get("study") != "retake"
                or rig.get("component_sha256") != receipt
                or rig.get("scene") != "Retake.hiplc"
                or rig["files"].get("Company/manifest.json") != receipt
                or any(
                    rig["files"].get("Company/" + key) != record["files"].get(key)
                    for key in ("La-Doublure.usdc", "Rebel-Muse.usdz")
                )
            ):
                raise ValueError("The live rigs need the same character and studio")
            for name in rig["files"]:
                if name.startswith(("Company/", "source/")):
                    self.asset(retake, rig, name)
            files[:0] = [
                ["Direct all six roles · HIP", self.url(self.asset(retake, rig, rig["scene"]))],
                ["KineFX controls", self.url(self.asset(retake, rig, "Notes.md"))],
            ]

    def dressing_room(self, actor: dict, printed: bool) -> dict:
        """Offer the later model separately from the actor used to film the two rotations."""
        folder = self.root / "Tailored"
        record, files = self.portable(folder, actor, self.root / "Repertoire/manifest.json")
        receipt = file_digest(folder / "manifest.json")
        if record.get("finish") != "CloseUp" or record.get("tieFit") != "Fitted":
            raise ValueError("Expected the tailored character")
        if record.get("scene"):
            files.append(["Studio set", self.url(self.asset(folder, record, record["scene"]))])
        self.retake("Tailored-Retake", record, receipt, files)
        viewer = self.sculpture(actor, printed, component=receipt)
        viewer["files"].extend(files)
        return viewer

    def detail(self, actor, roles):
        """Keep the same camera, action and frame on each side of the comparison."""
        component = self.root / "Close-Up"
        if not (component / "manifest.json").is_file():
            return
        records = self.root / "Repertoire" / "manifest.json"
        record, files = self.portable(component, actor, records)
        receipt = file_digest(component / "manifest.json")
        if record.get("finish") != "CloseUp":
            raise ValueError("Expected the close-up character")
        if record.get("scene"):
            original = self.root / "Component" / "manifest.json"
            shot = record["source_shoot_sha256"]
            if original.is_file() and manifest(original).get("source_shoot_sha256") != shot:
                raise ValueError("Use both finishes from the same studio take")
            files.insert(
                1, ["La doublure · USD set", self.url(self.asset(component, record, record["scene"]))]
            )
        ensemble = self.root / "Close-Up-Ensemble"
        self.performances(ensemble, actor, records, files, receipt)
        self.retake("Retake", record, receipt, files)
        prints = self.root / "Close-Up-Stills"
        film = take_folder(self.root / "Second-Sitting") / "shoot.json"
        big = self.print_set(prints, shot=file_digest(film) if film.is_file() else None, release=receipt)
        folder = self.root / "Studies/Close-Up"
        sequence = dict(big)
        if (folder / "manifest.json").is_file():
            book = manifest(folder / "manifest.json")
            if (
                book.get("component_sha256") != receipt
                or book.get("finish") != "CloseUp"
                or book.get("source_shoot_sha256") != record.get("source_shoot_sha256")
            ):
                raise ValueError("Different character or set for the close-up proofs")
            for n in book["frames"]:
                if n not in big:
                    sequence[n] = self.plate(folder, book, f"F{n:03d}.png", (2484, 1380))
        if not sequence:
            roles["files"].extend(files)
            return
        titles = {
            72: "The sitting",
            101: "The garnet",
            181: "The stride",
            240: "Under the brim",
            306: "The touch",
            360: "The reply",
        }
        frames = sorted(sequence)
        entry = {
            "files": files,
            "exposures": frames,
            "frames": [sequence[n] for n in frames],
            "filmed": [roles.get("stills", {}).get(n) for n in frames],
            "original": roles.get("player"),
            "widths": [3888 if n in big else 2484 for n in frames],
            "size": (3888, 2160),
            "cues": [(i, titles.get(n, "Studio print")) for i, n in enumerate(frames, 1)],
            "stills": big,
        }
        layout = self.root / "Close-Up-Layout"
        if (layout / "manifest.json").is_file():
            proof = manifest(layout / "manifest.json")
            if (
                proof.get("study") != "layout"
                or proof.get("count") != 360
                or proof.get("ensemble_sha256") != file_digest(ensemble / "manifest.json")
                or (film.is_file() and proof.get("source_shoot_sha256") != file_digest(film))
            ):
                raise ValueError("Use the close-up rehearsal from this set")
            if "Camera.json" in proof["files"]:
                camera = json.loads(self.asset(layout, proof, "Camera.json").read_bytes())
                entry["centres"] = muse_cut.detail_path("doublure", camera, frames)
            page = self.asset(layout, proof, "Layout.html")
            entry.update(rehearsal=self.url(page), playerMB=round(page.stat().st_size / 1e6))
        return entry

    def studio_files(self, actor: dict, library: Path, entry: dict) -> None:
        """Link the portable actor and only proofs of the same studio take."""
        component = self.root / "Component"
        if not (component / "manifest.json").is_file():
            return
        record, files = self.portable(component, actor, library)
        if not record.get("scene"):
            entry["files"][:0] = files
            return
        if record["scene"] != "La-Doublure.usdc" or not record.get("source_shoot_sha256"):
            raise ValueError("Expected the original studio set")
        shot = record["source_shoot_sha256"]
        original = take_folder(self.root / "La-Doublure") / "shoot.json"
        if original.is_file():
            checked(original, shot)
        scene = self.asset(component, record, record["scene"])
        files.insert(1, ["La doublure · USD set", self.url(scene)])
        stills = self.print_set(self.root / "Stills", shot=shot)
        if stills:
            entry["stills"] = stills
            files.extend([f"Studio {n:03d} · 3888 × 2160", path] for n, path in stills.items())
        rushes = self.root / "Rushes"
        if (rushes / "Rushes.json").is_file():
            screen = manifest(rushes / "Rushes.json")
            layout = self.root / "Studio-Layout"
            receipt = manifest(layout / "manifest.json")
            camera = json.loads(self.asset(layout, receipt, "Camera.json").read_bytes())
            if (
                screen.get("source_shoot_sha256") != shot
                or receipt.get("source_shoot_sha256") != shot
                or screen.get("model_sha256") != receipt["glb_sha256"]
                or screen.get("source_mix_sha256") != camera["foley_sha256"]
                or screen.get("camera_grid") != camera["size"]
            ):
                raise ValueError("The WebGL rehearsal has a different set, cast, camera or mix")
            film = self.asset(rushes, screen, "La-Doublure-Rehearsal.mp4")
            inspect_master(film, (1890, 1050), 0.0, self.ffprobe, frame_count=360)
            entry["rushes"] = self.url(film)
            files.insert(3, ["La doublure · WebGL rehearsal", entry["rushes"]])
        entry["files"][:0] = files

    def repertoire(self, actor: dict, released: dict) -> dict:
        """Match the acting to the dressed character and to every available film."""
        folder = self.root / "Repertoire"
        index = folder / "manifest.json"
        record = manifest(index)
        if (
            record.get("study") != "repertoire"
            or record.get("avatar_sha256") != actor["receipt"]
            or record.get("scene") != "Repertoire.hiplc"
            or record.get("component") != "Repertoire.usda"
        ):
            raise ValueError("Unexpected performance library or character release")
        self.cast(folder, record, actor)
        for study, directory in released.items():
            shot = manifest(take_folder(self.root / directory) / "manifest.json")
            if shot["files"]["Theatre.usdc"] != record["stages"].get(study):
                raise ValueError(f"Different performance stage for {study}")
        plays = [("Reader", "Conjuror"), ("Salute", "Bookmark"), ("Visitor", "Answer")]
        scene = self.url(self.asset(folder, record, record["scene"]))
        files = [
            ["All performances · HIP", scene],
            ["Character · USD", self.url(self.asset(folder, record, record["component"]))],
        ]
        pictures = {}
        for pair in plays:
            for role in pair:
                cue = record["performances"][role]
                if not cue["first"] <= cue["cue"] <= cue["last"]:
                    raise ValueError(f"Missing performance cue for {role}")
                layer = self.asset(folder, record, "Acting/" + role + ".usdc")
                files.append([role + " · USD", self.url(layer)])
                if "prints" in record:
                    frame = self.asset(folder, record, "Prints/" + role + ".png")
                    if image_size(frame) != (record["prints"]["width"], record["prints"]["height"]):
                        raise ValueError(f"Unexpected studio print for {role}")
                    pictures[role] = self.url(frame)
        ensemble = self.root / "Ensemble"
        self.performances(ensemble, actor, index, files)
        files.append(["Performance manifest", self.url(index)])
        result = {"files": files, "scene": scene}
        self.studio_files(actor, index, result)
        if pictures:
            if (ensemble / "manifest.json").is_file():
                result.update(self.closeups(record["performances"]))
            result.update(
                size=(2 * record["prints"]["width"], record["prints"]["height"]),
                spreads=plays,
                frames=[pictures[left] for left, _ in plays],
                mate=[pictures[right] for _, right in plays],
            )
        return result

    def tour(self, actor: dict, entries: dict, *, picture=muse_cut.TOUR) -> dict:
        """Follow each transition back to the same frame in the source rehearsal."""
        package = Path(picture.stem)
        archive = take_folder(self.root / package)
        film = self.film(package, picture.study, picture.stem, picture.size, frame_count=picture.count)
        record = manifest(archive / "manifest.json")
        path = self.asset(archive, record, "Cuts.json")
        data = json.loads(path.read_bytes())
        shots = data["shots"]
        expected = list(muse_cut.plan(picture))
        if (
            record.get("avatar_sha256") != actor["receipt"]
            or tuple(data["size"]) != picture.size
            or data["fps"] != FPS
            or len(shots) != len(expected)
        ):
            raise ValueError("The short needs its original cast, framing and edit")
        # Resolve the edition once. The cut list names the actual source
        # directory. Opening and closing shots must use the same sitting.
        _, revised = muse_cut.source_for("sourire", sculpt=True)
        refit = take_folder(self.root / revised).resolve()
        sculpt = any(
            cut["key"] == "sourire" and (archive / shot["directory"]).resolve() == refit
            for shot, cut in zip(shots, expected, strict=True)
        )
        projected = []
        for shot, cut in zip(shots, expected, strict=True):
            key, folder = muse_cut.source_for(cut["key"], sculpt=sculpt, film=picture)
            work = entries.get(key, {})
            if picture == muse_cut.FIL:
                ready = work.get("casting") and work.get("entrances") and work.get("survey")
            else:
                ready = work.get("rehearsal")
            source = take_folder(self.root / folder).resolve()
            if (
                any(shot.get(k) != v for k, v in cut.items())
                or Path(shot["directory"]).is_absolute()
                or (archive / shot["directory"]).resolve() != source
                or file_digest(source / "manifest.json") != shot["manifest_sha256"]
                or not ready
                or cut["source"] + cut["last"] - cut["first"] > len(work["frames"])
            ):
                raise ValueError("Wrong take, source frame or rehearsal for " + key)
            projected.append({**shot, "key": key})
        film["files"].append(["Cut list", self.url(path)])
        film["stages"] = [{k: cut[k] for k in ("key", "first", "last", "source")} for cut in projected]
        film["centres"] = muse_cut.cut_path(projected, entries, picture.size)
        if picture == muse_cut.FIL:
            film["survey"] = muse_marks.cut_survey(projected, entries, picture.size)
            contacts = self.asset(archive, record, "Sound.json")
            film["files"].append(["Shoe contacts · JSON", self.url(contacts)])
        if "score_sha256" not in record["sound"]:
            film["foleyOnly"] = True
        return film

    @staticmethod
    def model_cards(assets, data):
        records = data["files"]
        page = assets["Casting.html"]
        text = page.read_text(encoding="utf8")
        header = '<script type="application/json" id="players">'
        cards = json.loads(text.partition(header)[2].partition("</script>")[0])
        if (
            not isinstance(cards, list)
            or any(
                not isinstance(c, dict) or any(k in c for k in ("index", "download", "hero")) for c in cards
            )
            or [c.get("key") for c in cards] != list(data["players"])
        ):
            raise ValueError("The player menu has changed")
        for index, card in enumerate(cards, 1):
            key = card["key"]
            actor = data["players"][key]
            model = actor["glb"]
            stem = f"Actor-{key}"
            glb = f"Players/{stem}.glb"
            if (
                not key.isascii()
                or not key.replace("-", "").replace("_", "").isalnum()
                or model["file"] != stem + ".glb"
                or model["joints"] != 104
                or glb not in records
                or records[glb] != card.get("sha256")
                or assets[glb].stat().st_size != card["size"]
                or actor["name"] != card["name"]
                or not 1 <= card["pages"] <= len(records)
                or any(f"Cards/{index}/{i}.js" not in records for i in range(1, card["pages"] + 1))
            ):
                raise ValueError("Missing or mismatched fitting for " + key)
        return cards

    def cast_models(self, name, level, room):
        """A fresh export may change topology and pigment, never the recorded fitting."""
        folder = self.root / (name + "-" + level)
        path = folder / "manifest.json"
        if not path.is_file():
            return
        data = manifest(path)
        native = room["data"]
        if (
            data.get("study") != "cast-models"
            or data.get("company_sha256") != room["receipt"]
            or data.get("viewer") != "Casting.html"
            or list(data["players"]) != list(native["players"])
        ):
            raise ValueError(f"{level} models belong to a different company")
        assets = {key: self.asset(folder, data, key) for key in data["files"]}
        cards = self.model_cards(assets, data)
        for original, row in zip(room["cards"], cards, strict=True):
            key = row["key"]
            actor = native["players"][key]
            exported = data["players"][key]
            model = exported["glb"]
            if (
                exported["layer_sha256"] != native["files"][actor["layer"]]
                or exported["fit_sha256"] != actor["fit_sha256"]
                or model["detail"] != level
                or model["skin_size"] not in (2048, 4096, 8192)
                or any(row.get(k) != v for k, v in original.items() if k not in ("pages", "sha256", "size"))
            ):
                raise ValueError(f"{level} fitting changed for {key}")
            row["skinSize"] = model["skin_size"]
        return {"url": self.url(assets["Casting.html"]), "cards": cards}

    def casting(self, name, *, independent=False):
        """Follow the same local card, downloadable mesh and layered Houdini actor."""
        folder = self.root / name
        if not (folder / "manifest.json").is_file():
            return
        data = manifest(folder / "manifest.json")
        receipt = self.root / "Tailored" / "manifest.json"
        if independent:
            receipt = recorded(folder.resolve(), data, "Company/manifest.json")
        component = file_digest(receipt)
        records = data["files"]
        if (
            data.get("study") != "cast"
            or data.get("structure") != "Company/Anatomy.usdc"
            or data.get("asset") != "Cast.usda"
            or data.get("scene") != "Casting.hiplc"
            or data.get("viewer") != "Casting.html"
            or not data.get("players")
            or data.get("component_sha256") != component
            or records.get("Company/manifest.json") != component
            or records.get("Company/Rebel-Muse.usdz") != manifest(receipt)["files"]["Rebel-Muse.usdz"]
        ):
            raise ValueError(f"Missing fitted casting room in {folder}")
        assets = {key: self.asset(folder, data, key) for key in records}
        page = assets["Casting.html"]
        cards = self.model_cards(assets, data)
        roster = json.loads(assets["Measurements.json"].read_bytes())
        if [r.get("role_id") for r in roster] != list(data["players"]) or data["structure"] not in records:
            raise ValueError("The player menu has changed")
        for key, actor in data["players"].items():
            if actor["layer"] != f"Players/Actor-{key}.usdc" or actor["layer"] not in records:
                raise ValueError("Missing or mismatched fitting for " + key)
        title = "La compagnie" if name == "La-Compagnie" else Path(name).name
        files = [
            (title + " · " + label, self.url(assets[key]))
            for label, key in (
                ("3D cast", "Casting.html"),
                ("Houdini", "Casting.hiplc"),
                ("USD", "Cast.usda"),
                ("Measurements", "Measurements.json"),
                ("Fitting notes", "Notes.md"),
            )
        ]
        room = {
            "url": self.url(page),
            "cards": cards,
            "files": files,
            "data": data,
            "receipt": file_digest(folder / "manifest.json"),
        }
        stage = self.cast_models(name, "Stage", room)
        hero = self.cast_models(name, "Hero", room)
        if stage:
            room.update(stage)
            files[0] = (title + " · 3D cast", stage["url"])
        if hero:
            room["hero"] = hero
            files.insert(1, (title + " · Hero", hero["url"]))
        return room

    def theatre(self, companies, *, prefix="", venue="theatre"):
        """Match each uninterrupted dolly move by the native layer it was measured on."""
        study, name = SETS[venue]
        title = muse_cut.STILLS[study][0]
        width = {"relais": 7, "verriere": 8, "papillon": 12}[study]
        model = name + ".glb"
        folder = self.root / prefix / name
        receipt = folder / "manifest.json"
        if not receipt.is_file():
            return
        data = manifest(receipt)
        projection = take_folder(self.root / title) / "manifest.json"
        if projection.is_file():
            native = manifest(projection)["files"].get("Backstage.usdc")
            if not native or data.get("source_sha256") != native:
                raise ValueError(f"The rehearsal and {title.replace('-', ' ')} use different sets")
        glb = data["glb"]
        files = data["files"]
        if (
            data.get("study") != "theatre"
            or data.get("set", "relais") != study
            or data["count"] != 144
            or glb["file"] != model
            or "Dolly.json" not in files
            or files.get(model) != glb["sha256"]
            or not 1 <= glb["pages"] <= len(files)
            or any(f"Cards/{i}.js" not in files for i in range(1, glb["pages"] + 1))
        ):
            raise ValueError("Incomplete rehearsal stage")
        assets = {key: self.asset(folder, data, key) for key in files}
        rails = json.loads(assets["Dolly.json"].read_bytes())

        def paths(item):
            if study != "papillon":
                return (item,)
            if not isinstance(item, dict) or item.keys() != {"Hero", "Stage"}:
                raise ValueError("Both fittings need a measured butterfly landing")
            return item.values()

        if (
            assets[model].stat().st_size != glb["size"]
            or not isinstance(rails, dict)
            or len(rails) != data["players"]
            or any(
                not isinstance(path, list)
                or len(path) != 144
                or any(
                    not isinstance(frame, list)
                    or len(frame) != width
                    or not all(type(v) in (int, float) and math.isfinite(v) for v in frame)
                    or frame[6] <= 0
                    or (width >= 8 and abs(frame[7]) >= 1)
                    or (study == "papillon" and frame[11] <= 0)
                    or frame[:3] == frame[3:6]
                    for frame in path
                )
                for row in rails.values()
                for path in paths(row)
            )
        ):
            raise ValueError("Invalid theatre camera or geometry")
        layers = []
        for company in companies:
            native = company["data"]
            for actor in native["players"].values():
                layers.append(native["files"][actor["layer"]])
        cameras = [rails.get(key) for key in layers]
        if not any(cameras):
            raise ValueError("The theatre has no camera for this cast")
        return {
            "index": self.url(folder / "Cards"),
            "size": glb["size"],
            "pages": glb["pages"],
            "cameras": cameras,
            **({"layers": layers} if study == "papillon" else {}),
            "download": self.url(assets[model]),
        }

    def add_stills(self, entry, folder, study, info, label):
        """Bind the prints to the camera record already verified for this film."""
        stills = self.print_set(
            self.root / (folder.name + "-Stills"),
            shot=info["files"]["shoot.json"],
            release=info["component_sha256"],
            take=study,
        )
        if stills:
            w, h = muse_cut.STILLS[study][2]
            entry.update(stills=stills, stillSize=(w, h))
            entry["files"].extend([f"{label} {f:03d} · {w} × {h}", url] for f, url in stills.items())

        if study == "secret":
            surfaces = {}
            for key in muse_cut.SURFACES:
                prints = self.print_set(
                    self.root / (folder.name + "-" + key.capitalize()),
                    shot=info["files"]["shoot.json"],
                    release=info["component_sha256"],
                    take=study,
                    surface=key,
                    negative=info,
                )
                if prints:
                    surfaces[key] = prints
            if surfaces:
                if set(surfaces) != set(muse_cut.SURFACES) or len({tuple(p) for p in surfaces.values()}) != 1:
                    raise ValueError("Supply the same frames for all three print surfaces")
                entry["surfaces"] = surfaces
                for key, prints in surfaces.items():
                    label = "Bare head" if key == "bare" else key.capitalize()
                    entry["files"].extend([f"{label} {f:03d} · PNG", url] for f, url in prints.items())

    def casting_page(self, companies, *, prefix="", film=None):
        """Keep inspection links on the precise company that played the scene."""
        lead = companies[0]
        stages = {}
        for key, (study, name) in SETS.items():
            if film and film != study:
                continue
            if venue := self.theatre(companies, prefix=prefix, venue=key):
                stages[key] = venue
                lead["files"].append((name + " · 3D set", venue["download"]))
        if film and not stages:
            return
        page = muse_cut.STILLS[film][0] + "-Casting.html" if film else "Casting.html"
        # Build paths relative to the original card folders before changing
        # the lead's link to the combined page at the edition root.
        self.rooms[page] = ([dict(c) for c in companies], stages)
        lead["url"] = page
        lead["views"] = {
            SETS[key][0]: key
            for key, venue in stages.items()
            if all(venue["cameras"][: len(lead["cards"])])
        }
        lead["files"].insert(0, ["Rehearse in 3D" if film else "Combined cast · 3D", page])

    def write_rooms(self, temp, modules):
        if not self.rooms:
            return
        if __package__:
            from . import casting_room
        else:
            import casting_room

        # Build every page before replacing any published one. A stale
        # archived fitting must never silently open on the newest model.
        for name, (companies, venues) in self.rooms.items():
            folder = temp / Path(name).stem
            folder.mkdir()
            casting_room.write_page(folder, casting_room.combine(companies), modules, **venues)
        for name in self.rooms:
            (temp / Path(name).stem / "Casting.html").replace(self.root / name)

    def relay(self, company, *, study="relais"):
        """Bind the dolly and every entrance to the photographed company."""
        folder = Path(muse_cut.STILLS[study][0])
        solo = study != "relais"
        if solo:
            # A later company can lead the interactive room. The film
            # still opens its own recorded fitting, including the bit parts.
            company = self.casting(folder.name + "-Cast/Studio", independent=True) or company
        archive = take_folder(self.root / folder)
        info = manifest(archive / "manifest.json")
        if not company or (
            info.get("cast_sha256") != company["receipt"]
            or info["files"].get("Cast.json") != company["receipt"]
            or info.get("component_sha256") != company["data"]["component_sha256"]
            or info.get("camera") != "/Cameras/Dolly"
            or info.get("detail") != "Hero"
        ):
            raise ValueError(f"The cast does not belong to {folder}")
        roster = company["data"]["players"]
        schedule = muse_marks.entrances(info, roster, solo=solo)
        centres = info["centres"]
        # Only the cast layers travel to the stage. A different wardrobe or
        # changed head must not lead back to a convincing but stale card.
        fitted = company["data"]["files"]
        for key in [
            "Cast.usda",
            "Measurements.json",
            "Company/Anatomy.usdc",
            "Company/manifest.json",
            "Company/Rebel-Muse.usdz",
            *(r["layer"] for r in roster.values()),
        ]:
            if info["files"].get(key) != fitted[key]:
                raise ValueError("The stage has a different fitting for " + key)
            self.asset(archive, info, key)
        for key in [
            "Cast.json",
            "Backstage.usdc",
            *(f"Pass{i + 1}.usda" for i in range(len(schedule)) if not solo),
            *(k for k in info["files"] if k.startswith("source/")),
        ]:
            self.asset(archive, info, key)
        shot = json.loads(self.asset(archive, info, "shoot.json").read_bytes())
        if any(
            shot.get(field) != info[field]
            for field in ("cast_sha256", "players", "entrances", "centres", "camera", "detail")
        ):
            raise ValueError("The published entrances differ from those recorded by the camera")
        work = self.film(folder, study, folder.name, (2, 1))
        if self.rooms and "views" not in company:
            self.casting_page([company], prefix=folder.name + "-Cast" if solo else "", film=study)
        if mode := company.get("views", {}).get(study):
            work["fitting"] = {"view": mode, "hero": bool(company.get("hero"))}
        work.update(
            casting=company["url"],
            entrances=[{**e, "name": roster[e["player"]]["name"]} for e in schedule],
            centres=centres,
        )
        if not solo:
            # Cut on velvet but show a face on the contact sheet.
            work["cues"] = [
                (e["first"] + round((e["last"] - e["first"]) * fraction), roster[e["player"]]["name"])
                for e, fraction in zip(schedule, (0.53, 0.53, 0.49, 0.49, 0.53, 0.91), strict=True)
            ]
        if solo or info.get("blocking") or shot.get("blocking") or "Blocking.json" in info["files"]:
            if info.get("blocking") != "Blocking.json" or shot.get("blocking") != info["blocking"]:
                raise ValueError(f"Missing blocking survey for {folder}")
            survey = self.asset(archive, info, "Blocking.json")
            if shot.get("inputs", {}).get("Blocking.json") != info["files"]["Blocking.json"]:
                raise ValueError("The blocking survey changed after exposure")
            work["survey"] = muse_marks.relay(json.loads(survey.read_bytes()), info)
            tracks = {
                "secret": "Joint, shoe and face tracks",
                "papillon": "Joint, shoe and paper tracks",
                "verriere": "Joint and shoe tracks",
                "relais": "Joint and shoe tracks",
            }[study]
            work["files"].append([tracks + " · JSON", self.url(survey)])
        location = {"relais": "Stage", "verriere": "Glasshouse", "papillon": "Passage", "secret": "Corridor"}[study]
        self.add_stills(work, folder, study, info, location)
        work["files"].extend(company["files"])
        if not info.get("sound", {}).get("source_sha256"):
            work["foleyOnly"] = True
        return work

    def short(self, actor: dict, study: str, *, refit=False) -> dict:
        """Bind both GLB resolutions and the rehearsal to the filmed actor, set and clock."""
        evening = study == "bleue"
        stem, count, aspect = ("Heure-Bleue", 144, (2, 1)) if evening else ("Le-Sourire", 96, (9, 5))
        label, kind = ("Arcade", "passage") if evening else ("Pair", "pair")
        cast = ["Promenade"] if evening else ["Reader", "Conjuror"]
        folder = Path(stem + ("-Refit" if refit else ""))
        source = take_folder(self.root / folder)
        info = manifest(source / "manifest.json")
        if refit and (
            evening
            or info.get("structure") != "Company/Anatomy.usdc"
            or info["structure"] not in info["files"]
        ):
            raise ValueError("The second smile needs its own fitted head")
        receipt = self.root / ("Tailored" if evening else "Close-Up") / "manifest.json"
        model = manifest(receipt)
        component = file_digest(receipt)
        company = ("Rebel-Muse.usdz",) if evening else ("Rebel-Muse.usdz", "La-Doublure.usdc")
        if (
            info.get("avatar_sha256") != actor["receipt"]
            or info.get("component_sha256") != component
            or info.get("finish") != "CloseUp"
            or model.get("finish") != "CloseUp"
            or info["files"].get("Company/manifest.json") != component
            or any(info["files"].get("Company/" + k) != model["files"][k] for k in company)
            or (evening and model.get("tieFit") != "Fitted")
        ):
            raise ValueError(f"{stem} needs its own character and set")
        for name in info["files"]:
            if name.startswith(("Company/", "source/")):
                self.asset(source, info, name)
        self.asset(source, info, "shoot.json")
        shot = info["files"]["shoot.json"]
        entry = self.film(folder, study, stem, aspect, frame_count=count)
        self.add_stills(entry, folder, study, info, label)
        if evening:
            for title, name in (("Arcade · USD", "Arcade.usdc"), ("Footsteps", "Sound.json")):
                entry["files"].append([title, self.url(self.asset(source, info, name))])
        guides = set()
        # Only model releases matched to this take may drive its rehearsal.
        models = {}
        for level, size in (("Stage", 2048), ("Hero", 8192)):
            pack = self.root / f"{folder.name}-{level}"
            if not (pack / "manifest.json").is_file():
                continue
            release = manifest(pack / "manifest.json")
            if (
                release.get("study") != kind
                or release.get("shoot_sha256") != shot
                or release.get("component_sha256") != component
                or release.get("count") != count
                or release.get("fps") != FPS
                or release.get("roles") != cast
                or release.get("detail") != level
                or release.get("skin_size") != size
                or release.get("asset") != stem + ".glb"
                or (evening and (release.get("samples") != 3 * count or release.get("camera") != "Dolly"))
            ):
                raise ValueError(f"The {level} GLB must come from this {stem} take")
            glb = self.asset(pack, release, release["asset"])
            models[file_digest(pack / "manifest.json")] = release["files"][release["asset"]]
            entry["files"].append(
                [f"{label} · {level} GLB · {round(glb.stat().st_size / 1e6)} MB", self.url(glb)]
            )
            notes = self.asset(pack, release, "Notes.md")
            if release["files"]["Notes.md"] not in guides:
                entry["files"].append([f"{label} · import notes", self.url(notes)])
                guides.add(release["files"]["Notes.md"])
        self.rehearsal(self.root / folder, entry, info, models=models)
        return entry

    def screen_test(self, actor: dict, *, close_up=False) -> dict:
        folder = Path("Second-Sitting" if close_up else "La-Doublure")
        source = take_folder(self.root / folder)
        info = manifest(source / "manifest.json")
        library = self.root / "Repertoire" / "manifest.json"
        if info.get("avatar_sha256") != actor["receipt"] or info.get("repertoire_sha256") != file_digest(
            library
        ):
            raise ValueError("The screen test needs its own performance library")
        if close_up:
            receipt = self.root / "Close-Up" / "manifest.json"
            model = manifest(receipt)
            digest = file_digest(receipt)
            if (
                info.get("finish") != "CloseUp"
                or model.get("finish") != "CloseUp"
                or info.get("component_sha256") != digest
            ):
                raise ValueError("The second sitting needs the close-up character")
            assets = {"manifest.json": digest, "Rebel-Muse.usdz": model["files"]["Rebel-Muse.usdz"]}
            first = take_folder(self.root / "La-Doublure")
            if (first / "manifest.json").is_file():
                original = manifest(first / "manifest.json")
                setup = ("camera", "detail", "width", "height", "samples", "shutter", "cast", "marks")
                if (
                    model.get("source_shoot_sha256")
                    != file_digest(self.asset(first, original, "shoot.json"))
                    or any(info[k] != original[k] for k in setup)
                    or any(info["files"][k] != original["files"][k] for k in ("Studio.usdc", "Foley.wav"))
                ):
                    raise ValueError("Different studio, staging or timing between the two sittings")
        else:
            assets = {
                name: digest
                for name, digest in manifest(library)["files"].items()
                if name.startswith(("Acting/", "Cast/"))
            }
        for name, digest in assets.items():
            relative = "Company/" + name
            if info["files"].get(relative) != digest:
                raise ValueError(f"Changed screen test asset {name}")
            self.asset(source, info, relative)
        self.asset(source, info, "Studio.usdc")
        entry = self.film(folder, "doublure", "La-Doublure", (9, 5), frame_count=360)
        self.rehearsal(self.root / folder, entry, info, actor)
        return entry

    def sculpture(self, actor: dict, printed: bool, *, component: str | None = None) -> dict:
        """Match a high-resolution browser rig to both original camera stages."""
        folder = self.root / ("Dressing-Room" if component else "Sculpture")
        path = folder / "manifest.json"
        record = manifest(path)
        if (
            record.get("study") != "sculpture"
            or record.get("component_sha256") != component
            or (component and (record.get("finish"), record.get("tieFit")) != ("CloseUp", "Fitted"))
            or record.get("avatar_sha256") != actor["receipt"]
            or (record.get("detail"), record.get("joints"), record.get("skin_size")) != ("Hero", 104, 8192)
            or record.get("page") != "Sculpture.html"
        ):
            raise ValueError("Unexpected sculpture or character release")
        page = self.asset(folder, record, "Sculpture.html")
        measurements = self.asset(folder, record, "Lenses.json")
        lenses = json.loads(measurements.read_text(encoding="utf8"))
        for view, roll, held in (("figure", "Revolution", 61.5), ("hair", "Coiffure", 118.0)):
            lens = lenses.get(view, {})
            if lens.get("pose") != held or len(lens.get("camera", [])) != 144:
                raise ValueError(f"Incomplete {view} lens in {measurements}")
            if printed:
                # The assembled programme has already verified these stages on disk.
                take = manifest(self.root / roll / "manifest.json")
                if take["files"]["Theatre.usdc"] != record["stages"][view]:
                    raise ValueError(f"Sculpture and {view} print use different stages")
        return {
            "url": self.url(page),
            "mb": round(page.stat().st_size / 1e6),
            "files": [
                ["Sculpture · 8K", self.url(page)],
                ["Studio cameras", self.url(measurements)],
                ["Sculpture manifest", self.url(path)],
            ],
        }

    def in_the_round(self, actor: dict) -> dict | None:
        """Pair completed rotations of the same fitted character by source frame number."""
        folders = (self.root / "Revolution", self.root / "Coiffure")
        if not all((folder / "manifest.json").is_file() for folder in folders):
            return None
        rolls, receipts = [], {}
        files = [*actor["files"]]
        for folder, view, style, pose in zip(
            folders, ("figure", "hair"), ("Fedora", "Loose"), (61.5, 118.0), strict=True
        ):
            record = folder / "manifest.json"
            data = manifest(record)
            if (
                (data.get("view"), data.get("styling"), data.get("pose")) != (view, style, pose)
                or data.get("camera") != "/Cameras/Fitting"
                or data.get("detail") != "Hero"
                or data.get("fit") != actor["data"]["fit"]
                or data.get("scene") != "Stage.hiplc"
            ):
                raise ValueError(f"Unexpected model, held pose or lens at {record}")
            self.cast(folder, data, actor, prefix="")
            roll = self.film(folder, "turntable", "Turntable", (4, 5))
            rolls.append(roll)
            receipts[view] = file_digest(record)
            files.extend(
                [
                    [view.title() + " · MP4", roll["movie"]],
                    [view.title() + " · Scene", self.url(folder / data["scene"])],
                    [view.title() + " · USD", self.url(self.asset(folder, data, "Theatre.usdc"))],
                    [view.title() + " · Manifest", self.url(record)],
                ]
            )
            self.asset(folder, data, "Foley.wav")
        left, right = rolls
        if left["size"] != right["size"]:
            raise ValueError("The two turntables need matching resolutions")
        width, height = left["size"]
        size, count = (width * 2, height), len(left["frames"])
        # Assemble in a sibling folder. A failed encode must leave an existing
        # publication usable. Only the movie is new, both PNG rolls stay in place.
        output = self.root / "In-the-Round"
        name = "In-the-Round.mp4"
        if not output.exists():
            self.verify_links()
            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                stage = Path(tmp) / output.name
                stage.mkdir()
                encode_plates(
                    folders[0], stage / name, size, count, partner=folders[1], ffprobe=self.ffprobe
                )
                write_report(
                    stage / "manifest.json",
                    {"sources": receipts, "files": {name: file_digest(stage / name)}},
                )
                stage.rename(output)
        receipt = output / "manifest.json"
        joint = manifest(receipt)
        if joint.get("sources") != receipts:
            raise ValueError("In the round belongs to different source takes")
        movie = self.asset(output, joint, name)
        inspect_master(movie, size, 0.0, self.ffprobe, frame_count=count)
        files.append(["Paired film manifest", self.url(receipt)])
        return {
            "movie": self.url(movie),
            "size": size,
            "fps": FPS,
            "frames": left["frames"],
            "mate": right["frames"],
            "files": files,
            "avatar": actor["viewer"],
        }

    def fittings(self, folder: Path, actor: dict | None, entry: dict) -> None:
        """Attach the full-figure plate only to the character and study that were fitted."""
        if not actor:
            raise ValueError("The figure study needs its Muse character release")
        folder = self.root / folder
        receipt = folder / "manifest.json"
        data = manifest(receipt)
        if (
            data.get("study") != "fittings"
            or data.get("scene") != "Fittings.hiplc"
            or data.get("camera") != "/Cameras/Portrait"
            or data.get("cast") != actor["receipt"]
        ):
            raise ValueError(f"Unexpected fittings camera or cast at {receipt}")
        self.cast(folder, data, actor)
        image = self.asset(folder, data, "Tailoring.png")
        study = self.asset(folder, data, "Study.png")
        guide = self.asset(folder, data, "Registration.json")
        grid = image_size(study)
        size = image_size(image)
        if (
            grid != (1024, 1536)
            or size != (data["width"], data["height"])
            or size[0] * 3 != size[1] * 2
            or data["files"]["Study.png"] != actor["data"].get("study_sha256")
        ):
            raise ValueError("Print and painted figure study do not match the fitting")
        record = json.loads(guide.read_text(encoding="utf8"))
        figures = record["figures"]
        if record["grid"] != list(grid) or set(figures) != {"Standing", "Walking"}:
            raise ValueError("Expected both sittings on the figure study grid")
        guides = []
        heads = {}
        for name, figure in figures.items():
            if len(figure["joints"]) != actor["data"]["joints"]:
                raise ValueError(f"Incomplete skeleton for {name}")
            # The hair and hat are part of the silhouette. Legacy sheets
            # only measured the garment, without the lower edge of the face.
            if "chin" in figure:
                top, bottom = figure["bounds"][1::2]
                chin = figure["chin"]
                x = figure["joints"]["head"][0]
                if not (0 <= top < chin < bottom <= grid[1] and 0 < x < grid[0]):
                    raise ValueError(f"Invalid {name} head measurement")
                heads[name] = [x, top, chin, bottom]
            for mark in ("waist", "hip"):
                sample = figure["garment"][mark]
                left, right = sample["edges"]
                y = sample["row"]
                if not (
                    0 <= left < right <= grid[0]
                    and 0 <= y < grid[1]
                    and abs(right - left - sample["width"]) < 0.002
                ):
                    raise ValueError(f"Invalid {name} garment section at {mark}")
                guides.append([name, mark, y, left, right])
        entry["figure"] = {
            "anchor": self.url(study),
            "print": self.url(image),
            "size": size,
            "grid": grid,
            "guides": guides,
            "heads": heads,
        }
        for title, path in (
            ("Figure print", image),
            ("Figure painting", study),
            ("Garment measurements", guide),
            ("Studio scene", self.asset(folder, data, data["scene"])),
            ("Studio notes", self.asset(folder, data, "Notes.md")),
        ):
            entry["files"].append([title, self.url(path)])

    def comparison(self, folder: Path, actor: dict | None, refit: dict | None, entry: dict) -> None:
        """Two shots of one figure study. A live fit can reference either side of the export."""
        if "figure" not in entry or not refit:
            raise ValueError("The second print needs the original fitting and its studio character")
        data = manifest(self.root / folder / "manifest.json")
        fit = data.get("fit") or {}
        if any(fit.get(key) != value for key, value in refit["data"]["fit"].items()):
            raise ValueError("Studio print and character have different fitting controls")
        current = self.select_actor(self.root / folder, data, actor, refit)
        record = {"files": []}
        self.fittings(folder, current, record)
        entry["refit"] = {**record["figure"], "avatar": refit["viewer"]}
        entry["files"].extend(["Studio · " + name, url] for name, url in refit["files"] + record["files"])
        entry["files"].append(["Studio fitting room · 3D", refit["viewer"]])

    def performance(
        self, package: Path, entry: dict, actor: dict | None, *, clip="Promenade", alternate=None
    ) -> None:
        """Check the cast and its optional links against the take that will actually play."""
        package = self.root / package
        archive = take_folder(package)
        path = archive / "manifest.json"
        data = manifest(path)
        if clip == "Garden":
            if not data.get("component"):
                self.rehearsal(package, entry, data)
                return
            styles, camera = (["Loose", "Fedora"],), "/Cameras/Garden"
            if (data.get("turn"), data.get("wipe")) != (49, 133):
                raise ValueError(f"Unexpected garden cuts in {path}")
        elif clip == "Touch":
            styles, camera = (["Fedora", "Loose"],), "/Cameras/Glass"
        else:
            styles, camera = ("Fedora", "Loose"), "/Cameras/Passage"
        if (
            data.get("styling") not in styles
            or data.get("component") != "Cast/Rebel-Muse.usda"
            or data.get("camera") != camera
            or data.get("clip") != clip
        ):
            raise ValueError(f"Unexpected cast or camera in {path}")
        if data.get("direction"):
            entry["direction"] = data["direction"]
        actor = self.select_actor(archive, data, actor, alternate)
        if clip == "Garden":
            players = self.asset(archive, data, "Cast/Players.usda")
            entry["files"].append(["Garden cast · USD", self.url(players)])
        cast = self.cast(archive, data, actor)
        files = entry["files"]
        files.append(["Cast manifest", self.url(cast)])
        if actor:
            entry["avatar"] = actor["viewer"]
            files.extend(actor["files"])

        self.rehearsal(package, entry, data, actor)

    def rehearsal(
        self, package: Path, entry: dict, data: dict, actor: dict | None = None, *, models: dict | None = None
    ) -> None:
        """Use only the camera and models published from this exact take."""
        rehearsal = package / "Rehearsal"
        if not rehearsal.exists():
            return
        archive = take_folder(package)
        path = archive / "manifest.json"
        files = entry["files"]
        garden = data.get("study") == "poste"
        smile = data.get("study") == "smile"
        evening = data.get("study") == "bleue"
        studio = evening or smile or data.get("study") == "doublure"
        insert = data.get("clip") == "Bookmark"
        mirror = data.get("clip") == "Touch"
        style = (
            "Loose / Fedora" if studio or (garden and not data.get("component")) else data.get("styling")
        )
        if evening:
            style = "Loose"
        direction = data.get("direction") or {}
        walk = not (garden or insert or mirror or studio)
        directed = walk and (direction.get("gather") or (style == "Fedora" and direction.get("salute")))
        points = 11 if garden else 20 if insert or mirror else 104
        receipt = rehearsal / "manifest.json"
        record = manifest(receipt)
        if studio:
            joints = 10 if evening else 6 if smile else 44
            points = joints + record.get("surface_points", 0)
        if (
            record.get("study") != "continuity"
            or record.get("source_manifest_sha256") != file_digest(path)
            or record.get("take") != archive.name
            or record.get("page") != "On-Set.html"
            or record.get("count") != len(entry["frames"])
            or record.get("styling") != style
            or record.get("points" if garden or mirror or studio else "joints") != points
            or (
                walk
                and not directed
                and actor
                and record.get("glb_sha256")
                != actor["data"]["files"][walk_file(actor["data"]["files"], style)]
            )
        ):
            raise ValueError("Rehearsal differs from the film or character")
        camera = self.asset(rehearsal, record, "Camera.json")
        shot = json.loads(camera.read_text(encoding="utf8"))
        if (
            shot.get("take") != "../" + quote(archive.name, safe="") + "/"
            or shot.get("movie") != data["movie"]["mp4_path"]
            or shot.get("styling") != style
            or tuple(shot.get("size", ())) != entry["size"]
            or len(set(shot["names"])) != points
            or len(shot["frames"]) != record["count"]
        ):
            raise ValueError("Rehearsal camera or frame range differs from the film")
        if directed:
            # The sleeve and the hand are shot-local correctives. The
            # default walk has no corresponding animation or mesh.
            name = "Le-Salut.glb"
            if record.get("glb_sha256") != record["files"].get(name) or any(
                len(f["marks"]) != 3 * points for f in shot["frames"]
            ):
                raise ValueError("Rehearsal differs from the directed walk")
            files.append(["Directed walk · GLB", self.url(self.asset(rehearsal, record, name))])
        elif garden:
            titles = {"Billet": "Garden and card", "Reader": "Reader", "Conjuror": "Conjuror"}
            digests = record.get("glb_sha256")
            if (
                not isinstance(digests, dict)
                or digests.keys() != titles.keys()
                or set(shot.get("roles", {})) != titles.keys()
                or any(
                    bool(shot["roles"][role].get("skinned")) != bool(data.get("component"))
                    for role in ("Reader", "Conjuror")
                )
                or data.get("camera") != "/Cameras/Garden"
                or (data.get("turn"), data.get("wipe")) != (49, 133)
            ):
                raise ValueError("Garden cast or camera differs from the film")
            for role, title in titles.items():
                name = role + ".glb"
                if digests[role] != record["files"].get(name):
                    raise ValueError("Changed garden model: " + role)
                files.append([title + " · GLB", self.url(self.asset(rehearsal, record, name))])
            for tick, row in enumerate(shot["frames"], 1):
                roles = {"Billet"} if tick < 146 else set()
                if tick >= 49:
                    roles.add("Reader" if tick < 133 else "Conjuror")
                if set(row.get("active", [])) != roles or len(row["marks"]) != 3 * points:
                    raise ValueError(f"Wrong garden performance at frame {tick}")
        elif smile or evening:
            cast = ["Promenade"] if evening else ["Reader", "Conjuror"]
            stem = "Heure-Bleue" if evening else "Le-Sourire"
            if (
                not models
                or record.get("ensemble_sha256") not in models
                or record.get("glb_sha256") != {"model": models[record["ensemble_sha256"]]}
                or any(bool(shot.get(k)) != smile for k in ("pair", "loop", "silent"))
                or bool(shot.get("evening")) != evening
                or set(shot.get("studio", {})) != set(cast)
                or record.get("surface_points") != (15 if evening else 20)
                or any(
                    row.get("active") != cast or len(row["marks"]) != 3 * points for row in shot["frames"]
                )
            ):
                raise ValueError(f"{stem} rehearsal needs the filmed cast and landmarks on every frame")
        elif studio:
            cast = {role["name"]: role for role in data["cast"]}
            roles = shot.get("studio", {})
            library = "Close-Up-Ensemble" if data.get("finish") == "CloseUp" else "Ensemble"
            receipt_path = self.root / library / "manifest.json"
            models = record.get("glb_sha256", {})
            if (
                len(cast) != 6
                or roles.keys() != cast.keys()
                or not isinstance(models, dict)
                or models.keys() != {"model", "hand", "room"}
                or record.get("ensemble_sha256") != file_digest(receipt_path)
                or models["hand"] != manifest(receipt_path)["files"]["Bookmark.glb"]
                or any(
                    part.get(key) != cast[k][key]
                    for k, part in roles.items()
                    for key in ("start", "end", "source")
                )
            ):
                raise ValueError("The studio rehearsal needs all six original performances")
            surfaces = sum(len(r.get("surfaces", ())) for r in roles.values())
            if surfaces != record.get("surface_points", 0):
                raise ValueError("Studio surface points differ from the camera record")
            if surfaces and not 0 <= shot["frames"][305].get("separation", -1) <= 0.1:
                raise ValueError("Missing contact between the two index pads")
            for tick, row in enumerate(shot["frames"], 1):
                expected = [k for k, part in cast.items() if part["start"] <= tick <= part["end"]]
                if row.get("active") != expected or len(row["marks"]) != 3 * points:
                    raise ValueError(f"Different studio cast at frame {tick}")
        elif mirror:
            name = "Le-Miroir.glb"
            probes = shot.get("mirror", [])
            if (
                record.get("glb_sha256") != record["files"].get(name)
                or len(probes) != points
                or probes[0].get("mesh") != "Visitor_RightHand"
                or probes[points // 2].get("mesh") != "Answer_RightHand"
                or any(
                    len(row["marks"]) != 3 * points or row.get("separation", -1) < 0
                    for row in shot["frames"]
                )
            ):
                raise ValueError("Mirror needs both hands and their measured separation")
            files.append(["Both players and frame · GLB", self.url(self.asset(rehearsal, record, name))])
        elif insert:
            name = "Le-Signet.glb"
            if (
                not shot.get("card")
                or record.get("glb_sha256") != record["files"].get(name)
                or not all(len(f["marks"]) == 63 for f in shot["frames"])
            ):
                raise ValueError("Gesture differs from the insert")
            files.append(["Gesture and café table · GLB", self.url(self.asset(rehearsal, record, name))])
        entry["centres"] = muse_cut.detail_path(data.get("study"), shot)
        if survey := muse_marks.survey(data.get("study"), shot):
            entry["survey"] = survey
        entry["rehearsal"] = self.url(self.asset(rehearsal, record, record["page"]))
        files.extend(
            [
                [
                    "Camera and landmarks"
                    if garden or mirror or smile or evening
                    else "Camera and joint marks",
                    self.url(camera),
                ],
                ["Rehearsal manifest", self.url(receipt)],
            ]
        )

    def portrait(self, folder: Path) -> dict:
        folder = self.root / folder
        files = [["Portrait folder", self.url(folder)]]
        survey = folder / "Survey"
        metadata = survey / "survey_manifest.json"
        data = manifest(metadata)
        anchor = self.asset(survey, data, "Anchor.png")
        width, height = data["grid"]
        if image_size(anchor) != (2 * width, height) or width * 4 != height * 3:
            raise ValueError(f"Expected a registered diptych at {anchor}")
        with Image.open(anchor) as image:
            rgb = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
            if rgb != data["reference_rgb_sha256"]:
                raise ValueError(f"Reference differs from the survey at {anchor}")

        prints, sizes = [], []
        for key, title in (("front", "Front"), ("turn", "Smile")):
            view = folder / key
            path = checked(view / "manifest.json", data["studies"][key])
            sitting = manifest(path)
            picture = self.asset(view, sitting, "Portrait.png")
            size = image_size(picture)
            if (
                sitting["study"] != key
                or size != (sitting["width"], sitting["height"])
                or size[0] * height != width * size[1]
            ):
                raise ValueError(f"Unexpected portrait dimensions or view at {path}")
            prints.append(self.url(picture))
            sizes.append(size)
            files.append([title + " print", self.url(picture)])
            files.append([title + " scene", self.url(self.asset(view, sitting, "Portrait.hiplc"))])
            if "Clay.png" in sitting["files"]:
                files.append([title + " clay study", self.url(self.asset(view, sitting, "Clay.png"))])
        if sizes[0] != sizes[1]:
            raise ValueError("The two prints must share one resolution")
        files += [["Reference painting", self.url(anchor)], ["Survey manifest", self.url(metadata)]]
        return {
            "size": sizes[0],
            "grid": (width, height),
            "prints": prints,
            "anchor": self.url(anchor),
            "survey": self.url(folder / "Survey.html"),
            "smile": self.url(folder / "Smile.html"),
            "files": files,
        }


def audition(root: Path, names, modules: Path) -> Path:
    """Rebuild an independent room from finished casts without opening a film."""
    if not modules or not names:
        raise ValueError("Supply one or more cast folders and --cast-modules")
    programme = Programme(root, "", batch_links=True)
    if (programme.root / "manifest.json").exists():
        raise ValueError("Use the parent folder of the sealed companies")
    companies = []
    for name in names:
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Name each cast directly inside the review folder")
        folder = programme.root / name
        if folder.resolve() != folder:
            raise ValueError(f"Expected a local company at {folder}")
        room = programme.casting(name, independent=True)
        if not room:
            raise ValueError(f"No recorded cast in {folder}")
        companies.append(room)
    programme.casting_page(companies)
    programme.verify_links()
    with tempfile.TemporaryDirectory(dir=programme.root) as scratch:
        programme.write_rooms(Path(scratch), modules)
    return programme.root / "Casting.html"


def build(
    root: Path,
    *,
    poste: Path | None = None,
    without_poste=False,
    character=False,
    cast_modules: Path | None = None,
    passante: Path | None = None,
    signet: Path | None = None,
    miroir: Path | None = None,
    dame: Path | None = None,
    avatar: Path | None = None,
    fittings: Path | None = None,
    studio_avatar: Path | None = None,
    studio_print: Path | None = None,
    basalt=Path("Basalt-Steps"),
    crosswind=Path("Crosswind"),
    portrait=Path("Rebel-Muse-V"),
    ffprobe="ffprobe",
) -> Path:
    programme = Programme(root, ffprobe, batch_links=True)
    if cast_modules and not character:
        raise ValueError("Use --character with --cast-modules")
    entries = {}
    first = poste or Path("Poste-Restante")
    cast = avatar or Path("Rebel-Muse-Avatar")
    actor = None
    if avatar is not None or (root / cast / "manifest.json").is_file():
        actor = programme.actor(cast)
    adjusted = studio_avatar or Path("Rebel-Muse-Studio")
    alternate = None
    if studio_avatar is not None or (root / adjusted / "manifest.json").is_file():
        alternate = programme.refit(adjusted, actor)
    if not without_poste and (poste is not None or (take_folder(root / first) / "manifest.json").is_file()):
        entries["poste"] = programme.film(first, "poste", "Poste-Restante", (5, 3), frame_count=216)
        programme.performance(first, entries["poste"], actor, clip="Garden", alternate=alternate)
    insert = signet or Path("Le-Signet")
    if signet is not None or (take_folder(root / insert) / "manifest.json").is_file():
        entries["signet"] = programme.film(insert, "signet", "Le-Signet", (37, 20), frame_count=72)
        programme.performance(insert, entries["signet"], actor, clip="Bookmark", alternate=alternate)
    walk = passante or Path("La-Passante")
    if passante is not None or (take_folder(root / walk) / "manifest.json").is_file():
        entries["passante"] = programme.film(walk, "passante", "La-Passante", (37, 20))
        programme.performance(walk, entries["passante"], actor, alternate=alternate)
    reflection = miroir or Path("Le-Miroir")
    if miroir is not None or (take_folder(root / reflection) / "manifest.json").is_file():
        entries["miroir"] = programme.film(reflection, "miroir", "Le-Miroir", (37, 20), frame_count=120)
        programme.performance(reflection, entries["miroir"], actor, clip="Touch", alternate=alternate)
    edit = dame or Path("La-Dame-de-Coeur")
    if not without_poste and (dame is not None or (take_folder(root / edit) / "manifest.json").is_file()):
        sources = {"poste": first, "signet": insert, "passante": walk, "miroir": reflection}
        entries = {"dame": programme.edit(edit, sources, entries), **entries}
    if character:
        if not alternate or any(entry.get("avatar") != alternate["viewer"] for entry in entries.values()):
            raise ValueError("The character programme needs the same Studio model in every shot")
        entries["muse"] = {"figureOnly": True, "files": []}
    else:
        entries["basalt"] = programme.film(basalt, "courtyard", "Basalt-Steps", (16, 9))
        entries["crosswind"] = programme.film(crosswind, "crosswind", "Crosswind", (12, 5))
        entries["muse"] = programme.portrait(portrait)
    if actor:
        entries["muse"]["avatar"] = actor["viewer"]
        entries["muse"]["files"].extend(actor["files"])
    studio = fittings or Path("Fittings")
    if fittings is not None or (root / studio / "manifest.json").is_file():
        programme.fittings(studio, actor, entries["muse"])
    new_print = studio_print or Path("Fittings-Study")
    if studio_print is not None or (root / new_print / "manifest.json").is_file():
        programme.comparison(new_print, actor, alternate, entries["muse"])
    if character:
        muse = entries.pop("muse")
        if "refit" not in muse:
            raise ValueError("The character programme needs both full-length fitting prints")
        muse.update(size=muse["figure"]["size"], anchor=muse["figure"]["anchor"])
        if (root / "Repertoire" / "manifest.json").is_file():
            sources = {"poste": first, "signet": insert, "passante": walk, "miroir": reflection}
            roles = programme.repertoire(
                alternate, {key: path for key, path in sources.items() if key in entries}
            )
            details = programme.detail(alternate, roles)
            screenings = {}
            if (take_folder(root / "Heure-Bleue") / "manifest.json").is_file():
                screenings["bleue"] = programme.short(alternate, "bleue")
            for key, folder, study in (
                ("encore", "Second-Sitting", details),
                ("doublure", "La-Doublure", roles),
            ):
                if (take_folder(root / folder) / "manifest.json").is_file():
                    work = programme.screen_test(alternate, close_up=key == "encore")
                    if study and study.get("stills"):
                        work["stills"] = study["stills"]
                    screenings[key] = work
            if (take_folder(root / "Le-Sourire-Refit") / "manifest.json").is_file():
                screenings["visage"] = programme.short(alternate, "smile", refit=True)
            if (take_folder(root / "Le-Sourire") / "manifest.json").is_file():
                screenings["sourire"] = programme.short(alternate, "smile")
            company = programme.casting("La-Compagnie")
            spectrum = programme.casting("Spectrum")
            solos = [
                key
                for key in ("verriere", "papillon", "secret")
                if (take_folder(root / muse_cut.STILLS[key][0]) / "manifest.json").is_file()
            ]
            refit = (
                programme.casting("Promenade/Studio", independent=True) if cast_modules or solos else None
            )
            if cast_modules and (company or refit):
                companies = [refit] if refit else [item for item in (company, spectrum) if item]
                programme.casting_page(companies, prefix="Promenade" if refit else "")
            if refit:
                muse["files"].extend(refit["files"])
            if company or refit:
                muse["casting"] = (refit or company)["url"]
            if company:
                muse["files"].extend(company["files"])
                if "visage" in screenings:
                    screenings["visage"]["casting"] = company["url"]
            if spectrum:
                muse["files"].extend(spectrum["files"])
            if (take_folder(root / "Le-Relais") / "manifest.json").is_file():
                film = programme.relay(company)
                if spectrum:
                    film["spectrum"] = spectrum["url"]
                    film["files"].extend(spectrum["files"])
                screenings = {"relais": film, **screenings}
            entries = {**screenings, **entries}
            if not without_poste and (take_folder(root / muse_cut.STEM) / "manifest.json").is_file():
                entries = {"tour": programme.tour(alternate, entries), **entries}
            for key in solos:
                entries = {key: programme.relay(refit, study=key), **entries}
            if (take_folder(root / muse_cut.FIL.stem) / "manifest.json").is_file():
                combined = programme.tour(alternate, entries, picture=muse_cut.FIL)
                entries = {"fil": combined, **entries}
            if details:
                entries["closeup"] = details
            if roles.get("spreads"):
                entries["repertoire"] = roles
            else:
                muse["files"].extend(roles["files"])
        rotations = programme.in_the_round(alternate)
        if rotations:
            entries["turns"] = rotations
        if (root / "Sculpture" / "manifest.json").is_file():
            sculpture = programme.sculpture(alternate, bool(rotations))
            for item in (muse, rotations):
                if item:
                    item["sculpture"] = sculpture["url"]
                    item["sculptureMB"] = sculpture["mb"]
                    item["files"].extend(sculpture["files"])
        if (root / "Dressing-Room/manifest.json").is_file():
            wardrobe = programme.dressing_room(alternate, bool(rotations))
            for item in (
                muse,
                *(entries.get(key) for key in ("tour", "bleue", "closeup", "sourire", "encore")),
            ):
                if item:
                    item["dressing"] = wardrobe["url"] + "#figure=1"
                    item["dressingMB"] = wardrobe["mb"]
            muse["files"][:0] = [["Tailored · " + label, path] for label, path in wardrobe["files"]]
        entries["muse"] = muse
    lag = entries.get("miroir", {}).get("direction", {}).get("lag", 23)
    answer = "One hand stays" if lag >= 14 else "Withdrawal"
    for key, work in entries.items():
        work.update(NOTES[{"encore": "doublure", "visage": "sourire"}.get(key, key)])
        if key == "visage":
            work.update(
                tech="Karma XPU  ·  Revised sculpt  ·  Silent loop",
                poster=58,
                cues=[(58 if f == 50 else f, text) for f, text in work["cues"]],
            )
        if key in ("fil", "tour", "relais", "verriere", "papillon", "secret") and work.get("foleyOnly"):
            work["tech"] = "Houdini  ·  Stereo foley"
        if key == "encore":
            work["tech"] = "Houdini  ·  Close-up model  ·  Stereo foley"
        if work.get("figureOnly"):
            work["title"] = "Fittings"
        if key == "miroir" and lag != 23:
            work["synopsis"] = "A woman meets her double in the bookshop mirror."
            work["cues"] = [(f, answer if f == 76 else text) for f, text in work["cues"]]
        if key == "passante" and work.get("direction", {}).get("fedora") is False:
            work["cues"] = [(f, "A glance" if f == 120 else text) for f, text in work["cues"]]
        if "miroir" in work.get("reels", ()):
            work["synopsis"] = (
                "A playing card predicts her hat. In the bookshop mirror, a stranger knows her next move."
            )
            work["cues"] = [
                (1, "The calling card"),
                (49, "The reader"),
                (131, "A gust of red"),
                (217, "The bookmark"),
                (289, "Past the bookshop"),
                (433, "A familiar face"),
                (508, answer),
                (545, "A knowing smile"),
            ]
    programme.verify_links()
    template = Path(__file__).with_suffix(".html.in").read_text(encoding="utf8")
    # Keep even unusual filenames inert inside the JSON data block.
    payload = json.dumps(entries, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    page = template.replace("__PROGRAMME__", payload.replace("<", r"\u003c"))
    destination = root / ("Rebel-Muse.html" if character else PAGE)
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        tmp = Path(scratch) / PAGE
        tmp.write_text(page, encoding="utf8", newline="\n")
        programme.write_rooms(Path(scratch), cast_modules)
        tmp.replace(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Review folder containing the take and portrait packages")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--cast-only",
        nargs="+",
        metavar="COMPANY",
        help="Only publish Casting.html for these local cast folders",
    )
    mode.add_argument(
        "--character",
        action="store_true",
        help="Build Rebel-Muse.html with the Studio cast, fittings, completed films and paired rotations",
    )
    parser.add_argument(
        "--cast-modules",
        type=Path,
        help="Bundle one Casting.html over the verified rosters with Three.js and esbuild",
    )
    feature = parser.add_mutually_exclusive_group()
    feature.add_argument(
        "--poste", type=Path, help="Require a specific Poste restante directory under root"
    )
    feature.add_argument("--without-poste", action="store_true", help="Omit Poste restante")
    parser.add_argument(
        "--basalt", type=Path, default=Path("Basalt-Steps"), help="Film directory under root"
    )
    parser.add_argument(
        "--crosswind", type=Path, default=Path("Crosswind"), help="Film directory under root"
    )
    parser.add_argument(
        "--portrait", type=Path, default=Path("Rebel-Muse-V"), help="Diptych directory under root"
    )
    parser.add_argument("--dame", type=Path, help="Require a specific La dame de cœur edit under root")
    parser.add_argument("--miroir", type=Path, help="Require a specific Le miroir package under root")
    parser.add_argument("--signet", type=Path, help="Require a specific Le signet package under root")
    parser.add_argument("--passante", type=Path, help="Require a specific La passante package under root")
    parser.add_argument("--avatar", type=Path, help="Require the filmed Muse release and its fitting room")
    parser.add_argument("--fittings", type=Path, help="Require the two-pose studio and figure study")
    parser.add_argument(
        "--studio-avatar", type=Path, help="Require the revised character and check it against --avatar"
    )
    parser.add_argument(
        "--studio-print", type=Path, help="Require the second fitting on the same painted study"
    )
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    companies = vars(args).pop("cast_only")
    if companies:
        if not args.cast_modules:
            parser.error("--cast-only requires --cast-modules")
        print(audition(args.root, companies, args.cast_modules))
        return
    if args.dame and args.without_poste:
        parser.error("La dame de cœur requires Poste restante")
    print(build(**vars(args)))


if __name__ == "__main__":
    main()
