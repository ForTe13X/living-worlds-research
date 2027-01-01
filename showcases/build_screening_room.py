# SPDX-License-Identifier: MIT
"""Package the existing display-only previews for frame-accurate offline review."""

import argparse
import base64
import json
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
MEDIA = HERE.parent / "docs" / "media" / "screenings"

# Cues use 1-based indices in the edited gallery WebPs, not source frame numbers.
STUDIO = [
    {
        "name": "L’heure bleue",
        "short": "L’heure bleue",
        "key": "B",
        "edition": "Rebel Muse   /   The arcade",
        "preview": "heure-bleue",
        "plate": "heure-bleue-plate",
        "poster": 2,
        "notes": "The lamps come on behind her. Catch the glance over her shoulder, then watch the arcade dissolve into circles of light as she turns.",
        "cues": [(14, "First light"), (38, "Over her shoulder"), (90, "The smile")],
    },
    {
        "name": "In the round",
        "short": "In the round",
        "key": "M",
        "edition": "Rebel Muse   /   Studio",
        "preview": "rebel-muse-turns",
        "plate": "rebel-muse-studio-plate",
        "notes": "Two cameras circle different moments of the same walk. Watch the lifted heel, then follow the curls around the nape as they turn into the light.",
        "cues": [(1, "The gaze"), (23, "Profile"), (46, "The nape")],
    },
]

PROGRAMME = [
    {
        "name": "Annie Hall",
        "short": "Annie Hall",
        "edition": "Performance   /   v14",
        "preview": "keaton-v14-hg",
        "poster": 1,
        "plate": "keaton-v14-gait-comparison",
        "notes": "Watch the change in scale from a full stride to the fingertips on the brim. The return to the path brings the shoulders back into view.",
        "cues": [(9, "Park walk"), (38, "Brim contact"), (63, "Return to stride")],
    },
    {
        "name": "The Jazz Messengers",
        "short": "Blue Note",
        "edition": "Ensemble   /   v19",
        "preview": "blakey-v19-hg",
        "plate": "blakey-v19-progression",
        "notes": "Follow the brass highlights across the stage. The drummer holds the middle of the frame as the camera moves from trumpet to tenor sax.",
        "cues": [(20, "Trumpet"), (48, "Drum kit"), (71, "Tenor sax")],
    },
    {
        "name": "Autumn Rain",
        "short": "Autumn Rain",
        "edition": "Wuxia cinema   /   v3",
        "preview": "cinema-v3-hg",
        "plate": "cinema-v3-progression",
        "notes": "The courtyard moves from amber to cool green. Watch the focus leave the tea service, then follow the blades to the first burst of sparks.",
        "cues": [(38, "Portrait"), (78, "Tea service"), (134, "First clash")],
    },
    {
        "name": "Dugu Jiujian",
        "short": "Dugu Jiujian",
        "edition": "Real-time combat   /   Gen 7",
        "preview": "dugu-gen7",
        "plate": "dugu-gen7-dual-style",
        "notes": "Track the distance between the fighters as the camera pulls back. Fragments give way to a ring of swords drawn across the courtyard.",
        "cues": [(8, "Approach"), (38, "Impact"), (63, "Sword ring")],
    },
    {
        "name": "Courtyard Walk",
        "short": "Bevy",
        "edition": "Real-time gait   /   Bevy 0.20",
        "preview": "bevy-loco-v5",
        "plate": "bevy-loco-v5-plate",
        "notes": "Use the paving joints as a fixed reference. Step through the turn to see how foot placement and shoulder rotation change together.",
        "cues": [(11, "Departure"), (83, "Turn"), (121, "Return")],
    },
    {
        "name": "Basalt Steps",
        "short": "KineFX",
        "edition": "Terrain contact   /   Houdini 22",
        "preview": "kinefx-loco-v5",
        "plate": "kinefx-loco-v5-plate",
        "notes": "The camera stays wide enough to keep the flagstones in view. Follow one heel through toe-off, then look for the delayed swing of the wrist.",
        "cues": [(9, "First stride"), (45, "Midpoint"), (79, "Foot placement")],
    },
]

SUPPLEMENTS = {
    "Earlier park study": "keaton-v13-progression",
    "Gait and force": "loco-v5-biomech-proof",
    "Humanoid rigs": "humanoid-v4-proof",
    "Houdini bridge": "houdini22-gains-proof",
}


def inspect_preview(path: Path, size=(640, 360), limit=1_400_000) -> list[int]:
    """Decode every frame and preserve the stored millisecond clock, including legacy rounding."""
    times = []
    with Image.open(path) as image:
        if (
            image.format != "WEBP"
            or image.size != size
            or image.n_frames < 2
            or image.info.get("loop") != 0
            or path.stat().st_size > limit
        ):
            raise ValueError(f"Invalid gallery preview {path.name}")
        for i in range(image.n_frames):
            image.seek(i)
            image.load()
            delay = image.info["duration"]
            if delay not in (66, 67):
                raise ValueError(f"Unexpected frame time in {path.name} at frame {i + 1}")
            times.append(delay)
    return times


def programme() -> dict:
    films = []
    archive = [dict(item, key=str(n)) for n, item in enumerate(PROGRAMME, 1)]
    for item in [*STUDIO, *archive]:
        times = inspect_preview(MEDIA / (item["preview"] + ".webp"))
        if not all(1 <= cue <= len(times) for cue, _ in item["cues"]):
            raise ValueError(f"Invalid preview cue in {item['name']}")
        films.append({**item, "times": times})
    plates = [film["plate"] for film in films] + list(SUPPLEMENTS.values())
    for name in plates:
        path = MEDIA / (name + ".jpg")
        with Image.open(path) as image:
            image.load()
            if image.format != "JPEG" or image.size != (1600, 900) or path.stat().st_size > 650_000:
                raise ValueError(f"Invalid comparison plate {path.name}")
    return {"films": films, "supplements": SUPPLEMENTS}


def build(destination: Path) -> None:
    if destination.suffix.lower() != ".html":
        raise ValueError("Choose an .html file as the output")
    data = programme()
    assets = {}
    for film in data["films"]:
        assets[film["preview"]] = "webp"
        assets[film["plate"]] = "jpg"
    assets.update(dict.fromkeys(SUPPLEMENTS.values(), "jpg"))
    # Include the original bytes verbatim so local playback needs no server or external requests.
    data["assets"] = {
        name: base64.b64encode((MEDIA / f"{name}.{ext}").read_bytes()).decode("ascii")
        for name, ext in assets.items()
    }
    html = (HERE / "screening_room.html.in").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    if html.count("{{PROGRAMME}}") != 1:
        raise ValueError("Missing or duplicate programme slot")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        output = Path(temp) / destination.name
        output.write_text(html.replace("{{PROGRAMME}}", payload), encoding="utf-8")
        output.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output HTML outside the repository")
    target = parser.parse_args().out
    build(target)
    print(f"Built {target} ({target.stat().st_size:,} bytes)")
