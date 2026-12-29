"""Package the registered paintings, crown visibility and section studies offline."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from .inspector import encode, read, rows, write_page
from .sitting import HEIGHT, WIDTH

TEMPLATE = Path(__file__).with_name("smile.html.in")


def verified(path, hashes, name):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != hashes[name]:
        raise ValueError(f"Changed since measurement: {path}")
    return blob


def build(survey, studies, dest):
    meta = read(survey, "survey_manifest.json")
    if meta["version"] not in (2, 3, 4, 5) or meta["grid"] != [WIDTH, HEIGHT]:
        raise ValueError("The smile study requires survey version 2, 3, 4 or 5")
    hashes = meta["files"]

    def plate(view, filename):
        root = studies / view
        verified(root / "manifest.json", meta["studies"], view)
        return encode(verified(root / filename, read(root, "manifest.json")["files"], filename))

    folder = survey / "turn"
    for name in ("Mouth.json", "Sections.json", "Occlusion.csv", "Mouth.csv"):
        verified(folder / name, hashes, "turn/" + name)
    data = dict(
        anchor=encode(verified(survey / "Anchor.png", hashes, "Anchor.png")),
        print=plate("turn", "Portrait.png"),
        cast=[plate(view, "Cast.png") for view in ("front", "turn")],
        mouth=read(folder, "Mouth.json"),
        poses=rows(folder, "Occlusion.csv"),
        measured=rows(folder, "Mouth.csv"),
        **read(folder, "Sections.json"),
    )
    if sum(b - a for spans in data["runs"].values() for _, a, b in spans) != data["mouth"]["crown_pixels"]:
        raise ValueError("Missing or duplicate enamel pixels")
    if len(data["measured"]) != 4 * len(data["samples"]):
        raise ValueError("Expected a trace on each lip margin")
    write_page(TEMPLATE, data, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("survey", "portraits", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    opts = parser.parse_args()
    build(opts.survey, opts.portraits, opts.out)
