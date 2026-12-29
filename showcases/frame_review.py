# SPDX-License-Identifier: MIT
"""Build a portable before/after review from matching local PNG captures.

    python -B showcases/frame_review.py pairs.json --out Frame-Review.html

The JSON is a list of studies, each with a title and a frames list.
Each frame needs number, caption, note, earlier and revised. PNG paths
are relative to the JSON. Optional reading and detail describe the check.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import tempfile
from pathlib import Path

from PIL import Image


def panel(folder, frame):
    """Embed exactly the bytes we decoded. No source paths or metadata from the host."""
    row = {"number": frame["number"]}
    if type(row["number"]) is not int or row["number"] < 1:
        raise ValueError("Frame numbers start at one")
    for name in ("caption", "note", "reading", "detail"):
        value = frame.get(name, "")
        if not isinstance(value, str) or (name in ("caption", "note") and not value.strip()):
            raise ValueError(f"Expected a {name}")
        row[name] = value
    for name in ("earlier", "revised"):
        path = folder / frame[name]
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.n_frames != 1 or image.mode not in ("RGB", "RGBA"):
                raise ValueError(f"Expected a single RGB or RGBA still at {path}")
            if image.size != row.setdefault("size", image.size):
                raise ValueError(f"Frame {frame['number']} has different print sizes")
            image.load()
        row[name] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "png": base64.b64encode(data).decode("ascii"),
        }
    return row


def build(source: Path, destination: Path):
    if destination.suffix.lower() != ".html" or destination.resolve() == source.resolve():
        raise ValueError("Choose a separate HTML output")
    works = []
    for study in json.loads(source.read_text(encoding="utf-8-sig")):
        frames = [panel(source.parent, f) for f in study["frames"]]
        if not frames or len({f["number"] for f in frames}) != len(frames):
            raise ValueError("Each study needs distinct frame numbers")
        title = study["title"]
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Name each study")
        works.append({"title": title, "frames": frames})
    if not works:
        raise ValueError("Choose at least one pair")
    template = Path(__file__).with_suffix(".html.in").read_text(encoding="utf8")
    packed = json.dumps(works, ensure_ascii=True, separators=(",", ":")).replace("<", r"\u003c")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        page = Path(tmp) / destination.name
        page.write_text(template.replace("__REVIEW__", packed), encoding="utf8", newline="\n")
        page.replace(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.source, args.out))
