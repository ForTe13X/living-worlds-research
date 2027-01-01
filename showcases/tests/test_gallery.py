# SPDX-License-Identifier: MIT
"""Exercise the checked-in screenings, including every compressed WebP frame."""

import base64
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from showcases import build_screening_room as room
from showcases import frame_review
from showcases.tests import review


class GalleryTests(unittest.TestCase):
    def test_frame_pairs_are_pixel_aligned_and_replace_the_prior_review_only_on_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "frames.json"
            html = base / "frames.html"
            a, b = base / "left.png", base / "right.png"
            frame = {
                "number": 10,
                "earlier": a.name,
                "revised": b.name,
                "caption": "</script>",
                "note": "Compare the brim.",
            }
            source.write_text(json.dumps([{"title": "Park", "frames": [frame]}]), encoding="utf8")
            Image.new("RGB", (5, 2), "red").save(a)
            Image.new("RGBA", (5, 2), "blue").save(b)
            before = frame_review.build(source, html).read_text(encoding="utf8")
            data = json.loads(
                before.split('id="frames" type="application/json">', 1)[1].split("</script>", 1)[0]
            )
            row = data[0]["frames"][0]
            self.assertEqual(row["caption"], frame["caption"])
            self.assertNotIn(a.name, before)
            for key, path in (("earlier", a), ("revised", b)):
                self.assertEqual(base64.b64decode(row[key]["png"], validate=True), path.read_bytes())
                self.assertEqual(row[key]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            Image.new("RGBA", (6, 2), "blue").save(b)
            with self.assertRaisesRegex(ValueError, "different print sizes"):
                frame_review.build(source, html)
            self.assertEqual(html.read_text(encoding="utf8"), before)

    @review
    def test_primary_screenings_and_plates_round_trip_without_transcoding(self):
        hero = room.inspect_preview(room.MEDIA.parent / "showcase-hero.webp", (800, 450), 1_600_000)
        self.assertEqual(len(hero), 80)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gallery.html"
            room.build(path)
            html = path.read_text(encoding="utf-8")
            data = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
        keys = [film["key"] for film in data["films"]]
        self.assertEqual(keys[-6:], list("123456"))
        self.assertEqual(len(keys), len(set(keys)))
        self.assertNotIn("F", keys)  # Full screen
        self.assertEqual(len(data["assets"]), len(keys) * 2 + len(room.SUPPLEMENTS))
        expected = {
            "heure-bleue": 90,
            "rebel-muse-turns": 90,
            "keaton-v14-hg": 75,
            "blakey-v19-hg": 96,
            "cinema-v3-hg": 180,
            "dugu-gen7": 78,
            "bevy-loco-v5": 150,
            "kinefx-loco-v5": 90,
        }
        self.assertEqual({f["preview"]: len(f["times"]) for f in data["films"]}, expected)
        for film in data["films"]:
            self.assertLess(abs(sum(film["times"]) - len(film["times"]) * 1000 / 15), 34)
        gallery = (room.MEDIA.parents[1] / "SHOWCASE.md").read_text(encoding="utf-8")
        for name, encoded in data["assets"].items():
            filename = name + (".webp" if name in expected else ".jpg")
            with self.subTest(filename):
                self.assertIn("media/screenings/" + filename, gallery)
                self.assertEqual(
                    base64.b64decode(encoded, validate=True), (room.MEDIA / filename).read_bytes()
                )
