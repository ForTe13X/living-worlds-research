# SPDX-License-Identifier: MIT
"""Exercise the checked-in screenings, including every compressed WebP frame."""

import base64
import json
import tempfile
import unittest
from pathlib import Path

from showcases import build_screening_room as room
from showcases.tests import review


class GalleryTests(unittest.TestCase):
    @review
    def test_primary_screenings_and_plates_round_trip_without_transcoding(self):
        hero = room.inspect_preview(room.MEDIA.parent / "showcase-hero.webp", (800, 450), 1_600_000)
        self.assertEqual(len(hero), 80)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gallery.html"
            room.build(path)
            html = path.read_text(encoding="utf-8")
            data = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
        self.assertEqual(len(data["films"]), 6)
        self.assertEqual(len(data["assets"]), 16)
        expected = {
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
