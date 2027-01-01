# SPDX-License-Identifier: MIT
"""Check the cue clock and integrity of the single-file character without a DCC."""

import hashlib
import io
import unittest
from zipfile import ZipFile

from showcases import tests  # noqa: F401  (installs the atelier path)

# isort: split
from atelier import muse_component, muse_repertoire


class Component(unittest.TestCase):
    def test_cues_in_the_reference_clock(self):
        roles = {name: part._asdict() for name, part in muse_repertoire.BY_NAME.items()}
        walk = {"name": "Promenade", "start": 1, "end": 144, "fps": 24}
        clips = muse_component.cue_sheet(roles, walk)
        self.assertEqual(clips["Conjuror"], {"end": 84, "cue": 47, "sourceFirst": 133})
        self.assertEqual(clips["Promenade"]["cue"], 61.5)
        self.assertEqual(clips["Rest"]["end"], 1)
        with self.assertRaises(ValueError):
            muse_component.cue_sheet(roles, {**walk, "fps": 25})
        roles["Reader"]["first"] -= 1
        with self.assertRaisesRegex(ValueError, "Reader"):
            muse_component.cue_sheet(roles, walk)

    def test_studio_uses_local_time_even_when_the_actress_enters_mid_take(self):
        from atelier import doublure

        for mark in doublure.CAST:
            role = muse_repertoire.BY_NAME[mark.name]
            shift = muse_component.reference_offset(mark, {"sourceFirst": role.first})
            self.assertEqual(1 + mark.source - role.first + shift, mark.start)
            self.assertEqual(1 + role.cue - role.first + shift, mark.frame(role.cue))

    def test_lacquer_follows_the_shot_when_repainted_on_a_lighter_hand(self):
        import numpy as np
        from atelier import muse_blocking, signet

        before = np.array([[0.78, 0.56, 0.36], [0.21, 0.11, 0.06]], dtype="f")
        developed = before + 0.47 * (signet.rose(before) - before)
        self.assertAlmostEqual(muse_blocking.rouge(before, developed.astype("f")), 0.47, places=6)
        with self.assertRaises(ValueError):
            muse_blocking.rouge(before, developed[::-1])

    def test_changed_inactive_layer_and_reordered_root_fail_closed(self):
        data = io.BytesIO()
        expected = {}
        with ZipFile(data, "w") as package:
            for name in ("Rebel-Muse.usda", "Acting/Visitor.usdc"):
                package.writestr(name, name)
                expected[name] = hashlib.sha256(name.encode()).hexdigest()
        muse_component.check_layers(data, expected)
        with self.assertRaisesRegex(ValueError, "root"):
            muse_component.check_layers(data, dict(reversed(expected.items())))
        expected["Acting/Visitor.usdc"] = "outdated"
        with self.assertRaisesRegex(ValueError, "Visitor"):
            muse_component.check_layers(data, expected)
