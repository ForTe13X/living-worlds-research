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

    def test_closed_lip_and_wet_edge_travel_as_one_until_the_smile_opens(self):
        import numpy as np
        from atelier import muse_closeup as close

        half = np.zeros((4, 8, 3))
        half[1, :, 1] = -1.0
        half[2, :, 1] = 1.3
        half[2, :, 2] = 0.28
        border = np.vstack((half[2, 2:7], half[1, 5:2:-1]))
        wall = np.vstack((border, border - [0, 0, 12]))
        patch, lining = close.press_rims(half, wall, 2, 8)
        np.testing.assert_allclose((half + patch)[1], (half + patch)[2])
        np.testing.assert_allclose(lining[:5], patch[2, 2:7])
        np.testing.assert_allclose(lining[5:8], patch[1, 5:2:-1])
        np.testing.assert_allclose(lining[8:], 0.0)
        with self.assertRaisesRegex(ValueError, "slipped"):
            close.press_rims(half, wall + 0.002, 2, 8)
        labels = ["BlinkSmile", "HalfSmile", "BlinkHalf", "Smile", "Blink"]
        smile = close.smile_weight(labels, [0, 0.035, 0.14, 0, 0.11])
        self.assertAlmostEqual(close.pressure(smile), 0.175)
        self.assertEqual(close.pressure(0.5), 0.0)
        self.assertEqual(close.pressure(1.0), 0.0)

    def test_fine_groom_keeps_the_roots_and_clears_the_hat(self):
        import numpy as np
        from atelier import muse_wisps

        widths = np.full((40, 12), 0.00032)
        guides = np.zeros((*widths.shape, 3))
        guides[..., 0] = np.linspace(0.01, 0.05, 40)[:, None]
        guides[..., 1] = np.linspace(0.08, -0.03, 12)
        guides[..., 2] = 0.05
        ids, free, extra, core = muse_wisps.split_locks(guides, widths, False, 5, np.zeros(3))
        capped, held, _, _ = muse_wisps.split_locks(guides, widths, True, 5, np.zeros(3))
        np.testing.assert_array_equal(ids, capped)
        np.testing.assert_allclose(free[:, 0], guides[ids, 0])
        np.testing.assert_allclose(held[:, :2], guides[ids, :2])
        np.testing.assert_allclose(held[:, -3:], free[:, -3:])
        self.assertGreater(np.linalg.norm(free[:, 1] - held[:, 1]), 0.0)
        self.assertTrue(np.all((core > 0) & (core <= widths)))
        self.assertTrue(np.all((extra >= 0) & (extra < widths[ids])))
        np.testing.assert_allclose(extra[:, -1], 0.0)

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
