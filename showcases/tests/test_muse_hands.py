# SPDX-License-Identifier: MIT
"""A procedural glove exercises the entire builder without an actor cache."""

import unittest
from itertools import pairwise

import numpy as np

from showcases.tests import review

# isort: split
from atelier import mannequin, muse_hands
from atelier.forms import rotation


def glove():
    """Five octagonal tubes meet a common palm. The wrist end is open."""
    vertices = {}
    triangles = []

    def index(x, y, z):
        return vertices.setdefault((x, y, z), len(vertices))

    def course(old, xs, y, r):
        new = [index(x, y, r) for x in xs] + [index(xs[-1], y, 0)]
        new += [index(x, y, -r) for x in xs[::-1]] + [index(xs[0], y, 0)]
        if old:
            for i in range(len(old)):
                triangles.extend(((old[i - 1], old[i], new[i]), (new[i], new[i - 1], old[i - 1])))
        return new

    row = []
    for y, width in (
        (-55, 30),
        (-24, 30),
        (20, 40),
        (39, 46),
        (54, 51),
        (66, 53),
        (76, 54),
        (86, 55),
        (96, 55),
    ):
        row = course(row, np.linspace(-width, width, 21), y, 11)
    bones = {"lowerarm01": (0, -190, 0), "lowerarm02": (0, -105, 0), "wrist": (0, 0, 0)}
    for i in range(1, 6):
        x = (3 - i) * 22
        if i == 1:
            joints = [(36, 43, -5), (54, 96, 3), (54, 150, 3)]
        else:
            bones[f"metacarpal{i - 1}"] = (x, 45, 0)
            joints = [(x, y, 5) for y in (100, 128, 150)]
        for j, p in enumerate(joints, 1):
            bones[f"finger{i}-{j}"] = p
        row = []
        for y, r in ((96, 11), (106, 9), (116, 9), (124, 9), (142, 8), (153, 8), (166, 7), (173, 5)):
            row = course(row, np.linspace(x - r, x + r, 5), y, r)
        tip = index(x, 176, 0)
        triangles.extend((row[j - 1], row[j], tip) for j in range(len(row)))

    positions = {"root": np.zeros(3)}
    skin = []
    for side, sign in (("L", 1), ("R", -1)):
        scale = np.array([sign, 1, 1]) * 0.001
        skin.append((np.array(list(vertices)) + [500, 0, 0]) * scale)
        positions.update({k + "." + side: (np.asarray(p) + [500, 0, 0]) * scale for k, p in bones.items()})
    f = np.asarray(triangles)
    return {
        "names": list(positions),
        "P": positions,
        "rest_skin": np.vstack(skin),
        "triangles": np.vstack((f, f[:, ::-1] + len(vertices))),
    }


class InsertHand(unittest.TestCase):
    def test_grip_follows_stock_then_leaves_it_without_stretch(self):
        # Use the same rig fixture as the skinning tests, with arbitrary
        # joint order so animation cannot depend on a particular exporter.
        from atelier import grip, passage

        joints = glove()["P"]
        names = sorted(joints)
        bind = np.tile(np.eye(4), (len(names), 1, 1))
        bind[:, 3, :3] = [joints[n] for n in names]
        pinch = grip.Pinch(names, bind)
        chains = [["lowerarm01.R", "lowerarm02.R", "wrist.R"]]
        for i in range(1, 6):
            chains.append(["wrist.R", *(f"finger{i}-{k}.R" for k in range(1, 4))])
        pairs = [(names.index(a), names.index(b)) for path in chains for a, b in pairwise(path)]
        a, b = np.array(pairs).T

        def lengths(m):
            return np.linalg.norm(m[a, 3, :3] - m[b, 3, :3], axis=1)

        held = pinch.pose(1.0)
        locked = [names.index(key) for path in chains[:3] for key in path]
        # The delayed ring and little fingers can flex without changing the pinch.
        sync, offset = pinch.pose(15.0, 0.0), pinch.pose(15.0, 3.0)
        np.testing.assert_array_equal(sync[locked], offset[locked])
        for tip in ("finger4-3.R", "finger5-3.R"):
            k = names.index(tip)
            self.assertGreater(np.linalg.norm(offset[k, 3, :3] - sync[k, 3, :3]), 0.0005)
        for t in (1.0, 14.2, 30.0, 35.0, 39.0, 45.5, 54.0, 72.0):
            move = grip.card(t, passage.BOOKMARK)
            shot = pinch.pose(t) @ move
            np.testing.assert_allclose(lengths(shot), lengths(bind), atol=1.0e-12)
            np.testing.assert_allclose(np.linalg.det(shot[:, :3, :3]), 1.0, atol=1.0e-12)
            if t <= 35.0:
                np.testing.assert_allclose(held[locked] @ move, shot[locked], atol=1.0e-12)
            if t >= 35.0:
                np.testing.assert_allclose(move, np.eye(4), atol=1.0e-12)
        self.assertGreater(shot[names.index("wrist.R"), 3, 0] - held[names.index("wrist.R"), 3, 0], 0.4)


class MuseHands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bind = glove()
        cls.draw = mannequin.Wardrobe(cls.bind)
        muse_hands.build(cls.draw, cls.bind, 0.45)

    def check_solids(self, draw):
        for name, panel in draw.panels.items():
            f = panel.faces
            a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
            key = np.minimum(a, b) * np.int64(len(panel.points)) + np.maximum(a, b)
            keys, ids, counts = np.unique(key, return_inverse=True, return_counts=True)
            np.testing.assert_array_equal(counts, 2, err_msg=name)
            np.testing.assert_array_equal(np.bincount(ids, weights=np.sign(a - b)), 0, err_msg=name)
            # The band alone has a through hole.
            self.assertEqual(
                len(panel.points) - len(keys) + len(f), 0 if name == "RightSignet" else 2, name
            )
            if f.shape[1] == 4:
                f = np.vstack((f[:, [0, 1, 2]], f[:, [0, 2, 3]]))
            p = panel.points.astype(float)
            x, y, z = (p - p.mean(0))[f].transpose(1, 0, 2)
            normal = np.cross(y - x, z - x)
            self.assertGreater((x * normal).sum(), 0.0, name)
            orientation = (normal * panel.normals[f].mean(1)).sum(1)
            self.assertGreater(orientation.min(), 0.0, name)
            self.assertLess(panel.dropped, 1.0e-6, name)

    def test_closed_surfaces_on_both_sides(self):
        self.check_solids(self.draw)

    @review
    def test_adaptive_refinement_preserves_closure(self):
        draw = mannequin.Wardrobe(self.bind)
        muse_hands.build(draw, self.bind, 1.0)
        self.assertEqual(draw.panels.keys(), self.draw.panels.keys())
        self.assertGreater(len(draw.panels["LeftHand"].points), len(self.draw.panels["LeftHand"].points))
        self.check_solids(draw)

    def test_every_segment_owns_skin_and_the_cut_is_inside_the_cuff(self):
        for side in ("Left", "Right"):
            panel = self.draw.panels[side + "Hand"]
            y = panel.points[:, 1]
            self.assertLess(y.min(), -0.035)
            self.assertTrue(np.all(panel.joints[y < -0.035, 0] == self.draw.order["lowerarm02." + side[0]]))
            np.testing.assert_allclose(panel.weights.sum(1), 1.0, atol=2.0e-7)
            for digit in range(1, 6):
                for segment in range(1, 4):
                    name = f"finger{digit}-{segment}.{side[0]}"
                    owned = (panel.joints[:, 0] == self.draw.order[name]) & (panel.weights[:, 0] > 0.96)
                    self.assertGreater(owned.sum(), 3, name)

    def test_curl_keeps_the_web_and_pads_facing_outward(self):
        # The glove's long fingers are straight, with the palm toward -Z.
        for side in ("Left", "Right"):
            turns = np.tile(np.eye(3), (len(self.draw.order), 1, 1))
            offsets = np.zeros((len(self.draw.order), 3))
            for digit in range(2, 6):
                parent = self.draw.order["wrist." + side[0]]
                for j, angle in enumerate((20, 32, 16), 1):
                    name = f"finger{digit}-{j}.{side[0]}"
                    pivot = self.bind["P"][name]
                    bone = self.draw.order[name]
                    turns[bone] = turns[parent] @ rotation(pitch=angle)
                    offsets[bone] = offsets[parent] + (turns[parent] - turns[bone]) @ pivot
                    parent = bone
            panel = self.draw.panels[side + "Hand"]
            p = panel.deform(turns, offsets)
            self.assertLess((p[:, 2] - panel.points[:, 2]).min(), -0.04)
            expected = panel.deform(turns, offsets, normals=True)
            a, b, c = p[panel.faces].transpose(1, 0, 2)
            orientation = (np.cross(b - a, c - a) * expected[panel.faces].mean(1)).sum(1)
            self.assertGreater(orientation.min(), 0.0)

    def test_independent_nails_and_signet_follow_one_phalanx_each(self):
        attachments = {}
        for side in ("Left", "Right"):
            for digit in range(1, 6):
                attachments[f"{side}Nail{digit}"] = f"finger{digit}-3.{side[0]}"
        for part in ("", "Bezel", "Garnet", "Star"):
            attachments["RightSignet" + part] = "finger4-1.R"
        # Tag each joint with a different displacement to detect cross-talk.
        count = len(self.draw.order)
        transforms = np.tile(np.eye(3), (count, 1, 1))
        offsets = np.arange(3 * count).reshape(count, 3) * 0.0003
        for name, bone in attachments.items():
            panel = self.draw.panels[name]
            moved = panel.deform(transforms, offsets)
            expected = panel.points + offsets[self.draw.order[bone]]
            np.testing.assert_allclose(moved, expected, rtol=0.0, atol=1.0e-8, err_msg=name)

    def test_positive_flexion_opposes_thumb_and_curls_toward_palm(self):
        axes = muse_hands.FLEX
        self.assertEqual(axes.shape, (5, 3, 3))
        np.testing.assert_allclose(np.linalg.norm(axes, axis=2), 1.0)
        for sign in (1, -1):
            # A rotation axis is axial, the motion of a finger is polar.
            reflected = axes * [1, sign, sign]
            curl = np.cross(reflected[1:], [sign * 0.4, -0.5, 0.75])
            self.assertTrue(np.all(curl @ [-sign * 0.75, -0.65, 0.0] > 0.8))
            thumb = np.cross(reflected[0], [-sign * 0.5, -0.3, 0.8])
            self.assertTrue(np.all(thumb @ [sign * 0.7, -0.7, 0.0] > 0.8))
