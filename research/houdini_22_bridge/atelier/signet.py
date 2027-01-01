# SPDX-License-Identifier: MIT
"""Le signet. A prop insert between Poste restante and La passante."""

from __future__ import annotations

import numpy as np

from . import cues, grip, passage, passante
from .forms import fade, unit

# In millimetres at the book. Follow the pinch, ease off on contact
# and leave the field as the eye finds the star again.
TRACK = (
    (-6, -156.0, 332.0, 740.0, 123.0, 151.0, 178.0, 55.0, 8.6),
    (1, -209.0, 301.0, 686.0, 76.0, 116.0, 146.0, 55.0, 7.7),
    (11, -277.0, 267.0, 627.0, 40.0, 84.0, 139.0, 57.0, 6.9),
    (27, -324.0, 231.0, 580.0, 28.0, 50.0, 109.0, 59.0, 7.2),
    (36, -329.0, 228.0, 584.0, 27.0, 50.0, 107.0, 59.0, 7.3),
    (47, -299.0, 251.0, 612.0, 21.0, 48.0, 96.0, 58.0, 6.4),
    (60, -231.0, 306.0, 654.0, 12.0, 44.0, 81.0, 56.0, 5.9),
    (76, -157.0, 336.0, 688.0, 1.0, 43.0, 69.0, 54.0, 5.7),
)


def world(q, book):
    return np.asarray(q) * 0.001 @ book[:3, :3] + book[3, :3]


def lens(t, iris=1.0, follow=1.0):
    book = passage.book_frame(passante.TABLE)
    v = cues.curve(t, TRACK)
    eye, mark = world(v[:3], book), world(v[3:6], book)
    # Follow the printed hat into the slot. Rack to the cover as her
    # hand leaves and match the next camera in both position and speed.
    card = grip.card(t, passage.BOOKMARK)
    paper = np.array([0.018, 0.041, 0.161]) @ card[:3, :3] + card[3, :3]
    paper = paper @ book[:3, :3] + book[3, :3]
    mark += (follow - 1.0) * (paper - mark)
    r = fade(43.0, 64.0, t)
    focus = paper + r * (world([0.0, 43.0, 0.0], book) - paper)
    u = fade(40.0, 70.0, t)
    u = u * u * (3.0 - 2.0 * u)
    end, target = passante.tabletop(t - grip.FRAMES)
    eye += (end - eye) * u
    mark += (target - mark) * u
    arc = u * (1.0 - u) * 4.0
    mark += np.array([-0.012, -0.016, 0.045]) @ book[:3, :3] * arc
    focus += (target - focus) * u
    distance = (focus - eye) @ unit(mark - eye)
    return eye, mark, v[6] + u * (43.5 - v[6]), distance, iris * (v[7] + u * (2.79 - v[7]))


VALUES = {
    **passante.COMMON_VALUES,
    "follow": 1.0,
    "edge": 1.0,
    "rouge": 0.86,
    "delay": grip.DELAY,
}
DIALS = [
    ("Costume", [("hero", "Hero geometry", 0, 1), ("rouge", "Rose nail tint", 0.0, 1.0)]),
    ("Acting", [("delay", "Finger delay in frames", 0.0, 3.0)]),
    *passante.SET_DIALS,
    (
        "Lens",
        [
            ("follow", "Follow the card", 0.73, 1.28),
            ("iris", "Iris scale", 0.7, 2.6),
            ("edge", "Window edge", 0.0, 2.0),
            ("shutter", "Shutter angle", 0.0, 180.0),
        ],
    ),
]
LAYERS = [
    ("Sleeve", "signet", "sleeve", "hero rouge"),
    *passante.SET_AND_LIGHT,
    ("Pinch", "signet", "insert", "shutter delay"),
    ("Macro", "signet", "photograph", "follow shutter iris edge"),
]


def rose(rgb):
    """Lacquer at full strength, before the shot's rouge control."""
    return rgb * [0.96, 0.72, 0.78] + np.array([0.031, 0.001, 0.009])


def paint_hand(actor, rouge):
    from pxr import Vt

    from . import fittings

    clothes = actor.GetChild("Wardrobe")
    hand = clothes.GetChild("RightHand")
    pigment = hand.GetAttribute("primvars:displayColor")
    rgb = np.asarray(pigment.Get())
    stain = rgb - np.median(rgb, axis=0)
    brush = np.asarray(fittings.pigment(hand, 0.63)) + stain * 0.51
    pigment.Set(Vt.Vec3fArray.FromNumpy(np.maximum(0.008, brush).astype("f4")))
    for i in range(1, 6):
        color = clothes.GetChild(f"RightNail{i}").GetAttribute("primvars:displayColor")
        v = np.asarray(color.Get())
        color.Set(Vt.Vec3fArray.FromNumpy((v + rouge * (rose(v) - v)).astype("f4")))


def sleeve(stage, p):
    """Shoot an insert on the same component. Leave the film's cast files intact."""
    from types import SimpleNamespace

    passante.select(stage, SimpleNamespace(hero=p.hero, fedora=True))
    actor = stage.GetPrimAtPath(passante.ACTOR)
    for group in actor.GetChildren():
        if group.GetName() not in ("Looks", "Wardrobe", "Rig"):
            group.SetActive(False)
    clothes = actor.GetChild("Wardrobe")
    for piece in clothes.GetChildren():
        if not piece.GetName().startswith(
            ("Right", "LawnSleeveR", "CuffR", "CuffPurlR", "SleeveStudR", "CuffLapR")
        ):
            piece.SetActive(False)
    paint_hand(actor, p.rouge)
    nail = actor.GetChild("Looks").GetChild("Nail").GetChild("surface")
    nail.GetAttribute("inputs:specular_roughness").Set(0.316)
    nail.GetAttribute("inputs:coat_weight").Set(0.21)


def insert(stage, p):
    """Move the die cut, both printed faces and the actual skinned fingers together."""
    from pxr import Gf, UsdGeom, UsdSkel, Vt

    actor = stage.GetPrimAtPath(passante.ACTOR)
    rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
    paths = rig.GetJointsAttr().Get()
    parents = np.asarray(UsdSkel.Topology(paths).GetParentIndices())
    player = grip.Pinch(list(rig.GetJointNamesAttr().Get()), np.asarray(rig.GetBindTransformsAttr().Get()))
    shot = UsdSkel.Animation.Define(stage, actor.GetPath().AppendChild("Bookmark"))
    shot.CreateJointsAttr(paths)
    UsdSkel.BindingAPI.Apply(rig.GetPrim()).CreateAnimationSourceRel().SetTargets([shot.GetPath()])
    root = "/World/Arcade/Espresso/Bookmark"
    if not stage.GetPrimAtPath(root):
        raise ValueError("The book is missing its printed card")
    stock = UsdGeom.Xform.Define(stage, root).AddTransformOp()
    book = passage.book_frame(passante.TABLE)
    inverse = np.linalg.inv(book)
    for t in cues.shutter_times(1, grip.FRAMES, p.shutter):
        move = grip.card(t, passage.BOOKMARK) @ book
        stock.Set(Gf.Matrix4d((inverse @ move).tolist()), t)
        joints = player.pose(t, p.delay) @ move
        relative = joints.copy()
        relative[1:] = joints[1:] @ np.linalg.inv(joints[parents[1:]])
        if not shot.SetTransforms(Vt.Matrix4dArray.FromNumpy(relative), t):
            raise ValueError(f"Failed to bind the card gesture on frame {t}")


def photograph(stage, p):
    from .stage import camera, light

    book = passage.book_frame(passante.TABLE)
    edge = light(
        stage,
        "WindowEdge",
        world([287, 355, -259], book),
        world([29, 51, 164], book),
        0.141,
        0.0,
        (1.0, 0.755, 0.46),
    )
    for t in cues.shutter_times(1, grip.FRAMES, p.shutter):
        eye, aim, mm, focus, stop = lens(t, p.iris, p.follow)
        cam = camera(stage, "Passage", eye, aim, mm, 36.0, passante.ASPECT, focus, stop, t)
        edge.GetIntensityAttr().Set(1.42 * p.edge * (1.0 - fade(39.0, 65.0, t)), t)
    cam.CreateShutterOpenAttr(-p.shutter / 720.0)
    cam.CreateShutterCloseAttr(p.shutter / 720.0)
