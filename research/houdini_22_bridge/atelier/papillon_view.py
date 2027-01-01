# SPDX-License-Identifier: MIT
"""Photograph the arcade once and carry the actor's reach with the flight."""

from __future__ import annotations

from base64 import b64encode

import numpy as np

from . import muse_gltf, muse_performance, papillon_act, papillon_fold
from .forms import unit


def piece(scene, stage, path, parent=None):
    """Keep the tiny wire feelers and gold seams round even at a grazing angle."""
    from pxr import UsdGeom

    from . import tabletop

    index = tabletop.group(scene, stage, path, parent=parent)
    node = scene.doc["nodes"][index]
    group = stage.GetPrimAtPath(path)
    node["translation"] = list(UsdGeom.Xformable(group).GetLocalTransformation().ExtractTranslation())
    for wire in group.GetChildren():
        if not wire.IsA(UsdGeom.BasisCurves):
            continue
        points = np.asarray(wire.GetAttribute("points").Get(), float)
        p, n, sides, rows = muse_gltf.strand_mesh(wire, points, sampling=(1, 1))
        colours = np.asarray(wire.GetAttribute("primvars:displayColor").Get())
        rgb = np.broadcast_to(colours, points.shape)[rows]
        scene.doc["meshes"][node["mesh"]]["primitives"].append(
            {
                "material": scene.material(wire),
                "indices": scene.accessor(muse_gltf.triangles(sides).ravel(), "<u2", target=34963),
                "attributes": {
                    "POSITION": scene.accessor(p, limit=True, target=34962),
                    "NORMAL": scene.accessor(n, target=34962),
                    "COLOR_0": scene.accessor(rgb, target=34962),
                },
            }
        )
    return index


def prepare(scene, stage):
    from . import tabletop

    for name in ("Marble", "Arcade", "Lepidoptera"):
        tabletop.group(scene, stage, "/Passage/" + name)
    root = papillon_fold.ROOT
    body = piece(scene, stage, root)
    scene.doc["nodes"][body]["children"] = []
    wings = [piece(scene, stage, root + "/" + tag, body) for tag in ("Left", "Right")]
    scene.doc["animations"].clear()
    scene.doc["scenes"][0]["extras"] = {"gestures": {}}
    return body, wings


def continuous(q):
    q = unit(q)
    change = np.sum(q[1:] * q[:-1], axis=-1, keepdims=True) < 0
    q[1:] *= np.cumprod(np.where(change, -1, 1), axis=0)
    return q


def perform(scene, prop, actor, stamp):
    """Use the native solver. Patch only the changed tracks on the two existing suits."""
    from pxr import UsdSkel

    from . import muse_binding, relais_motion

    rig = actor.GetChild("Rig")
    (path,) = UsdSkel.BindingAPI(rig).GetAnimationSourceRel().GetTargets()
    clip = UsdSkel.Animation.Get(actor.GetStage(), path)
    rotations = clip.GetRotationsAttr()
    before = np.array([rotations.Get(t) for t in rotations.GetTimeSamples()])
    ticks, pos, rotation, angle = papillon_act.act(actor)
    _, seconds = muse_gltf.sample_clock(ticks, relais_motion.LAST, 24, False)
    after = np.array([rotations.Get(t) for t in ticks])
    targets = list(clip.GetBlendShapesAttr().Get())
    weights = np.array([clip.GetBlendShapeWeightsAttr().Get(t) for t in ticks])

    def hold(data):
        return np.concatenate((data, data[-1:]))

    def encode(data):
        return b64encode(hold(data).astype("<f4").tobytes()).decode("ascii")

    # The body and wings are portable glTF channels. The receiver of the
    # gesture lives in a separate GLB. Bind to its source layer by digest
    # and joint name, never by a slot number in this particular company.
    names = relais_motion.Walker(actor).names
    changed = np.flatnonzero(np.any(before != after, axis=(0, 2)))
    scene.doc["scenes"][0]["extras"]["gestures"][stamp] = {
        "joints": {names[j]: encode(continuous(after[:, j])) for j in changed},
        "eyes": {
            eye: {key: encode(weights[:, targets.index(eye + key)]) for key in muse_performance.AIM}
            for eye in muse_performance.EYE_KEYS
        },
    }
    body, wings = prop
    scene.doc["animations"].append({"name": stamp, "channels": [], "samplers": []})
    time = scene.accessor(seconds, limit=True)
    _, q, _ = UsdSkel.DecomposeTransforms(muse_binding.matrices(pos, rotation))
    scene.channel(body, "translation", time, hold(pos))
    scene.channel(body, "rotation", time, hold(continuous(np.asarray(q))))
    for side, wing in zip((-1, 1), wings, strict=True):
        phase = np.deg2rad(angle) * (0.5 * side)
        turn = np.zeros((len(phase), 4))
        turn[:, 2], turn[:, 3] = np.sin(phase), np.cos(phase)
        scene.channel(wing, "rotation", time, hold(turn))
    scene.pose_at_open = False
    return pos[np.searchsorted(ticks, np.arange(1, relais_motion.LAST + 1))]
