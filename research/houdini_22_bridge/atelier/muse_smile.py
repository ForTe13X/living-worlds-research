# SPDX-License-Identifier: MIT
"""Le sourire. One blink passes the smile between two sitters in a continuous loop."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

from . import muse_retake, take

STEM, COUNT = take.STUDIO["smile"]
HOLD = 72
# The recorded eyes are still converged. Move the gaze first, then let
# the upper spine, neck and cranium follow, each on a slightly different beat.
ACTING = {
    "Reader": {
        "across": [
            (1, 0),
            (9, 0.4),
            (12, 27),
            (17, 24),
            (33, 22),
            (36, 6),
            (43, 7),
            (56, 11),
            (71, 10),
            (74, 20),
            (82, 19),
            (85, 0),
            (91, 0.4),
            (97, 0),
        ],
        "up": [
            (1, 0),
            (9, -0.5),
            (12, -7),
            (29, -6),
            (36, -3),
            (49, -6),
            (66, -5),
            (75, -7),
            (87, 1),
            (97, 0),
        ],
        "blink": [(1, 0), (29, 0.02), (31.4, 1), (32.1, 1), (35.8, 0.01), (52, 0.08), (75, 0), (97, 0)],
        "smile": [
            (1, 0),
            (19, -0.072),
            (26, -0.038),
            (34, 0.103),
            (44, 0.77),
            (50, 0.89),
            (60, 0.80),
            (72, 0.61),
            (77, 0.25),
            (86, -0.055),
            (97, 0),
        ],
        "brow": [(1, 0), (8, -0.06), (17, 0.29), (30, 0.12), (39, -0.24), (65, -0.14), (80, 0.24), (97, 0)],
        "breeze": [(1, 0), (22, -0.23), (41, 0.08), (66, -0.27), (85, 0.07), (97, 0)],
        "r0z": [
            (1, 0),
            (12, 0.35),
            (23, -9),
            (29, -8),
            (35, -9.5),
            (52, 2.5),
            (68, 2),
            (80, -3.1),
            (97, 0),
        ],
        "r0x": [
            (1, 0),
            (16, 0.6),
            (25, -1.1),
            (32, 2.6),
            (45, -2.8),
            (53, -2.4),
            (70, 1.6),
            (84, -0.65),
            (97, 0),
        ],
        "r0y": [(1, 0), (19, -2), (35, -3), (51, 4.6), (73, 3.3), (85, -1.1), (97, 0)],
        "r1z": [(1, 0), (12, 0.08), (27, -3.7), (36, -3.55), (55, 1.3), (79, -1.35), (97, 0)],
        "r1y": [(1, 0), (26, -1.7), (36, -1.8), (54, 1.35), (78, 0.25), (97, 0)],
        "r2x": [(1, 0), (25, 0.62), (38, 0.82), (55, -0.37), (78, 0.31), (97, 0)],
        "r2y": [(1, 0), (29, -0.68), (58, 0.19), (81, -0.2), (97, 0)],
    },
    "Conjuror": {
        "across": [
            (1, 0),
            (17, -0.3),
            (21, 3),
            (34, 2),
            (38, 4.3),
            (61, 3.9),
            (64, 12),
            (74, 8),
            (81, 1),
            (97, 0),
        ],
        "up": [
            (1, 0),
            (15, -0.45),
            (19, -3),
            (38, -2),
            (46, -1.6),
            (62, -3.5),
            (67, 1.5),
            (88, 0.6),
            (97, 0),
        ],
        "blink": [
            (1, 0),
            (19, 0.07),
            (23.2, 0.99),
            (24, 1),
            (27.5, 0.03),
            (54, 0),
            (66, 0.02),
            (69, 0.87),
            (73, 0),
            (97, 0),
        ],
        "smile": [
            (1, 0),
            (12, 0.1),
            (18, 0.068),
            (23, -0.19),
            (32, -0.79),
            (41, -0.84),
            (54, -0.82),
            (63, -0.69),
            (72, -0.32),
            (80, 0.028),
            (90, -0.034),
            (97, 0),
        ],
        "brow": [(1, 0), (24, 0.04), (34, 0.5), (43, 0.4), (55, 0.57), (68, 0.27), (79, 0.02), (97, 0)],
        "breeze": [(1, 0), (17, 0.15), (32, -0.22), (56, 0.10), (71, 0.18), (83, -0.21), (97, 0)],
        "r0z": [
            (1, 0),
            (15, -0.8),
            (25, 7),
            (38, 15),
            (44, 14),
            (59, 14.9),
            (70, 6.5),
            (84, -1.3),
            (97, 0),
        ],
        "r0x": [
            (1, 0),
            (13, -1.3),
            (24, 1.5),
            (37, -0.1),
            (48, 1.7),
            (59, 1.32),
            (68, 2.6),
            (82, -1.13),
            (97, 0),
        ],
        "r0y": [(1, 0), (13, 1.3), (30, -3.7), (43, -6), (60, -5.2), (74, -2), (87, 1.16), (97, 0)],
        "r1z": [(1, 0), (17, -0.45), (33, 4.4), (58, 4.8), (76, 0.65), (86, -0.45), (97, 0)],
        "r1y": [(1, 0), (24, -0.9), (42, -2.3), (61, -2), (84, 0.44), (97, 0)],
        "r2x": [(1, 0), (16, -0.41), (43, 0.65), (54, 0.47), (83, -0.58), (97, 0)],
        "r2y": [(1, 0), (18, 0.21), (40, 0.66), (69, 0.39), (97, 0)],
    },
}


def held(folder, structure=None):
    """Isolate the photograph in a stronger layer. Leave all topology in the USDZ."""
    from pxr import Sdf, Usd, UsdGeom

    layer = Usd.Stage.CreateNew((folder / "Company/Hold.usdc").as_posix())
    layer.GetRootLayer().subLayerPaths = ["./La-Doublure.usdc"]
    layer.SetEndTimeCode(COUNT)
    for item in layer.GetPrimAtPath("/World").GetChildren():
        if item.GetName() not in ACTING:
            item.SetActive(False)
        elif structure:
            # Carry the original performance's layer offset through the
            # stronger reference before sampling the held body and gaze.
            rig = item.GetChild("Player")
            (original,) = rig.GetMetadata("references").GetAppliedItems()
            rig.GetReferences().SetReferences(
                [Sdf.Reference("./" + structure, layerOffset=original.layerOffset)]
            )
            if not rig.GetChild("Face").GetChild("Mask").GetCustomDataByKey("casting:frame"):
                raise ValueError(f"Head did not compose on {item.GetName()}")
    readings = [
        (a, a.Get(HOLD)) for p in layer.Traverse() for a in p.GetAttributes() if a.GetNumTimeSamples()
    ]
    for prop, value in readings:
        # A stronger held weight vector must carry its exact token order.
        # The earlier finish simply skips LipPressure in its mesh mappings.
        if prop.GetName() == "blendShapeWeights":
            channels = prop.GetPrim().GetAttribute("blendShapes")
            channels.Set(channels.Get())
        prop.Set(value)
    # A restrained push follows the change of attention. No camera cut.
    lens = UsdGeom.Camera.Get(layer, "/Cameras/Dolly")
    focal = lens.GetFocalLengthAttr()
    start = focal.Get()
    for f in range(COUNT + 3):
        focal.Set(float(start * (1.0 + 0.015 * (1.0 - math.cos(math.tau * (f - 1) / COUNT)))), float(f))
    layer.GetRootLayer().Save()


def keyframes(parm, sequence):
    # Include the keys either side of the loop for the first and last shutter.
    prev = [(f - COUNT, v) for f, v in sequence[-2:-1]]
    post = [(f + COUNT, v) for f, v in sequence[1:2]]
    muse_retake.keyframes(parm, prev + sequence + post)


# Turn down towards the other sitter a moment before the smile breaks.
# Leave room for the upper lashes to lift as she catches her breath.
READER = {
    "r0x": [
        (1, 0),
        (16, 0.65),
        (25, -0.77),
        (32, 2.73),
        (45, 0.31),
        (53, 1.95),
        (64, 3.38),
        (73, 2.04),
        (84, -0.62),
        (97, 0),
    ],
    "r0y": [(1, 0), (19, -1.87), (35, -3.2), (50, 2.35), (61, 0.83), (73, 1.18), (85, -1.44), (97, 0)],
    "blink": [
        (1, 0),
        (29, 0.02),
        (31.4, 1),
        (32.1, 1),
        (35.8, 0.01),
        (48, 0.0),
        (60, 0.0),
        (74, 0.014),
        (97, 0),
    ],
    "brow": [
        (1, 0),
        (8, -0.06),
        (17, 0.29),
        (30, 0.12),
        (39, -0.18),
        (53, 0.04),
        (67, -0.056),
        (80, 0.24),
        (97, 0),
    ],
}


def stage_controls(net, sculpt=False):
    import hou

    for name, channels in ACTING.items():
        panel = net.node(name)
        pose = hou.node("/obj/" + name + "/Pose")
        panel.parm("pose").set(1)
        pose.parm("transformations").set(3)
        for i, joint in enumerate(("head", "neck01", "spine03")):
            pose.parm(f"group{i}").set("@name=" + joint)
        if sculpt and name == "Reader":
            channels = {**channels, **READER}
        for channel, sequence in channels.items():
            control = pose if channel.startswith("r") else panel
            keyframes(control.parm(channel), sequence)
    net.node("Director").parm("show_film").pressButton()
    hou.setFrame(1)


def expose(net, folder, args):
    """Read the actual Rig Pose and face layer at the centre and edges of every shutter."""
    from pxr import Usd

    from . import solaris

    out = folder / "Theatre.usdc"
    karma = net.node("Karma_Film")
    karma.setParms(
        {
            "resolutionx": args.width,
            "resolutiony": args.width * 5 // 9,
            "samplesperpixel": args.samples,
            "picture": "$HIP/frames/shot.$F4.png",
        }
    )
    solaris.save_stage(karma, out, end_frame=COUNT, keep_assets=True)
    stage = Usd.Stage.Open(out.as_posix())
    muse_retake.record_motion(stage, net.node("OUT_FILM"), ACTING, COUNT, loop=True)
    for name in ACTING:
        weights = stage.GetAttributeAtPath(f"/World/{name}/Player/Garden.blendShapeWeights")
        if abs(weights.Get(1.0)[0] - weights.Get(50.0)[0]) < 0.5:
            raise ValueError(f"Missing expression in {name}")
    stage.GetRootLayer().Save()


def prepare(folder, args):
    from . import muse_hip

    model, digest = muse_retake.company(folder, args.component)
    roles = muse_retake.marks(model["performances"])
    roles = {
        n: {**roles[n], "hold": HOLD - roles[n]["offset"], "last": COUNT, "frame": f}
        for n, f in (("Reader", 50), ("Conjuror", 12))
    }
    structure = None
    if args.sculpt:
        from . import role_foundation

        structure = role_foundation.build(folder / muse_retake.COMPANY).name
    held(folder, structure)
    net = muse_retake.graph(folder, roles, loop=COUNT, tailored=model.get("tieFit") == "Fitted")
    stage_controls(net, args.sculpt)
    expose(net, folder, args)
    muse_hip.silent_mix(folder, COUNT)
    shutil.copyfile(Path(__file__).with_name("Smile.md"), folder / "Notes.md")
    return take.fixed(
        folder,
        {
            "study": "smile",
            "stem": STEM,
            "count": COUNT,
            "detail": "Hero",
            "camera": "/Cameras/Dolly",
            "shutter": 135.0,
            "fields": [],
            "roles": roles,
            "width": args.width,
            "height": args.width * 5 // 9,
            "samples": args.samples,
            "component_sha256": digest,
            "avatar_sha256": model["avatar_sha256"],
            "finish": "CloseUp",
            **({"structure": "Company/" + structure} if structure else {}),
        },
    )
