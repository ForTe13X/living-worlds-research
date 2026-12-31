# SPDX-License-Identifier: MIT
"""La passante. A six-second dolly and push-in on a referenced performer."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import cues, take
from .forms import fade, unit

CAMERA = "/Cameras/Passage"
ACTOR = "/World/Cast/Visitor"
ASPECT = 1.85
FRAMES = 144

# Time, orbital angle, working distance, eye height, vertical field in
# metres, horizontal lead and the portion of the head tilt we follow.
# The track relaxes before the first laugh. The push-in begins as
# the actor leaves the wide mark and accelerates into the second glance.
TRACK = (
    (-4.0, -61.0, 4.18, 0.982, 2.35, -0.445, 0.0),
    (18.0, -65.0, 4.13, 1.022, 2.30, -0.184, 0.0),
    (41.0, -68.0, 4.04, 1.093, 2.21, 0.313, 0.0),
    (63.0, -71.6, 4.10, 1.144, 2.216, 0.337, 0.0),
    (76.0, -69.0, 4.058, 1.18, 2.217, 0.20, 0.0),
    (91.0, -61.3, 3.69, 1.245, 1.96, 0.18, 0.142),
    (106.0, -46.0, 2.94, 1.43, 1.305, 0.178, 0.588),
    (120.0, -34.0, 2.26, 1.645, 0.777, 0.037, 0.901),
    (132.0, -29.0, 1.913, 1.758, 0.588, -0.051, 1.0),
    (146.0, -27.0, 1.749, 1.787, 0.517, -0.074, 1.0),
)
TABLE = np.array([-2.22, 0.768, 0.318])
COMMON_VALUES = {
    "hero": True,
    "iris": 1.0,
    "shutter": 135.0,
    "sun": 1.0,
    "bounce": 1.0,
    "shop": 1.0,
    "bloom": 1.0,
}
VALUES = {
    **COMMON_VALUES,
    "fedora": True,
    "salute": False,
    "gather": 0.0,
    "lead": 1.0,
    "prelude": 1.0,
}
SET_DIALS = [
    ("Bookshop", [("bloom", "Geraniums", 0.0, 1.5), ("shop", "Window lamps", 0.0, 2.0)]),
    ("Daylight", [("sun", "Afternoon", 0.1, 2.0), ("bounce", "Warm return", 0.1, 2.0)]),
]
DIALS = [
    ("Cast", [("hero", "Hero geometry", 0, 1), ("fedora", "Hat and loose tie", 0, 1)]),
    ("Gesture", [("salute", "Brush the brim", 0, 1), ("gather", "Gather the fingers", 0.0, 1.0)]),
    *SET_DIALS,
    (
        "Camera",
        [
            ("prelude", "Opening on the star", 0.0, 1.0),
            ("iris", "Iris scale", 0.7, 2.6),
            ("lead", "Lead room", 0.55, 1.21),
            ("shutter", "Shutter angle", 0.0, 180.0),
        ],
    ),
]


SET_AND_LIGHT = [
    ("Librairie", "passage", "street", "shop bloom"),
    ("Late_light", "passante", "light_passage", "sun bounce"),
]


def select(stage, p):
    pairs = (
        ("detail", "Hero" if p.hero else "Stage"),
        ("styling", "Fedora" if p.fedora else "Loose"),
        ("motion", "Promenade"),
    )
    actor = stage.GetPrimAtPath(ACTOR)
    if not actor:
        raise ValueError("Missing the referenced actor")
    variants = actor.GetVariantSets()
    for name, choice in pairs:
        if choice not in variants.GetVariantSet(name).GetVariantNames() or not variants.SetSelection(
            name, choice
        ):
            raise ValueError(f"Cannot cast {choice}")

    lift = getattr(p, "salute", False) and p.fedora
    gather = getattr(p, "gather", 0.0)
    if lift or gather:
        from . import salute

        reveal = 1.0 - getattr(p, "prelude", 1.0) if lift else 0.0
        salute.perform(stage, actor, lift, gather, reveal=reveal)


def cast_query(stage):
    """Resolve the active variant after composition in the shot."""
    from pxr import Usd, UsdSkel

    actor = stage.GetPrimAtPath(ACTOR)
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
    rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
    query = cache.GetSkelQuery(rig)
    if not query or not query.GetAnimQuery():
        raise ValueError("Select the filmed walk on the referenced character")
    return rig, query, list(rig.GetJointNamesAttr().Get())


def marks(stage):
    """Measure the shot from the composed skeleton, in the shot's world."""
    from .muse_fit import EYE_LINE

    skeleton, q, names = cast_query(stage)
    index = names.index("head")
    eyes = []
    ground = []
    for t in range(1, FRAMES + 1):
        xf = np.asarray(skeleton.ComputeLocalToWorldTransform(t))
        centre = np.r_[EYE_LINE, 1.0] @ np.asarray(q.ComputeSkinningTransforms(t)[index]) @ xf
        hip = np.asarray(q.ComputeJointSkelTransforms(t)[0])[3] @ xf
        ground.append([hip[0], 0.935, hip[2]])
        eyes.append(centre[:3])
    return np.stack((ground, eyes), axis=1)


def performance(stage, source):
    """Use contact times from the rig and positions from the final shot.

    The catch step changes the trajectory. The input ankle coordinates
    no longer describe the performer after tailoring and placement.
    """
    receipt = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    path = source / "source/Skeleton.npz"
    if take.digest(path) != receipt["input_sha256"]:
        raise ValueError("The source motion changed after publishing")
    with np.load(path, allow_pickle=False) as raw:
        down = raw["stance"]
        fps = float(raw["fps"])
    if fps != 24.0 or down.shape != (FRAMES, 2) or not np.isin(down, (0, 1)).all():
        raise ValueError("Expected two feet and 144 contacts sampled at 24 fps")
    skeleton, q, names = cast_query(stage)
    selected = ["foot.L", "foot.R"]
    ix = [names.index(n) for n in selected]
    feet = []
    for f in range(1, FRAMES + 1):
        xf = np.asarray(skeleton.ComputeLocalToWorldTransform(f))
        xforms = q.ComputeJointSkelTransforms(f)
        feet.append([(np.asarray(xforms[i])[3] @ xf)[:3] for i in ix])
    return {"fps": fps, "stance": down, "names": selected, "joint_P": np.asarray(feet)}


def block(path):
    """Slow track on ground marks and a shorter follow on the close-up."""

    def filter_track(p, h):
        k = np.hanning(2 * h + 1)
        return np.stack(
            [np.convolve(np.pad(row, (h, h), mode="edge"), k / k.sum(), mode="valid") for row in p.T],
            axis=1,
        )

    body = filter_track(path[:, 0], 13)
    head = filter_track(path[:, 1], 7)
    head[:, 1] -= 0.052
    return body, head, path[:, 1]


def tabletop(t):
    """The same opening move can be run in pre-roll at the end of the insert."""
    mark = TABLE + np.array([-0.022, 0.051, 0.061])
    small = TABLE + np.array([-0.601 - 0.004 * t, 0.513 - 0.005 * t, 0.651 + 0.004 * t])
    return small, mark


def lens(t, rail, p):
    def point(values):
        x = np.clip(t - 1.0, 0.0, len(values) - 1)
        i = min(int(x), len(values) - 2)
        return values[i] + (x - i) * (values[i + 1] - values[i])

    body, head, eyes = map(point, rail)
    yaw, distance, height, span, lead, amount = cues.curve(t, TRACK)
    angle = np.deg2rad(yaw)
    radial = np.array([np.sin(angle), 0.0, np.cos(angle)])
    across = np.array([np.cos(angle), 0.0, -np.sin(angle)])
    centre = body + (head - body) * amount
    aim = centre + lead * p.lead * across
    eye = centre + distance * radial
    eye[1] = height
    focal = 36.0 * np.linalg.norm(aim - eye) / (ASPECT * span)
    # Glide over the endpaper, then lift to the performer. Interpolate
    # view directions (not targets several metres apart) to give the
    # operator an even pan while the focus travels in dioptres.
    opening = p.prelude * (1.0 - fade(6.0, 30.0, t))
    small, mark = tabletop(t)
    forward = unit((1.0 - opening) * unit(aim - eye) + opening * unit(mark - small))
    eye = eye + opening * (small - eye)
    aim = eye + forward
    focal += (43.5 - focal) * opening
    focus = (eyes - eye) @ forward
    # The same dial controls the rack and the camera move. Without
    # the insert, stay with her eyes from the first exposed frame.
    change = 1.0 - p.prelude * (1.0 - float(fade(11.0, 27.0, t)))
    near = max(0.38, (mark - eye) @ forward)
    focus = 1.0 / ((1.0 - change) / near + change / focus)
    stop = p.iris * (2.79 - 0.37 * change + 1.72 * fade(99.0, 137.0, t))
    return eye, aim, focal, focus, stop


def photograph(stage, p):
    from . import muse_ink
    from .stage import camera

    rail = block(marks(stage))
    for t in cues.shutter_times(1, FRAMES, p.shutter):
        eye, aim, mm, focus, stop = lens(t, rail, p)
        cam = camera(stage, "Passage", eye, aim, mm, 36.0, ASPECT, focus, stop, t)
    cam.CreateShutterOpenAttr(-p.shutter / 720.0)
    cam.CreateShutterCloseAttr(p.shutter / 720.0)
    muse_ink.follow(stage.GetPrimAtPath(ACTOR), cam, FRAMES)


def light_passage(stage, p):
    from pxr import UsdLux

    from .stage import light, skylight

    skylight(stage, (0.795, 0.886, 1.0), 0.302 * p.bounce)
    # Late sun along the bookshop. One broad bounce outside the frame
    # and a smaller eye light at the far end of the track.
    for name, pos, aim, size, flux, tint, cone in [
        ("Avenue", (1.6, 4.25, -3.95), (-0.12, 1.02, 1.83), 0.485, 181.0 * p.sun, (1.0, 0.647, 0.32), 54.0),
        ("Canvas", (-3.74, 4.48, 4.5), (0.0, 1.0, 2.0), 1.49, 9.74 * p.bounce, (1.0, 0.874, 0.72), 73.0),
        ("Books", (-2.64, 2.74, -4.61), (1.47, 1.42, 0.6), 0.73, 40.0 * p.sun, (1.0, 0.721, 0.42), 46.0),
        (
            "Reflet",
            (-1.37, 1.94, 4.865),
            (-0.45, 1.62, 3.31),
            0.52,
            3.52 * p.bounce,
            (1.0, 0.855, 0.691),
            48.0,
        ),
        ("Brim", (0.77, 2.845, 2.53), (-0.4, 1.61, 3.35), 0.31, 10.2 * p.sun, (1.0, 0.681, 0.393), 47.0),
    ]:
        lamp = light(stage, name, pos, aim, size, flux, tint)
        beam = UsdLux.ShapingAPI.Apply(lamp.GetPrim())
        beam.CreateShapingConeAngleAttr(cone)
        beam.CreateShapingConeSoftnessAttr(0.51)


class Shot(NamedTuple):
    values: dict
    dials: list
    layers: list
    clip: str
    extra: tuple = ()
    camera: str = CAMERA
    cast: tuple = (ACTOR,)


def staging(study):
    """One asset package, one or more independent references per shot."""
    from . import muse_ink

    if study == "miroir":
        from . import reflet

        return Shot(
            reflet.VALUES,
            reflet.DIALS,
            reflet.LAYERS,
            "Touch",
            (
                "reflet",
                *muse_ink.SOURCES,
                "looking_glass",
                "elbow",
                "muse_performance",
                "muse_hands",
                "muse_motion",
                "fittings",
                "muse_balance",
            ),
            reflet.CAMERA,
            reflet.PLAYERS,
        )
    if study == "signet":
        from . import signet

        return Shot(
            signet.VALUES,
            signet.DIALS,
            signet.LAYERS,
            "Bookmark",
            ("signet", "grip", "fittings", "muse_balance", "muse_hands", "muse_motion"),
        )
    if study != "passante":
        raise ValueError(f"Unknown bookshop shot {study}")
    layers = [
        ("Fit", "passante", "select", "hero fedora salute gather prelude"),
        *SET_AND_LIGHT,
        ("Follow", "passante", "photograph", "iris lead shutter prelude"),
    ]
    return Shot(
        VALUES,
        DIALS,
        layers,
        "Promenade",
        (
            "salute",
            *muse_ink.SOURCES,
            "elbow",
            "looking_glass",
            "muse_performance",
            "fittings",
            "muse_motion",
            "muse_hands",
            "muse_balance",
        ),
    )


def block_scene(net, assets, shot, shutter, hero, adjustments):
    from . import live

    node = None
    for path in shot.cast:
        name = path.rsplit("/", 1)[1] if len(shot.cast) > 1 else "Rebel_Muse"
        ref = net.createNode("reference", name)
        ref.setParms({"filepath1": assets + "/Cast/Rebel-Muse.usda", "primpath1": path})
        if node is not None:
            ref.setInput(0, node)
        node = ref
    direction = live.direction(
        net, dict(shot.values, hero=hero, shutter=float(shutter)), shot.dials, adjustments
    )
    direction.setInput(0, node)
    node = direction
    for name, module, action, keys in shot.layers:
        node = live.layer(node, name, action, keys, "Direction", module)
    return node


def graph(folder, width, samples, shutter, hero, shot, count, *, adjustments=None):
    from . import live, solaris

    net = live.begin(folder / "Stage.hiplc", count)
    node = block_scene(net, "$HIP", shot, shutter, hero, adjustments)
    render = solaris.settings(
        node, shot.camera, "$HIP/light/shot.$F4.exr", width, width * 20 // 37, samples, bristles=True
    )
    render.setParms({"enablemblur": 1, "hitPz": 1})
    net.layoutChildren()
    return render


def cast_files(files=(), prefix=""):
    from . import muse_fit

    required = {"Rebel-Muse.usda", "LICENSE", "notices/Anny.txt", "notices/MPFB2.txt"}
    for level in ("Hero", "Stage"):
        required.add("Parts/" + level + ".usda")
        for section in ("Body", "Loose", "Fedora"):
            required.add("Parts/" + level + section + ".usdc")
    required.add("Parts/Promenade.usdc")
    if prefix + muse_fit.CUT in files:
        required.add(muse_fit.CUT)
    return required


def using(folder, source, *, cast="Cast"):
    """Reference just the component and its parts. Keep the shot relocatable."""
    receipt = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    if receipt.get("study") != "avatar" or receipt.get("component") != "Rebel-Muse.usda":
        raise ValueError("Use a published Rebel Muse asset")
    take.copy_verified(
        source, folder / cast, {n: receipt["files"][n] for n in sorted(cast_files(receipt["files"]))}
    )
    take.write(
        folder / cast / "Source.json",
        {
            "receipt_sha256": take.digest(source / "manifest.json"),
            "component_sha256": receipt["files"]["Rebel-Muse.usda"],
            "clip": receipt["clip"],
        },
    )
    return receipt


def build(folder, source, width, samples, shutter, hero, *, study="passante", adjustments=None):
    from . import live, solaris

    if source is not None:
        using(folder, source)
    shot = staging(study)
    duration = take.FILMS[study][1]
    live.package_sources(
        folder,
        [
            "cues",
            "cartomancy",
            "passage",
            "passante",
            "parterre",
            "setpieces",
            "take",
            "muse_fit",
            "mannequin",
            *shot.extra,
        ],
    )
    print("Opening the bookshop", flush=True)
    node = graph(folder, width, samples, shutter, hero, shot, duration, adjustments=adjustments)
    solaris.save_stage(node, folder / "Theatre.usdc", end_frame=duration)
    print("Camera and cast ready", flush=True)
    return shot


def prepare(
    folder,
    source,
    sounds,
    width,
    samples,
    shutter,
    hero,
    *,
    study="passante",
    adjustments=None,
    previous=None,
):
    from pxr import Usd, UsdGeom

    from . import stepsound

    adjustments = adjustments or {}
    if source is None:
        previous.copy(
            [
                "Cast/" + name
                for name in sorted(cast_files(previous.shot["inputs"], "Cast/") | {"Source.json"})
            ]
        )
    shot = build(folder, source, width, samples, shutter, hero, study=study, adjustments=adjustments)
    wardrobe = "Fedora" if adjustments.get("fedora", True) else "Loose"
    stem, count = take.FILMS[study]
    if previous and sounds is None:
        audio = previous.track()
    elif study != "passante":
        audio = stepsound.lead_in(folder, count, sounds, interior=study == "miroir")
    else:
        stage = Usd.Stage.Open((folder / "Theatre.usdc").as_posix())
        audio = stepsound.write(
            folder,
            UsdGeom.Camera.Get(stage, CAMERA),
            performance(stage, source) if source else None,
            ambience=sounds,
            cues=None if source else previous.shot["sound"],
        )
    shutil.copyfile(folder / "Cast/LICENSE", folder / "LICENSE")
    shutil.copyfile(Path(__file__).with_name(study.capitalize() + ".md"), folder / "Notes.md")
    return take.fixed(
        folder,
        {
            "study": study,
            "stem": stem,
            "count": count,
            "width": width,
            "height": width * 20 // 37,
            "samples": samples,
            "shutter": shutter,
            "camera": shot.camera,
            "fields": take.painted_fields(),
            "sound": audio,
            "component": "Cast/Rebel-Muse.usda",
            "clip": shot.clip,
            "detail": "Hero" if hero else "Stage",
            "direction": adjustments,
            "styling": wardrobe if len(shot.cast) == 1 else ["Fedora", "Loose"],
        },
    )
