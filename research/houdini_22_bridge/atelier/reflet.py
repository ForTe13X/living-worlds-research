# SPDX-License-Identifier: MIT
"""Le miroir. Two casts of a single USD asset, across the same silvered frame."""

from __future__ import annotations

import numpy as np

from . import cues, elbow, fittings, muse_fit, muse_performance
from . import looking_glass as glass
from .forms import tint, unit, v3
from .setpieces import SetPieces, yaw_matrix

CAMERA = "/Cameras/Glass"
PLAYERS = ("/World/Cast/Visitor", "/World/Cast/Answer")
VALUES = {
    "hero": True,
    "lag": glass.DELAY,
    "address": 1.0,
    "iris": 1.0,
    "dolly": 1.0,
    "shutter": 135.0,
    "sun": 1.0,
    "fill": 1.0,
    "shop": 1.0,
}
DIALS = [
    (
        "Stage",
        [
            ("hero", "Hero resolution", 0, 1),
            ("lag", "Delay the answer (frames)", 0.0, 32.0),
            ("address", "Look into lens", 0.0, 1.0),
        ],
    ),
    (
        "Window",
        [
            ("sun", "Hair light", 0.2, 2.0),
            ("fill", "Front return", 0.2, 2.0),
            ("shop", "Practical lights", 0.1, 2.0),
        ],
    ),
    (
        "Camera",
        [
            ("dolly", "Arc length", 0.0, 1.25),
            ("iris", "F-stop multiplier", 0.45, 2.0),
            ("shutter", "Shutter angle", 0.0, 180.0),
        ],
    ),
]

LAYERS = [
    ("Duet", "reflet", "marks", "lag hero shutter"),
    ("Glass", "reflet", "room", "shop"),
    ("Window", "reflet", "illuminate", "sun fill shop"),
    ("Answer", "reflet", "photograph", "dolly iris shutter"),
    ("Eyelines", "reflet", "sight", "address"),
]


def prepare_player(actor):
    from pxr import Usd, UsdSkel

    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
    rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
    query = cache.GetSkelQuery(rig)
    paths = rig.GetJointsAttr().Get()
    names = list(rig.GetJointNamesAttr().Get())
    parents = np.array(UsdSkel.Topology(paths).GetParentIndices())
    bind = np.asarray(rig.GetBindTransformsAttr().Get())
    world = np.array(query.ComputeJointSkelTransforms(1.0))
    from types import SimpleNamespace

    p = SimpleNamespace(**(fittings.VALUES | {"tilt": 0.0}))
    fittings.arrange(world, bind, names, parents, fittings.shoe_points(actor, cache), False, p)
    world[:, 3, :3] -= world[0, 3, :3] * [1.0, 0.0, 1.0]
    hand = next(q for q in Usd.PrimRange(actor) if q.GetName() == "RightHand")
    pts = np.asarray(hand.GetAttribute("points").Get())
    j, w = cache.GetSkinningQuery(hand).ComputeVaryingJointInfluences(len(pts))
    skin = pts, np.asarray(j).reshape(len(pts), -1), np.asarray(w).reshape(len(pts), -1)
    return glass.Touch(names, parents, bind, world, skin)


def marks(stage, p):
    from pxr import Gf, UsdGeom, UsdSkel, Vt

    for other, path in enumerate(PLAYERS):
        actor = stage.GetPrimAtPath(path)
        for name, choice in (
            ("detail", "Hero" if p.hero else "Stage"),
            ("styling", "Loose" if other else "Fedora"),
            ("motion", "Promenade"),
        ):
            if not actor.GetVariantSets().SetSelection(name, choice):
                raise ValueError(f"{choice} is missing from {path}")
        rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
        player = prepare_player(actor)
        elbow.author(actor, player)
        anim = UsdSkel.Animation.Define(stage, path + "/Touch")
        anim.CreateJointsAttr(rig.GetJointsAttr().Get())
        anim.CreateBlendShapesAttr((*muse_performance.CHANNELS, *elbow.FOLD_NAMES))
        weights = anim.CreateBlendShapeWeightsAttr()
        tint = muse_performance.tint_driver(stage, path)
        for t in cues.shutter_times(1, glass.FRAMES, p.shutter):
            pose = glass.gesture(player, t, other, p.lag)
            local = pose.copy()
            local[1:] = pose[1:] @ np.linalg.inv(pose[player.parents[1:]])
            if not anim.SetTransforms(Vt.Matrix4dArray.FromNumpy(local), t):
                raise RuntimeError("Unresolved touch at frame " + str(t))
            values = muse_performance.drape(glass.expression(t, other), player.names, pose[:, 3, :3])
            tint(values, t)
            arm = glass.reply_time(t, p.lag if other else 0.0)
            weights.Set(Vt.FloatArray.FromNumpy(np.r_[values, elbow.fold_weights(arm)]), t)
        UsdSkel.BindingAPI.Apply(rig.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
        # Both placements share z=0. Horizontal and vertical coordinates at
        # the glass are identical. The other side reverses depth.
        m = np.eye(4)
        m[2, 2] = -1.0 if other else 1.0
        m[3, 2] = -glass.GLASS * m[2, 2]
        UsdGeom.Xformable(actor).AddTransformOp().Set(Gf.Matrix4d(m.tolist()))


def head_path(stage, path, times):
    from pxr import Usd, UsdSkel

    cache = UsdSkel.Cache()
    actor = UsdSkel.Root.Get(stage, path)
    cache.Populate(actor, Usd.PrimDefaultPredicate)
    rig = UsdSkel.Skeleton.Get(stage, path + "/Rig")
    index = list(rig.GetJointNamesAttr().Get()).index("head")
    q = cache.GetSkelQuery(rig)
    model = np.asarray(rig.ComputeLocalToWorldTransform(1))
    return np.stack([np.asarray(q.ComputeSkinningTransforms(t)[index]) @ model for t in times])


def sight(stage, p):
    """Only override eye weights. Camera edits need no resampling of the sleeve."""
    from pxr import UsdGeom, UsdSkel, Vt

    camera = UsdGeom.Camera.Get(stage, CAMERA)
    times = camera.GetFocalLengthAttr().GetTimeSamples()
    heads, clips = [], []
    for path in PLAYERS:
        heads.append(head_path(stage, path, times))
        clips.append(UsdSkel.Animation.Get(stage, path + "/Touch"))
        for name in glass.EYE_KEYS:
            api = UsdSkel.BindingAPI(stage.GetPrimAtPath(path + "/Face/" + name))
            channels = api.GetBlendShapesAttr()
            ids = list(channels.Get())
            if not set(muse_performance.AIM).issubset(ids):
                raise ValueError(f"Missing aim shapes on {path}/{name}")
            channels.Set([name + key if key in muse_performance.AIM else key for key in ids])
    camera_path = np.array([np.asarray(camera.GetCamera(t).transform)[3, :3] for t in times])
    for other, clip in enumerate(clips):
        order = clip.GetBlendShapesAttr()
        keys = list(order.Get())
        guide = [keys.index(name) for name in muse_performance.AIM]
        eye_order = keys + list(glass.GLANCE)
        order.Set(eye_order)
        glint = muse_performance.gaze_driver(stage, PLAYERS[other], eye_order)
        partner = (np.r_[glass.EYES_LOCAL.mean(axis=0), 1.0] @ heads[1 - other])[:, :3]
        weights = clip.GetBlendShapeWeightsAttr()
        # The first authored sample in this layer hides all weaker samples.
        base = np.stack([weights.Get(t) for t in times])
        for i, t in enumerate(times):
            motion = glass.glances(
                t, other, heads[other][i], partner[i], camera_path[i], base[i, guide], p.address
            )
            data = np.r_[base[i], motion].astype(np.float32)
            weights.Set(Vt.FloatArray.FromNumpy(data), t)
            glint(data, t)


def arched_frame(frame):
    """Cut the crown and jambs from one continuous moulding with a worn silver lip."""
    # Travel counterclockwise around the opening, then out along the profile.
    t = np.linspace(0, np.pi, 129)
    x, y = 0.356 * np.cos(t), 0.272 * np.sin(t)
    stile = np.linspace(1.559, 0.979, 84)[1:-1]
    path = np.concatenate(
        [
            v3(x, 1.559 + y, 0),
            v3(-x[0], stile, 0),
            v3(-x, 0.979 - y, 0),
            v3(x[0], stile[::-1], 0),
        ]
    )
    tangent = unit(np.roll(path, -1, axis=0) - np.roll(path, 1, axis=0))
    normal = np.cross(tangent, [0.0, 0.0, 1.0])
    front = np.array([0.0, 0.0, -1.0])

    def ribbon(material, profile):
        points = np.stack([path + spread * normal + depth * front for spread, depth, _ in profile])
        colors = np.stack([tint(c) for _, _, c in profile])[:, None]
        frame.patch(material, points, colors, True)

    ribbon("Joinery", [(0.067, 0.017, "0f2421"), (1.97, 0.017, "20423b")])
    ribbon(
        "LeafGold",
        [
            (0.0, -0.006, "294238"),
            (0.0, 0.012, "635035"),
            (0.001, 0.014, "b08550"),
            (0.003, 0.015, "ffe2a6"),
            (0.0045, 0.013, "955124"),
            (0.006, 0.012, "7e461e"),
            (0.013, 0.019, "d49753"),
            (0.013, 0.021, "905221"),
            (0.015, 0.022, "deb769"),
            (0.018, 0.021, "9d632a"),
            (0.018, 0.018, "703e1d"),
            (0.024, 0.016, "955021"),
            (0.031, 0.019, "b97e36"),
            (0.041, 0.033, "a67435"),
            (0.043, 0.04, "754522"),
            (0.046, 0.041, "d79c46"),
            (0.047, 0.04, "975626"),
            (0.048, 0.042, "c5843c"),
            (0.05, 0.044, "b27137"),
            (0.053, 0.045, "e5ba77"),
            (0.057, 0.045, "dfb569"),
            (0.062, 0.042, "936332"),
            (0.064, 0.038, "643e25"),
            (0.066, 0.037, "7b521e"),
            (0.067, 0.038, "eac879"),
            (0.069, 0.036, "ab683b"),
            (0.070, 0.0, "361e18"),
        ],
    )
    # Tiny hand-set bosses in a channel, with a seed pearl every ninth bead.
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    samples = np.arange(0, distance[-1], 0.0096)

    def sample(data):
        return np.stack([np.interp(samples, distance, axis) for axis in data.T], axis=1)

    n = unit(sample(normal))
    c = sample(path) + n * 0.024 + 0.0168 * front
    e = np.cross(front, n)
    az = np.arange(12) * (np.pi / 6)
    bead = n[:, None] * np.cos(az)[:, None] + e[:, None] * np.sin(az)[:, None]
    lat = np.linspace(-0.2, 1.545, 6)[:, None, None]
    dome = bead[:, None] * np.cos(lat) + front * np.sin(lat)
    pearl = np.arange(len(c)) % 9 == 0
    radius = np.where(pearl, 0.00465, 0.00372)[:, None, None, None]
    pigment = np.where(pearl[:, None], tint("efd7a4"), tint("d89244"))
    frame.patch("LeafGold", c[:, None, None] + radius * dome, pigment[:, None, None], True)

    # Two cuts in the glass and the oxidised old backing directly at the rim.
    ribbon(
        "Silver",
        [
            (-0.008, 0.0, "4a594f"),
            (-0.0065, 0.001, "dac49e"),
            (-0.005, 0.0, "71664d"),
            (0.0, 0.0004, "272520"),
        ],
    )
    for spread, width in ((-0.023, 0.0011), (-0.027, 0.00045)):
        ribbon(
            "Silver",
            [(spread - width, 0.0, "626a63"), (spread, 0.00062, "d9d1b1"), (spread + width, 0.0, "9d9b83")],
        )
    rng = np.random.default_rng(17)
    indices = rng.integers(0, len(path), 2700)
    depth = -0.005 - np.minimum(0.066, rng.exponential(0.008, len(indices)))
    bases = path[indices] + depth[:, None] * normal[indices] + 0.0014 * front
    scale = rng.uniform(0.00025, 0.00095, len(indices))[:, None]
    a = scale * normal[indices]
    b = rng.uniform(0.4, 2.3, (len(indices), 1)) * scale * tangent[indices]
    flakes = np.stack([bases + b, bases + a, bases - b, bases - a], axis=1)
    wear = rng.choice([tint("e1bd82"), tint("7c673b"), tint("3f3924")], len(bases))
    frame.faces("Silver", flakes, wear[:, None])


def room(stage, p):
    from . import passage
    from .stage import Drawing, surface

    for material, rough, metal, glow in [
        ("Joinery", 0.58, 0.06, 0.0),
        ("LeafGold", 0.337, 0.61, 0.0),
        ("Bindings", 0.49, 0.0, 0.0),
        ("Card", 0.73, 0.0, 0.0),
        ("Windows", 0.4, 0.0, 1.11 * p.shop),
        ("Brocatelle", 0.77, 0.03, 0.0),
    ]:
        surface(stage, material, roughness=rough, specular=0.32, metal=metal, glow=glow)
    a = SetPieces(Drawing(stage, "/World/Room/Books", matrix=yaw_matrix(np.pi), offset=[0.44, 0.208, 2.45]))
    passage.shelf(a, np.random.default_rng(318), 0.0, -1, p)
    a.box("Joinery", [0.0, 1.5, -0.62], [7.0, 3.5, 0.08], "513121")
    a.flush()
    frame = SetPieces(Drawing(stage, "/World/Room/Frame"))
    surface(stage, "Silver", roughness=0.28, specular=0.5, metal=0.38, glow=0.21 * p.shop)
    arched_frame(frame)
    frame.flush()


def illuminate(stage, p):
    from pxr import UsdLux

    from .stage import light, skylight

    skylight(stage, (0.81, 0.87, 1.0), 0.285 * p.fill)
    for name, pos, target, radius, power, rgb in [
        ("Casement", (0.68, 2.13, -0.26), (0.0, 1.54, 0.49), 0.48, 3.15 * p.fill, (1.0, 0.81, 0.63)),
        ("Stair", (-0.74, 1.73, -0.5), (0.0, 1.59, 0.44), 0.34, 5.85 * p.fill, (1.0, 0.904, 0.839)),
        (
            "EyeLight",
            (-0.218, 1.786, -0.926),
            (-0.03, 1.642, 0.403),
            0.142,
            19.28 * p.fill,
            (1.0, 0.94, 0.88),
        ),
        ("Streak", (-0.65, 2.07, 1.14), (0.0, 1.55, 0.38), 0.19, 67.6 * p.sun, (1.0, 0.633, 0.28)),
        ("Copper", (0.42, 1.95, 0.12), (0.0, 1.58, -0.56), 0.23, 8.45 * p.sun, (1.0, 0.72, 0.41)),
        ("Ceiling", (0.23, 2.31, 1.45), (0.36, 1.56, 2.4), 0.54, 4.04 * p.shop, (1.0, 0.683, 0.421)),
    ]:
        disk = light(stage, name, pos, target, radius, power, rgb)
        if name in {"Stair", "EyeLight"}:
            UsdLux.LightAPI(disk.GetPrim()).GetLightLinkCollectionAPI().CreateExcludesRel().SetTargets(
                [PLAYERS[0]]
            )


ARC = (
    (0, -0.518, 1.61, -1.441, -0.053, 1.544, 52.0),
    (29, -0.509, 1.592, -1.358, -0.073, 1.541, 52.7),
    (52, -0.467, 1.562, -1.254, -0.074, 1.558, 54.0),
    (75, -0.415, 1.584, -1.176, -0.063, 1.571, 55.0),
    (109, -0.337, 1.624, -1.017, -0.035, 1.607, 60.0),
    (122, -0.331, 1.628, -0.999, -0.033, 1.611, 60.0),
)
RACK = ((0, 0.0), (17, 0.0), (39, 1.0), (65, 1.0), (82, 0.0), (121, 0.0))


def lens(t, p, eyes):
    first = np.array(ARC[0][1:])
    values = first + p.dolly * (cues.curve(t, ARC) - first)
    eye = values[:3]
    aim = np.r_[values[3:5], 0.0]
    rack = cues.curve(t, RACK)[0]
    focus = eyes * (1 - rack) + glass.CONTACT_POINT * rack
    return eye, aim, values[-1], float((focus - eye) @ unit(aim - eye)), (5.18 + 2.96 * rack) * p.iris


def photograph(stage, p):
    from . import muse_ink
    from .stage import camera

    times = tuple(cues.shutter_times(1, glass.FRAMES, p.shutter))
    heads = head_path(stage, PLAYERS[1], times)
    # The eyes travel as she leans in. Pull to the visible corneal plane.
    centre = glass.EYES_LOCAL.mean(axis=0) + [0.0, 0.0, 0.0133 * muse_fit.HEAD_SCALE]
    eyes = (np.r_[centre, 1.0] @ heads)[:, :3]
    for t, target in zip(times, eyes, strict=True):
        eye, aim, f, distance, iris = lens(t, p, target)
        cam = camera(stage, "Glass", eye, aim, lens=f, aspect=1.85, focus=distance, fstop=iris, frame=t)
    cam.CreateShutterOpenAttr(-p.shutter / 720.0)
    cam.CreateShutterCloseAttr(p.shutter / 720.0)
    for path in PLAYERS:
        muse_ink.follow(stage.GetPrimAtPath(path), cam, glass.FRAMES)
