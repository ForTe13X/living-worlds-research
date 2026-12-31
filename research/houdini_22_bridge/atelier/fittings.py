# SPDX-License-Identifier: MIT
"""A pair of fittings on the same sweep. Both models use the filmed USD."""

from __future__ import annotations

import numpy as np

from . import muse_balance
from .forms import noise, rotation, tint

CAMERA = "/Cameras/Portrait"
CAMERAS = {"full": CAMERA, "front": "/Cameras/StandingClose", "turn": "/Cameras/WalkingClose"}
STILL = "/World/Cast/Standing"
STRIDE = "/World/Cast/Walking"
VALUES = {
    **muse_balance.DEFAULTS,
    "hero": True,
    "offset": 0.0,
    "feet": True,
    "arms": 1.0,
    "hands": 1.0,
    "contrast": 1.0,
    "tilt": 1.0,
    "bearing": 0.0,
    "turn": 70.5,
    "gap": 0.585,
    "key": 1.12,
    "edge": 1.57,
    "fill": 0.70,
    "pitch": 3.40,
    "distance": 12.0,
    "height": 0.88,
    "width": 1.320,
}
DIALS = [
    (
        "Sittings",
        [
            ("hero", "Hero geometry", 0, 1),
            ("feet", "Studio foot marks", 0, 1),
            ("arms", "Ease arms", 0.0, 1.0),
            ("hands", "Fingers and wrists", 0.0, 1.0),
            ("contrast", "Cloth contrast", 0.0, 1.0),
            ("tilt", "Head turn", 0.0, 1.0),
            ("bearing", "Portrait bearing", 0.0, 1.0),
            ("turn", "Walking angle", 45.0, 89.0),
            ("gap", "Distance between marks", 0.48, 0.85),
            ("offset", "Slide both marks (mm)", -32.0, 32.0),
        ],
    ),
    ("Proportions", muse_balance.DIALS),
    (
        "Light",
        [("key", "Window", 0.0, 2.0), ("edge", "Edge of the hat", 0.0, 2.0), ("fill", "Bounce", 0.0, 1.8)],
    ),
    (
        "Camera",
        [
            ("pitch", "Elevation angle", 0.0, 8.0),
            ("distance", "Camera distance", 5.0, 18.0),
            ("height", "Aim height", 0.77, 1.0),
            ("width", "Width at mark", 1.1, 1.65),
        ],
    ),
]


# Directions are in the local axes of the character, before the model turns
# to the camera. The original 24 fps walk remains untouched.
FRONT = (
    ("upperarm01.R", 0.0, 4.0, 2.0),
    ("upperarm01.L", 0.0, 3.0, -1.25),
    ("lowerarm01.L", 0.0, 1.0, -2.4),
    ("wrist.L", -8.0, -7.0, 7.0),
    ("wrist.R", 12.0, -6.0, -5.0),
)
WALK = (
    ("upperarm01.L", 0.0, -12.0, 2.0),
    ("lowerarm01.L", 0.0, 24.0, -1.0),
    ("wrist.L", -17.0, -3.0, 12.0),
    ("upperarm01.R", 0.0, 2.1, 0.0),
    ("lowerarm01.R", 0.0, -2.4, 0.0),
    ("wrist.R", -22.0, -10.0, -3.0),
)
# Lateral and forward movement of each ankle (m), yaw, shoe pitch and
# toe pitch (degrees). Vertical displacement comes from the skinned soles.
FEET = (
    ((-0.034, -0.015, -15.0, 0.0, 0.0), (-0.039, -0.040, 9.0, 0.0, 0.0)),
    ((0.0, -0.059, -11.0, -1.0, -1.0), (-0.002, -0.024, 1.0, 43.0, 16.0)),
)


def turn(world, parents, index, delta):
    """Pivot a whole limb at its current joint, using USD row matrices."""
    active = np.zeros(len(world), dtype=bool)
    active[index] = True
    for child in range(index + 1, len(world)):
        active[child] = active[parents[child]]
    pivot = world[index, 3, :3]
    world[active, 3, :3] = (world[active, 3, :3] - pivot) @ delta.T + pivot
    world[active, :3, :3] = world[active, :3, :3] @ delta.T


# Supplement the elbows at the marks, then pronate around the radius.
# Angles are in degrees. The thumb closes towards the base of the index.
HANDS = (
    ((-0.5, 0.1, -34.5, -1.6, 6.0, 8.0, 19.0), (-1.2, -3.2, 25.0, 0.0, 0.0, 2.0, 17.0)),
    ((-5.0, -0.8, -12.0, 1.5, 1.5, -9.5, 17.5), (-1.2, -4.1, 39.0, -2.0, -10.0, -10.0, 16.0)),
)


def palms(world, parents, names, side_view, amount):
    from .muse_motion import axis_angle

    if not amount:
        return

    for side, angles in zip((".R", ".L"), HANDS[int(side_view)], strict=True):
        slope, reach, roll, pitch, yaw, bend, thumb = np.array(angles) * amount

        def at(name, side=side):
            return world[names.index(name + side), 3, :3]

        def direct(name, delta, side=side):
            turn(world, parents, names.index(name + side), delta)

        direct("lowerarm01", rotation(0, -slope, reach))
        direct("lowerarm02", axis_angle(at("wrist") - at("lowerarm02"), roll))
        direct("wrist", rotation(yaw, 0, bend) @ rotation(0, -pitch))
        v = at("finger1-3") - at("finger1-1")
        aim = at("finger2-1") - at("wrist")
        direct("finger1-1", axis_angle(np.cross(v, aim), thumb))


CERVICAL = (("neck01", 0.10), ("neck02", 0.145), ("neck03", 0.235), ("head", 0.52))


# Yaw, pitch and roll fitted to the stand and knot from the eye line.
COLLAR_BIAS = {"front": (-1.9, -3.65, 3.0), "turn": (2.95, 8.55, -4.95)}


def for_view(view, adjustments):
    """A portrait uses the bearing of the sitting, the wide shot the stride."""
    return {"bearing": float(view in ("front", "turn"))} | (adjustments or {})


def head_bearing(world, bind, names, parents, side_view, amount):
    """Fit the angle between sternum and eye line, keeping the walk below the neck."""
    from types import SimpleNamespace

    from . import sitting
    from .muse_motion import axis_angle

    mark = SimpleNamespace(**sitting.alignment(side_view))
    framing = sitting.head(mark)[0]
    # The standing collar slopes away on a different bias to the bust.
    bias = COLLAR_BIAS["turn" if side_view else "front"]
    shirt = rotation(*bias) @ sitting.costume(mark)[0]
    # The close lens follows the eyes. In its frame the spine should read
    # as the pinned shirt. Solve one rotation in character space, then
    # distribute its arc over the four neck joints without stretching.
    skin = np.linalg.inv(bind) @ world
    chest = skin[names.index("spine01"), :3, :3]
    head = skin[names.index("head"), :3, :3]
    delta = chest.T @ shirt.T @ framing @ head
    axis = np.array([delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0], delta[1, 0] - delta[0, 1]])
    angle = np.degrees(np.arctan2(np.linalg.norm(axis), np.trace(delta) - 1.0))
    for name, share in CERVICAL:
        turn(world, parents, names.index(name), axis_angle(axis, angle * amount * share))


def arrange(world, bind, names, parents, soles, side_view, p):
    from . import mannequin
    from .muse_motion import solve_leg

    def direct(name, r):
        turn(world, parents, names.index(name), r)

    for name, *angles in WALK if side_view else FRONT:
        direct(name, rotation(*(np.asarray(angles) * p.arms)))
    palms(world, parents, names, side_view, p.hands * p.arms)
    look = np.array([2.0, 4.2, -2.6] if side_view else [1.0, 1.0, 1.0])
    for name, part in CERVICAL:
        direct(name, rotation(*(look * p.tilt * part)))
    bearing = p.tilt * p.bearing
    if bearing:
        head_bearing(world, bind, names, parents, side_view, bearing)
    if not p.feet:
        return
    # Settle the hips before placing the boots. The long leg needs just
    # enough flexion to pass through heel strike without straightening.
    world[:, 3, 1] -= 0.005 if side_view else 0.004
    rest_inverse = np.linalg.inv(bind)
    for side, mark in zip("RL", FEET[int(side_view)], strict=True):
        x, z, yaw, pitch, toe = mark

        def aim(name, angle, yaw=yaw):
            i = names.index(name)
            direct(name, rotation(yaw, -angle) @ bind[i, :3, :3].T @ world[i, :3, :3])

        aim("foot." + side, pitch)
        for digit in range(1, 6):
            aim(f"toe{digit}-1.{side}", toe)
        skin = rest_inverse @ world
        boot = mannequin.deform(*soles[side], skin[:, :3, :3].transpose(0, 2, 1), skin[:, 3, :3])
        shift = np.array([x, -boot[:, 1].min(), z])
        solve_leg(names, side, world[:, 3, :3], world[:, :3, :3].transpose(0, 2, 1), shift)


def shoe_points(actor, cache):
    from pxr import Usd

    shapes = {
        p.GetName(): p for p in Usd.PrimRange(actor) if p.GetName().startswith(("Outsole", "StackedHeel"))
    }
    soles = {}
    for side in "RL":
        parts = []
        for label in ("Outsole", "StackedHeel"):
            mesh = shapes[label + side]
            points = np.asarray(mesh.GetAttribute("points").Get())
            idx, weight = cache.GetSkinningQuery(mesh).ComputeVaryingJointInfluences(len(points))
            parts.append(
                (
                    points,
                    np.asarray(idx).reshape(len(points), -1),
                    np.asarray(weight).reshape(len(points), -1),
                )
            )
        soles[side] = tuple(np.concatenate(items) for items in zip(*parts, strict=True))
    return soles


def pose(stage, actor, t, side_view, p):
    from pxr import Usd, UsdSkel, Vt

    from . import muse_performance

    rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
    query = cache.GetSkelQuery(rig)
    world = np.array(query.ComputeJointSkelTransforms(t))
    paths = rig.GetJointsAttr().Get()
    parents = np.asarray(UsdSkel.Topology(paths).GetParentIndices())
    names = list(rig.GetJointNamesAttr().Get())
    bind = np.asarray(rig.GetBindTransformsAttr().Get())
    values = query.GetAnimQuery().ComputeBlendShapeWeights(t)
    if list(query.GetAnimQuery().GetBlendShapeOrder()) != list(muse_performance.CHANNELS):
        raise ValueError("Unexpected character expression set")
    if p.tilt:
        # In the standing pose the gaze meets the lens. Let it pass the
        # camera on the turn, with both pupils following the same mark.
        values = np.array(values)
        gaze = (-21.0, 1.86) if side_view else (-0.69, 1.66)
        up = muse_performance.expression(0.0, 0.0, *gaze)
        for channel in muse_performance.AIM:
            k = muse_performance.CHANNELS.index(channel)
            values[k] += p.tilt * (up[k] - values[k])
    arrange(world, bind, names, parents, shoe_points(actor, cache) if p.feet else {}, side_view, p)
    local = world.copy()
    local[1:] = world[1:] @ np.linalg.inv(world[parents[1:]])
    shot = UsdSkel.Animation.Define(stage, actor.GetPath().AppendChild("Fitting"))
    shot.CreateJointsAttr(paths)
    if not shot.SetTransforms(Vt.Matrix4dArray.FromNumpy(local)):
        raise ValueError("Could not hold the walk")
    shot.CreateBlendShapesAttr(muse_performance.CHANNELS)
    weights = muse_performance.drape(np.asarray(values)[:-2], names, world[:, 3, :3])
    shot.CreateBlendShapeWeightsAttr(Vt.FloatArray.FromNumpy(weights))
    muse_performance.tint_driver(stage, actor.GetPath())(weights)
    UsdSkel.BindingAPI.Apply(rig.GetPrim()).CreateAnimationSourceRel().SetTargets([shot.GetPath()])
    return world[0, 3, :3] * [1.0, 0.0, 1.0]


def marks(stage, p):
    from pxr import Gf, UsdGeom

    for path, t, style, angle, x, z in [
        (STILL, 1.0, "Loose", 0.0, -0.34, 0.0),
        (STRIDE, 61.0, "Fedora", p.turn, p.gap - 0.34, -0.086),
    ]:
        actor = stage.GetPrimAtPath(path)
        variants = actor.GetVariantSets()
        for key, value in (
            ("detail", "Hero" if p.hero else "Stage"),
            ("styling", style),
            ("motion", "Promenade"),
        ):
            if not variants.SetSelection(key, value):
                raise ValueError(f"Cannot set {key} to {value} on {path}")
        root = pose(stage, actor, t, path == STRIDE, p)
        m = np.eye(4)
        m[:3, :3] = rotation(angle).T
        m[3, :3] = np.array([x + 0.001 * p.offset, 0.0, z]) - root @ m[:3, :3]
        UsdGeom.Xformable(actor).AddTransformOp().Set(Gf.Matrix4d(m.tolist()))


def dye(name, rgb, u, v):
    # Use the pattern coordinates of each cut, so the grain follows
    # the creases through both poses. Mix the colours in linear light.
    if name.startswith("Waistcoat"):
        a = u * 12.0
        b = v * 82.0
        chevron = np.cos(2.0 * np.pi * (b + 1.76 * np.abs((a % 1.0) - 0.5)))
        grain = (0.5 + 0.5 * chevron) ** 2.0
        edge = np.clip((u - 0.005) * 56.0, 0.0, 1.0)
        return (
            rgb * (0.54 + 0.74 * grain)[:, None] * (0.58 + 0.42 * edge[:, None])
            + np.array([0.038, 0.023, 0.011]) * grain[:, None]
        )
    if name.startswith("WeltLip"):
        return rgb * 0.22
    if name.startswith("WeltStitch"):
        return rgb * 1.87
    if name in ("WeltR", "WeltL"):
        opening = np.clip((v - 0.14) * 2.66, 0.0, 1.0)
        return rgb * (0.18 + opening * (0.48 + 0.43 * np.cos(2.0 * np.pi * (v + u * 6.0)) ** 2))[:, None]
    if name.startswith("Horn"):
        rim = np.exp(-(((v - 0.35) / 0.164) ** 2))
        return rgb * (0.26 + 2.32 * rim[:, None]) + np.array([0.044, 0.025, 0.006]) * rim[:, None]
    if name == "TailoredSerge":
        warp = 0.5 + 0.5 * np.cos(2.0 * np.pi * 48.0 * u)
        return rgb * (0.711 + 0.143 * warp**7 + 0.032 * np.cos(2.0 * np.pi * (u * 15.0 - v * 0.3)))[:, None]
    if name.startswith("LawnSleeve"):
        return rgb * 0.886
    return rgb


def relief(points, normals, indices, counts, passes, width):
    """Signed displacement from a smoothed copy of the garment or hand.

    Keep the actual silhouette and skinning untouched. Work on perimeter
    edges so that quad diagonals cannot imprint themselves on the folds.
    """
    ends = np.cumsum(counts) - 1
    other = np.roll(indices, -1)
    other[ends] = indices[ends + 1 - counts]
    a, b = np.r_[indices, other], np.r_[other, indices]
    mass = np.maximum(np.bincount(a, minlength=len(points)), 1)
    smooth = points
    for _ in range(passes):
        smooth = np.column_stack(
            [np.bincount(a, weights=col[b], minlength=len(points)) / mass for col in smooth.T]
        )
    return np.tanh(np.sum((points - smooth) * normals, axis=1) / width)


def pigment(mesh, contrast):
    from pxr import Vt

    def array(name):
        return np.asarray(mesh.GetAttribute(name).Get())

    name = mesh.GetName()
    rgb = array("primvars:displayColor")
    hand = name.endswith("Hand")
    if not hand:
        u, v = array("primvars:st").T
        base = dye(name, rgb, u, v)
    if hand or name.startswith("LawnSleeve") or name == "TailoredSerge":
        passes, width = (9, 0.000128) if hand else (6, 0.00068)
        t = relief(
            array("points").astype(float),
            array("normals"),
            array("faceVertexIndices"),
            array("faceVertexCounts"),
            passes,
            width,
        )
        if hand:
            # Keep the light on the back of a finger and deepen the web.
            base = rgb * (0.832 + 0.181 * t - 0.122 * np.maximum(-t, 0.0))[:, None]
        else:
            strength = 0.117 if name == "TailoredSerge" else 0.058
            base = base * (0.986 + strength * t[:, None])
    color = rgb + contrast * (base - rgb)
    return Vt.Vec3fArray.FromNumpy(color.astype("f4"))


def wardrobe(stage, p):
    """Dress both references from the same cut in a single editable layer."""
    if not p.contrast:
        return
    pieces = ["TailoredSerge", "LeftHand", "RightHand", *(f"Horn{i}" for i in range(4))]
    for pair in ("Waistcoat", "Welt", "WeltLip", "WeltStitch", "LawnSleeve"):
        pieces.extend([pair + "L", pair + "R"])
    for name in pieces:
        first, second = (stage.GetPrimAtPath(f"{path}/Wardrobe/{name}") for path in (STILL, STRIDE))
        values = pigment(first, p.contrast)
        for cut in (first, second):
            cut.GetAttribute("primvars:displayColor").Set(values)


def sweep(stage):
    from .stage import Drawing, surface

    # Paper descends from the back wall and rolls under the shoes without a seam.
    arc = np.linspace(0.0, np.pi / 2, 63)
    a = np.concatenate(
        [np.linspace(2.0, -0.62, 191, endpoint=False), -0.62 - 0.57 * np.sin(arc), np.full(171, -1.19)]
    )
    b = np.concatenate([np.zeros(191), 0.57 * (1.0 - np.cos(arc)), np.linspace(0.59, 3.8, 171)])
    z, x = np.meshgrid(a, np.linspace(-3.0, 3.0, 261), indexing="ij")
    y = np.broadcast_to(b[:, None], z.shape)
    pos = np.stack([x, y, z], -1)
    u = y - z
    feel = 1.0 + 0.036 * noise(x * 4.0, u * 3.0, 9) + 0.019 * noise(x * 19.0, u * 18.0, 91)
    surface(stage, "Ochre", roughness=0.975, specular=0.07)
    Drawing(stage, "/World/Studio").grid("Sweep", pos, "Ochre", tint("ab9582") * feel[..., None])


def light_room(stage, p):
    from .stage import light, skylight

    skylight(stage, (0.893, 0.923, 1.0), 0.138 * p.fill)
    for name, position, aim, radius, strength, color in (
        ("Window", (-2.45, 2.88, 1.95), (0.0, 1.09, 0.0), 0.844, 11.8 * p.key, (1.0, 0.907, 0.751)),
        ("Canvas", (1.93, 2.34, 2.27), (0.0, 1.17, 0.0), 0.96, 3.75 * p.fill, (1.0, 0.944, 0.92)),
        (
            "Sunlight",
            (-1.64, 2.234, -1.107),
            (-0.15, 1.255, 0.0),
            0.242,
            326.0 * p.edge,
            (1.0, 0.636, 0.289),
        ),
        ("Felt", (0.33, 2.09, 1.25), (0.15, 1.67, 0.0), 0.308, 9.12 * p.fill, (1.0, 0.791, 0.554)),
    ):
        light(stage, name, position, aim, radius, strength, color)


def sitting_lights(stage, p, view):
    """Place the window, catchlight and bounce cards in the measured frame."""
    from types import SimpleNamespace

    from pxr import Gf, UsdGeom

    from . import portrait_lamps, sitting

    camera = UsdGeom.Camera.Get(stage, CAMERAS[view])
    scale = camera.GetFocusDistanceAttr().Get() * 1000.0 / np.linalg.norm(sitting.ORIGIN - sitting.AIM)
    registered = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(*(sitting.ORIGIN * 0.001)), Gf.Vec3d(*(sitting.AIM * 0.001)), Gf.Vec3d(*-sitting.VIEW[1])
    )
    frame = registered * Gf.Matrix4d().SetScale(float(scale)) * camera.ComputeLocalToWorldTransform(1.0)
    support = UsdGeom.Xform.Define(stage, "/Lights")
    support.AddTransformOp().Set(frame)
    turn = view == "turn"
    values = sitting.lamps(turn)
    for name in values:
        if name == "key":
            values[name] *= p.key / VALUES["key"]
        elif name in ("rim", "rake"):
            values[name] *= p.edge / VALUES["edge"]
        else:
            values[name] *= p.fill / VALUES["fill"]
    portrait_lamps.portrait_lights(stage, SimpleNamespace(fedora=turn, **values))
    # The long collar stands further out than in the bust. Reflect a
    # little light back under the chin without lifting the eyes.
    from pxr import UsdLux

    from .stage import light

    if turn:
        position, target = (0.016, -0.167, 0.18), (0.01, -0.113, -0.053)
        radius, power, cone = 0.029, 8.41, 11.67
    else:
        position, target = (0.076, -0.161, 0.218), (0.005, -0.171, -0.047)
        radius, power, cone = 0.057, 7.05, 15.6
    card = light(
        stage, "Collar", position, target, radius, power * p.fill / VALUES["fill"], (1.0, 0.927, 0.846)
    )
    card.CreateSpecularAttr(0.142)
    local = UsdLux.ShapingAPI.Apply(card.GetPrim())
    local.CreateShapingConeAngleAttr(cone)
    local.CreateShapingConeSoftnessAttr(0.66)


def front_lights(stage, p):
    sitting_lights(stage, p, "front")


def turn_lights(stage, p):
    sitting_lights(stage, p, "turn")


def composition(p):
    # Without the studio mark, the lead Oxford extends past the right
    # edge. Reserve the difference at the long side of the gate by moving
    # the camera back and right, keeping the same lens and left border.
    extra = 0.0 if p.feet else 0.078
    aim = np.array([extra * 0.5, p.height, 0.0])
    direction = rotation(0.0, p.pitch)[:, 2]
    lens = 24.0 * p.distance / p.width
    distance = p.distance * (1.0 + extra / p.width)
    return aim + distance * direction, aim, lens, distance


def close_lens(head, p, turn):
    """Carry a calibrated sitting into the moving skull, keeping the pose.

    Input is the row-vector skinning matrix followed by the rig transform.
    Points in sitting space are mm. The dressing room is in metres.
    """
    from types import SimpleNamespace

    from . import muse_fit, sitting

    pose = SimpleNamespace(**sitting.alignment(turn))
    rotation, shift = sitting.head(pose)

    def world(mark):
        local = (mark - shift) @ rotation
        worn = muse_balance.head(muse_fit.EYE_LINE + local * (0.001 * muse_fit.HEAD_SCALE), p)
        return worn @ head[:3, :3] + head[3, :3]

    eye, aim = world(sitting.ORIGIN), world(sitting.AIM)
    # The surveyed image has +Y down. USD LookAt needs +Y up.
    up = -sitting.VIEW[1] @ rotation @ head[:3, :3]
    return eye, aim, up, pose.lens


def photograph(stage, p):
    from pxr import Usd, UsdSkel

    from . import sitting
    from .stage import camera

    eye, aim, lens, distance = composition(p)
    camera(stage, "Portrait", eye, aim, lens, 24.0, 2 / 3, distance, 0.0)
    for subject, view in ((STILL, "front"), (STRIDE, "turn")):
        actor = stage.GetPrimAtPath(subject)
        rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
        index = list(rig.GetJointNamesAttr().Get()).index("head")
        joint = cache.GetSkelQuery(rig).ComputeSkinningTransforms(1.0)[index]
        head = np.asarray(joint) @ np.asarray(rig.ComputeLocalToWorldTransform(1.0))
        eye, aim, up, lens = close_lens(head, p, subject == STRIDE)
        camera(
            stage,
            CAMERAS[view].split("/")[-1],
            eye,
            aim,
            lens,
            sitting.SENSOR,
            sitting.WIDTH / sitting.HEIGHT,
            np.linalg.norm(eye - aim),
            up=up,
        )


def print_height(width, view):
    if view == "full":
        if width < 2 or width % 2:
            raise ValueError("A 2:3 print needs an even positive width")
        return width * 3 // 2
    if view not in CAMERAS or width < 3 or width % 3:
        raise ValueError("A 3:4 close-up needs a positive width divisible by three")
    return width * 4 // 3


def tools(panel):
    import hou

    from . import live

    read = hou.ButtonParmTemplate("survey", "Measure in camera")
    read.setHelp("Measure the posed head and outfit on the study grid at the current lens.")
    read.setScriptCallback(
        live.local_imports()
        + """
camera=kwargs["node"].parent().node("Portrait").stage()
report=import_module(package + ".fitting_plate").readout(camera)
if hou.isUIAvailable():
    hou.ui.displayMessage(report,title="Fittings")
else:
    print(report,flush=True)
"""
    )
    copy = hou.ButtonParmTemplate("copy_fit", "Copy character fit")
    copy.setHelp("Copy --fit options for the avatar command. Studio marks, camera and lighting stay here.")
    copy.setScriptCallback(
        f"""import hou
panel=kwargs["node"]
values=[]
for key in {list(muse_balance.DEFAULTS)!r}:
    parm=panel.parm(key)
    if parm.isTimeDependent():
        raise hou.Error("Only static fit controls can be copied")
    values.append(key+"="+format(parm.eval(),".8g"))
command="--fit "+" ".join(values)
if hou.isUIAvailable():
    hou.ui.copyTextToClipboard(command)
    hou.ui.setStatusMessage("Copied the character fit for the avatar command")
else:
    print(command,flush=True)
"""
    )
    group = panel.parmTemplateGroup()
    for button in (read, copy):
        button.setScriptCallbackLanguage(hou.scriptLanguage.Python)
        group.appendToFolder(group.findFolder(("Proportions",)), button)
    panel.setParmTemplateGroup(group)


def graph(folder, width, samples, hero=True, cpu=False, adjustments=None, view="full"):
    from . import live, solaris

    net = live.begin(folder / "Fittings.hiplc")
    node = None
    for path in (STILL, STRIDE):
        source = net.createNode("reference", path.split("/")[-1])
        source.setParms({"filepath1": "$HIP/Cast/Rebel-Muse.usda", "primpath1": path})
        if node is not None:
            source.setInput(0, node)
        node = source
    panel = live.controls(net, "Direction", dict(VALUES, hero=hero), DIALS)
    tools(panel)
    panel.setInput(0, node)
    panel.setParms(adjustments or {})
    node = live.layer(
        panel,
        "Poses",
        "marks",
        "hero feet arms hands tilt bearing turn gap offset",
        "Direction",
        "fittings",
    )
    node = live.layer(
        node, "Proportions", "studio", " ".join(muse_balance.DEFAULTS), "Direction", "muse_balance"
    )
    node = live.layer(node, "Cloth", "wardrobe", "contrast", "Direction", "fittings")
    node = live.layer(
        node,
        "Portrait",
        "photograph",
        "pitch distance height width feet headsize rise",
        "Direction",
        "fittings",
    )
    node = live.layer(node, "Hair_strokes", view, module="muse_ink")
    if view == "full":
        node = live.layer(node, "Roll", "sweep", "", "Direction", "fittings")
    lamps = {"full": "light_room", "front": "front_lights", "turn": "turn_lights"}
    node = live.layer(node, "Window", lamps[view], "key edge fill", "Direction", "fittings")
    node = solaris.settings(
        node, CAMERAS[view], "$HIP/Exposure.exr", width, print_height(width, view), samples, bristles=True
    )
    if cpu:
        node.setName("Karma_CPU")
        node.setParms({"engine": "cpu", "denoiser": "oidn", "denoise_cpu_only": 1})
    net.layoutChildren()
    return node
