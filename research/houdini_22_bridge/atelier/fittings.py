# SPDX-License-Identifier: MIT
"""A pair of fittings on the same sweep. Both models use the filmed USD."""

from __future__ import annotations

import numpy as np

from .forms import noise, rotation, tint

CAMERA = "/Cameras/Portrait"
STILL = "/World/Cast/Standing"
STRIDE = "/World/Cast/Walking"
VALUES = {
    "hero": True,
    "feet": True,
    "arms": 1.0,
    "tilt": 1.0,
    "turn": 70.5,
    "gap": 0.585,
    "key": 1.0,
    "edge": 1.0,
    "fill": 1.0,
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
            ("tilt", "Head turn", 0.0, 1.0),
            ("turn", "Walking angle", 45.0, 89.0),
            ("gap", "Distance between marks", 0.48, 0.85),
        ],
    ),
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


def arrange(world, bind, names, parents, soles, side_view, p):
    from . import mannequin
    from .muse_motion import solve_leg

    def direct(name, r):
        turn(world, parents, names.index(name), r)

    for name, *angles in WALK if side_view else FRONT:
        direct(name, rotation(*(np.asarray(angles) * p.arms)))
    look = np.array([-6.0, -1.0, 1.0] if side_view else [1.0, 1.0, 1.0])
    for name, part in (("neck01", 0.10), ("neck02", 0.145), ("neck03", 0.235), ("head", 0.52)):
        direct(name, rotation(*(look * p.tilt * part)))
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
        m[3, :3] = np.array([x, 0.0, z]) - root @ m[:3, :3]
        UsdGeom.Xformable(actor).AddTransformOp().Set(Gf.Matrix4d(m.tolist()))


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
    Drawing(stage, "/World/Studio").grid("Sweep", pos, "Ochre", tint("b99b86") * feel[..., None])


def light_room(stage, p):
    from .stage import light, skylight

    skylight(stage, (0.893, 0.923, 1.0), 0.138 * p.fill)
    for name, position, aim, radius, strength, color in (
        ("Window", (-2.15, 2.76, 2.09), (0.0, 1.09, 0.0), 0.96, 7.85 * p.key, (1.0, 0.916, 0.798)),
        ("Canvas", (1.93, 2.34, 2.27), (0.0, 1.17, 0.0), 0.96, 3.75 * p.fill, (1.0, 0.944, 0.92)),
        ("Sunlight", (-1.32, 2.535, -1.057), (0.12, 1.01, 0.0), 0.273, 218.0 * p.edge, (1.0, 0.608, 0.245)),
        ("Felt", (0.33, 2.09, 1.25), (0.15, 1.67, 0.0), 0.28, 6.73 * p.fill, (1.0, 0.791, 0.554)),
    ):
        light(stage, name, position, aim, radius, strength, color)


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


def photograph(stage, p):
    from .stage import camera

    eye, aim, lens, distance = composition(p)
    camera(stage, "Portrait", eye, aim, lens, 24.0, 2 / 3, distance, 0.0)


def graph(folder, width, samples, hero=True, cpu=False):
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
    panel.setInput(0, node)
    node = panel
    for name, action, keys in [
        ("Poses", "marks", "hero feet arms tilt turn gap"),
        ("Roll", "sweep", ""),
        ("Window", "light_room", "key edge fill"),
        ("Portrait", "photograph", "pitch distance height width feet"),
    ]:
        node = live.layer(node, name, action, keys, "Direction", "fittings")
    node = solaris.settings(
        node, CAMERA, "$HIP/Exposure.exr", width, width * 3 // 2, samples, bristles=True
    )
    if cpu:
        node.setName("Karma_CPU")
        node.setParms({"engine": "cpu", "denoiser": "oidn", "denoise_cpu_only": 1})
    net.layoutChildren()
    return node
