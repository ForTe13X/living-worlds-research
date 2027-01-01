# SPDX-License-Identifier: MIT
"""Optical frames fitted to the orbit, bridge and upper ear in bind space."""

from __future__ import annotations

import numpy as np

from .forms import TAU, fade, noise, quad_grid, unit, v3


def bezel(phase, wire):
    """Rims, in mm. Distribute samples by polar angle even at the corners."""
    x, y = np.cos(phase), np.sin(phase)
    k = 4.06 if wire else 2.14
    r = (abs(x) ** k + abs(y) ** k) ** (-1 / k)
    return (24.3 if wire else 23.8) * x * r, (15.8 if wire else 21.9) * y * r


def frame(x, y):
    """Both rims wrap around the temples, tipped slightly down at the cheeks."""
    return v3(x, y, 21.3 - 0.00345 * x**2 + 0.096 * y)


def bridge(eyes, wire):
    """One continuous bridge with both ends recessed in the rims."""
    ends = eyes.copy()
    ends[:, 0] -= np.sign(eyes[:, 0]) * (24.3 if wire else 23.8)
    ends[:, 1] += 4.2
    x, y = np.linspace(*ends, 42).T
    lift = 1.0 - np.linspace(-1.0, 1.0, len(x)) ** 2
    return frame(x, y + lift * (2.9 if wire else 4.1)) + v3(0.0, 0.0, 1.2 * lift)


def bead(q, rx, ry=None, *, loop=False, steps=12):
    """Sweep an oval section, carrying its polished face along the tangent."""
    if ry is None:
        ry = rx
    t = unit(np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0) if loop else np.gradient(q, axis=0))
    seed = np.eye(3)[np.argmin(np.max(abs(t), axis=0))]
    front = unit(np.cross(t, seed))
    outward = np.cross(front, t)
    a = np.arange(steps)[None, :, None] * TAU / steps
    v = outward[:, None, :] * np.cos(a)
    w = front[:, None, :] * np.sin(a)
    rx, ry = (np.broadcast_to(val, (len(q),))[:, None, None] for val in (rx, ry))
    return q[:, None, :] + rx * v + ry * w, unit(v / rx + w / ry)


def horn(grid, side):
    """Amber and umber inclusions continue around the polished edges."""
    x, y, z = np.moveaxis(grid, -1, 0)
    d = noise(x * 0.29 + y * 0.56, y * 0.25 + z * 0.41, side + 38) + 0.33 * noise(
        y * 0.99 - x * 0.65, x * 0.58 + z, 0.2
    )
    honey = np.clip((d + 0.24) * 1.2, 0.0, 1.0) ** 2.5
    return v3(0.028 + 0.21 * honey, 0.012 + 0.062 * honey, 0.006 + 0.010 * honey)


def optics(actor):
    """A single thin optical surface. Preview hosts use a faint, clear wash."""
    from pxr import Sdf, UsdShade

    stage = actor.GetStage()
    path = actor.GetChild("Looks").GetPath().AppendChild("CrownGlass")
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path.AppendChild("surface"))
    shader.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
    types = Sdf.ValueTypeNames
    for key, value in (
        ("base_metalness", 0.0),
        ("transmission_weight", 1.0),
        ("specular_weight", 0.84),
        ("specular_ior", 1.38),
        ("specular_roughness", 0.068),
    ):
        shader.CreateInput(key, types.Float).Set(value)
    shader.CreateInput("geometry_thin_walled", types.Bool).Set(True)
    shader.CreateOutput("out", types.Token)
    material.CreateSurfaceOutput("mtlx").ConnectToSource(shader.ConnectableAPI(), "out")
    preview = UsdShade.Shader.Define(stage, path.AppendChild("Preview"))
    preview.CreateIdAttr("UsdPreviewSurface")
    preview.CreateInput("opacity", types.Float).Set(0.052)
    preview.CreateInput("roughness", types.Float).Set(0.09)
    preview.CreateOutput("surface", types.Token)
    material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")
    return material


def blank(rim, cx, cy):
    """Carry the curvature of the frame right out to the inner bevel."""
    from .forms import gradient_normals

    r = np.linspace(0.0001, 0.992, 16)[:, None, None]
    points = (1.0 - r) * frame(cx, cy) + r * rim[None]
    points[..., 2] += (1.0 - r[..., 0] ** 2) * 1.08
    return points, -gradient_normals(points, True)


def temple(tip, ear, mask, side, wire):
    """Run the temple over the actual ear, then hook the end round the skull."""
    top = ear[np.argmax(ear[:, 1])]
    t = np.linspace(0.0, 1.0, 88)
    seat = top[1] + (1.075 if wire else 1.61)
    z = tip[2] + (top[2] - 21.0 - tip[2]) * t
    behind = np.maximum(0, top[2] - z)
    before = np.maximum(0, z - top[2]) / (tip[2] - top[2])
    y = seat + (tip[1] - seat) * before**1.28 - 0.042 * behind**2
    # At this height the back of the head can be several mm narrower
    # on the side where the ear is set farther back.
    d2 = (mask[:, 1] - y[-1]) ** 2 + (mask[:, 2] - z[-1]) ** 2
    tail = np.max(mask[:, 0] * side - 0.111 * d2) + (1.79 if wire else 2.59)
    rise = 1.0 - before
    x0 = abs(tip[0])
    seat_x = side * top[0] - 0.71
    x = (
        x0
        + (seat_x - x0) * (1.0 - before**2)
        + 2.45 * np.sin(np.pi * rise)
        + 0.47 * np.sin(2 * np.pi * rise)
    )
    x += (tail - seat_x) * fade(3.0, 23.0, behind)
    x += (0.86 if wire else 1.14) * fade(5.0, 14.0, behind) * fade(22.0, 16.0, behind)
    return t, v3(side * x, y, z)


def fit(actor, style, pivot, scale):
    """Build one removable assembly. All pieces are rigid on the head joint."""
    from pxr import UsdGeom, UsdShade

    from . import muse_binding
    from .stage import _integers, _vec, bind

    stage = actor.GetStage()
    root = actor.GetPath().AppendChild("Spectacles")
    UsdGeom.Xform.Define(stage, root)
    skin = actor.GetChild("Face")
    wire = style == "thin_metal_rect"
    gold = np.array([0.36, 0.196, 0.058])
    brass = "Brass"
    surface = brass if wire else "Garnet"
    joint = skin.GetChild("Mask").GetAttribute("primvars:skel:jointIndices").Get()[0]

    def survey(name):
        p = np.asarray(skin.GetChild(name).GetAttribute("points").Get())
        return (p - pivot) * 1000.0 / scale

    glass = optics(actor)

    def surface_mesh(tag, points, normals, f, c, mat):
        obj = UsdGeom.Mesh.Define(stage, root.AppendChild(tag))
        obj.CreateSubdivisionSchemeAttr("none")
        obj.CreateFaceVertexCountsAttr(_integers(np.full(len(f), 4)))
        obj.CreateFaceVertexIndicesAttr(_integers(f))
        p = points.reshape(-1, 3) * (0.001 * scale) + pivot
        obj.CreatePointsAttr(_vec(p))
        obj.CreateExtentAttr(_vec([p.min(0), p.max(0)]))
        obj.CreateNormalsAttr(_vec(normals))
        obj.SetNormalsInterpolation("vertex")
        obj.CreateDisplayColorPrimvar("constant" if c.ndim == 1 else "vertex").Set(_vec(c))
        bind(obj.GetPrim(), mat)
        muse_binding.skin(obj.GetPrim(), joint)

    def piece(tag, q, rx, ry=None, material=brass, *, loop=False, side=0):
        points, normals = bead(q, rx, ry, loop=loop)
        shape = points.shape[:2]
        f = quad_grid((shape[0] + int(loop), shape[1]), True) % np.prod(shape)
        c = gold if material == brass else horn(points, side)
        if tag.endswith("Pad"):
            c = np.array([0.38, 0.224, 0.121])
        mat = UsdShade.Material(actor.GetChild("Looks").GetChild(material))
        surface_mesh(tag, points, normals, f, c, mat)

    sides = ((-1, "Left"), (1, "Right"))
    eyes = []
    for side, name in sides:
        eye = survey(name + "Eye")
        cx, cy = (eye.min(0)[:2] + eye.max(0)[:2]) / 2
        cx = side * np.clip(abs(cx) + 1.8, 31.65, 36.8)
        cy -= 2.0
        eyes.append([cx, cy])
        a = np.linspace(0, TAU, 160, endpoint=False)
        x, y = bezel(a, wire)
        rim = frame(cx + x, cy + y + 0.046 * x * side)
        piece(
            name + "Rim",
            rim,
            0.62 if wire else 1.57,
            0.74 if wire else 1.74 + 0.56 * np.sin(a),
            surface,
            loop=True,
            side=side,
        )
        lens, normals = blank(rim, cx, cy)
        surface_mesh(
            name + "Lens",
            lens,
            normals,
            quad_grid(lens.shape[:2], True)[:, ::-1],
            np.array([0.92, 0.966, 1.0]),
            glass,
        )
        hinge = frame(cx + side * (24.0 if wire else 23.3), cy + 5.9)
        tip = hinge + np.array([7.2 * side, 1.45, -0.84])
        piece(
            name + "Wing",
            np.linspace(hinge - [side, 0, 0], tip, 14),
            1.05 if wire else 2.46,
            1.8,
            surface,
            side=side,
        )
        for j in range(2):
            stud = hinge + np.array([(2.3 + 2.58 * j) * side, 0.67 + 0.53 * j, 1.54])
            piece(
                name + "Pin" + str(j),
                np.linspace(stud - [0, 0, 0.51], stud + [0, 0, 0.36], 8),
                np.array([0.17, 0.49, 0.58, 0.56, 0.53, 0.48, 0.35, 0.01]),
            )
        t, neck = temple(tip, survey(name + "Ear"), survey("Mask"), side, wire)
        piece(
            name + "Arm",
            neck,
            (0.87 if wire else 1.67) + 0.55 * t**3,
            1.11 if wire else 1.64,
            surface,
            side=side,
        )
        # Fit a small saddle above each moving nostril, behind the rim.
        pad = frame(cx - side * (24.3 if wire else 23.8), cy - 3.65)
        q = survey("Mask")
        x0 = side * 8.3
        local = q[(np.abs(q[:, 0] - x0) < 1.8) & (np.abs(q[:, 1] + 9.0) < 1.2)]
        if len(local) == 0:
            near = ((q[:, 0] - x0) ** 2 + (q[:, 1] + 9.0) ** 2) + 1.0e4 * (q[:, 2] < -15.0)
            local = q[np.argsort(near)[:5]]
        end = np.array([x0, -9.0, np.max(local[:, 2]) + 1.15])
        piece(name + "PadArm", np.linspace(pad, end, 20), 0.57)
        piece(
            name + "Pad",
            np.linspace(end - [1.2 * side, -3.0, -1.45], end + [1.2 * side, -3.0, -1.45], 26),
            0.14 + 1.03 * np.sin(np.linspace(0, np.pi, 26)) ** 0.53,
            material="Garnet",
        )
    piece("Bridge", bridge(np.asarray(eyes), wire), 0.92 if wire else 1.88, 1.09 if wire else 1.72, surface)
