# SPDX-License-Identifier: MIT
"""Fit the Solaris dental cast to the park performer's own jaw targets."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def rigid(source, target):
    """Least-squares rotation and translation. Never shear the crowns."""
    a, b = source.mean(0), target.mean(0)
    u, _, vh = np.linalg.svd((source - a).T @ (target - b))
    r = vh.T @ u.T
    if np.linalg.det(r) < 0:
        vh[-1] *= -1
        r = vh.T @ u.T
    x = np.eye(4)
    x[:3, :3] = r
    x[:3, 3] = b - r @ a
    return x


def dental_shells():
    """Signed tooth index counts from the midline, zero denotes gum."""
    from research.houdini_22_bridge.atelier import dentition as cast

    e = SimpleNamespace(**{**cast.BIND, "midline": 0.45, "smile": 0.0, "hinge": 4.2})
    for lower in (False, True):
        for side in (-1, 1):
            for n in range(7):
                p, h, f, v = cast.tooth(48, e, lower, n, side)
                verts, tri = cast.closed_shell(p, lower != (side < 0))
                dye = cast.cap(cast.pigment(h, f, v, lower, n, side))
                yield lower, side * (n + 1), verts, tri, dye
        gm, color = cast.gum(e, lower)
        gm = gm[::2, ::4, :]
        if lower:
            # The floor of this mouth is shallower under the posterior
            # teeth. Shorten the gum skirt toward its cervical margin.
            rear = cast.fade(1.15, 4.5, abs(np.linspace(-7.0, 7.0, gm.shape[1])))[None, :]
            margin = gm[0:1, :, 1]
            gm[..., 1] = margin + 2.14 * rear + (gm[..., 1] - margin) * (0.425 - 0.267 * rear)
        f = cast.quad_grid(gm.shape[:2], False)
        if lower:
            f = f[:, ::-1]
        yield (
            lower,
            0,
            gm.reshape(-1, 3),
            np.vstack([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]),
            color[::2, ::4, :].reshape(-1, 3),
        )


def register(point):
    """Transform the portrait cast to the CC0 head rest frame, still in mm."""
    x_scale, depth, z, scale = 1.05, 111.8, 1600.4, 1.068
    return np.column_stack((x_scale * point[:, 0], -depth - scale * point[:, 2], z + 0.988 * point[:, 1]))


def dental_arch(lower, shells):
    """One indexed, rigid assembly. Retain tooth IDs for inspection."""
    verts, faces, tags, colors = [], [], [], []
    start = 0
    for low, n, p, tri, dye in shells:
        if low != lower:
            continue
        verts.append(register(p) * 0.001)
        faces.append(start + tri)
        start += len(p)
        tags.append(np.full(len(tri), n, dtype="i"))
        # Retain the natural translucency gradient but undo the strong baked
        # amber falloff in the portrait. Here Cycles supplies the oral shadow.
        if n:
            dye = np.array([0.353, 0.341, 0.323]) + np.minimum(dye, 0.99) * np.array([0.385, 0.339, 0.326])
        else:
            dye = np.array([0.106, 0.028, 0.022]) + np.minimum(dye, 0.75) * np.array([0.479, 0.450, 0.538])
        colors.append(np.column_stack((dye, np.ones(len(dye)))))
    return np.vstack(verts), np.vstack(faces), np.hstack(tags), np.vstack(colors).astype("f")


def _tooth_material(create, gum=False):
    mat, nt, bsdf = create("Mat_Gingiva" if gum else "Mat_Dentine")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "oral_pigment"
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.297 if gum else 0.215
    bsdf.inputs["Coat Weight"].default_value = 0.18 if gum else 0.105
    bsdf.inputs["Coat Roughness"].default_value = 0.148 if gum else 0.092
    bsdf.inputs["Subsurface Weight"].default_value = 0.224 if gum else 0.129
    bsdf.inputs["Subsurface Scale"].default_value = 0.0016 if gum else 0.0011
    return mat


def _object(rig, lower, mesh_data, materials):
    import bpy

    name = "Arch_Mandible" if lower else "Arch_Maxilla"
    data = bpy.data.meshes.new(name)
    xyz, tri, tags, colors = mesh_data
    data.from_pydata(xyz.tolist(), [], tri.tolist())
    data.attributes.new("crown", "INT", "FACE").data.foreach_set("value", tags)
    data.attributes.new("oral_pigment", "FLOAT_COLOR", "POINT").data.foreach_set("color", colors.ravel())
    for mat in materials:
        data.materials.append(mat)
    data.polygons.foreach_set("material_index", (tags == 0).astype(np.int32))
    data.polygons.foreach_set("use_smooth", np.ones(len(tri), dtype=bool))
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = rig
    return obj


class DentalCast:
    """Rigid enamel solved from the character's own morph correspondences.

    The two old ribbons supply a motion signal only. A mask removes them
    before subdivision. The jaw joint adds its rotation about the condyle
    after fitting the shape key motion in the jaw rest frame.
    """

    def __init__(self, rig, eyes, create):
        self.rig = rig
        verts = eyes.data.vertices
        cid = eyes.vertex_groups["Jaw"].index
        lower = [v.index for v in verts if any(g.group == cid and g.weight > 0.5 for g in v.groups)]
        globes = [v.index for v in verts if v.co.z > 1.575]
        if len(lower) < 3 or not globes or set(lower).intersection(globes):
            raise ValueError("Missing CC0 jaw/eye separation")
        mask = eyes.vertex_groups.new(name="Globes")
        mask.add(globes, 1.0, "REPLACE")
        eyes.modifiers.new("Omit old oral strips", "MASK").vertex_group = mask.name
        sk = eyes.data.shape_keys.key_blocks

        def coords(key):
            return np.array([key.data[i].co for i in lower])

        self.rest = coords(sk[0])
        self.deltas = [(sk[k], coords(sk[k]) - self.rest) for k in ("jawOpen", "mouthFunnel")]
        shells = list(dental_shells())
        materials = (_tooth_material(create), _tooth_material(create, True))
        self.upper = _object(rig, False, dental_arch(False, shells), materials)
        self.lower = _object(rig, True, dental_arch(True, shells), materials)

    def update(self):
        from mathutils import Matrix

        def bind(name):
            b = self.rig.pose.bones[name]
            return b.matrix @ b.bone.matrix_local.inverted()

        self.upper.matrix_basis = bind("Head")
        target = self.rest + sum(key.value * delta for key, delta in self.deltas)
        self.lower.matrix_basis = bind("Jaw") @ Matrix(rigid(self.rest, target).tolist())

    def overlaps(self, cavity, body_tree, dg):
        """BVHTree.FromObject is local. Bring both arches into body space."""
        from mathutils.bvhtree import BVHTree

        def in_body(obj):
            ev = obj.evaluated_get(dg)
            ev.data.calc_loop_triangles()
            v, f = ev.data.vertices, ev.data.loop_triangles
            matrix = np.array(self.rig.matrix_world.inverted() @ ev.matrix_world)
            points = np.empty(3 * len(v), "f")
            v.foreach_get("co", points)
            pts = points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
            tri = np.empty(3 * len(f), "i")
            f.foreach_get("vertices", tri)
            return BVHTree.FromPolygons(pts.tolist(), tri.reshape(-1, 3).tolist(), all_triangles=True)

        top, bottom = in_body(self.upper), in_body(self.lower)
        cavity_tree = in_body(cavity)
        return {
            "dental_body_overlaps": len(top.overlap(body_tree)) + len(bottom.overlap(body_tree)),
            "dental_arch_overlaps": len(top.overlap(bottom)),
            "dental_cavity_overlaps": len(top.overlap(cavity_tree)) + len(bottom.overlap(cavity_tree)),
        }
