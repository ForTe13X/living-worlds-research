# SPDX-License-Identifier: MIT
"""glTF 2.0 bridge for the Muse. Read the *composed* USD, including animation.

No Houdini state is needed after publication. Every skinned surface keeps
the same joints and morph order as its source. Linear BasisCurves become
fine three-sided strands. The browser and the independent glTF file both
use this bridge.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from . import muse_skin, muse_swatches
from .forms import quad_grid, unit
from .mannequin import smooth

_COMPONENTS = {"u1": 5121, "<u2": 5123, "<u4": 5125, "<f4": 5126}
_TYPES = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}


class Scene:
    def __init__(self, *, pose_at_open=False, skin_size=2048):
        self.skin_size = skin_size
        self.skin_gain = None
        self.skin_baker = None
        self.pose_at_open = pose_at_open
        self.blob = bytearray()
        self.doc = {
            "asset": {"version": "2.0", "generator": "Living Worlds / Muse / UsdSkel"},
            "scene": 0,
            "scenes": [{"name": "Rebel Muse", "nodes": []}],
            "nodes": [],
            "meshes": [],
            "accessors": [],
            "bufferViews": [],
            "materials": [],
            "skins": [],
            "animations": [{"name": "Promenade", "samplers": [], "channels": []}],
        }
        self.materials = {}
        self.weights = {}
        self.hero = None

    def add(self, key, value):
        array = self.doc[key]
        i = len(array)
        array.append(value)
        return i

    def view(self, array, target=None):
        self.blob.extend(bytes(-len(self.blob) % 4))
        item = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": array.nbytes}
        if target:
            item["target"] = target
        self.blob.extend(array.tobytes())
        return self.add("bufferViews", item)

    def accessor(self, data, fmt="<f4", *, limit=False, target=None, normalize=False):
        a = np.ascontiguousarray(data, dtype=fmt)
        if a.ndim not in (1, 2) or not len(a) or (a.dtype.kind == "f" and not np.isfinite(a).all()):
            raise ValueError("Expected a finite, nonempty glTF array")
        typ = _TYPES[a.shape[1] if a.ndim == 2 else 1]
        value = {
            "componentType": _COMPONENTS[fmt],
            "type": typ,
            "count": len(a),
            "bufferView": self.view(a, target),
        }
        if normalize:
            value["normalized"] = True
        if limit:
            value["min"] = np.atleast_1d(a.min(axis=0)).tolist()
            value["max"] = np.atleast_1d(a.max(axis=0)).tolist()
        return self.add("accessors", value)

    def channel(self, node, path, times, values, *, reuse=None):
        anim = self.doc["animations"][-1]
        if self.pose_at_open and path in ("translation", "rotation"):
            self.doc["nodes"][node][path] = values[0].tolist()
        if reuse is None:
            sampler = len(anim["samplers"])
            anim["samplers"].append(
                {"interpolation": "LINEAR", "input": times, "output": self.accessor(values)}
            )
        else:
            sampler = reuse
        anim["channels"].append({"sampler": sampler, "target": {"node": node, "path": path}})
        return sampler

    def root(self, index):
        self.doc["scenes"][0]["nodes"].append(index)

    def material(self, prim, texture=None):
        from pxr import UsdShade

        path = prim.GetRelationship("material:binding").GetTargets()[0]
        name = path.name
        if texture is not None and name != "PrintedSilk":
            name += "_" + prim.GetName()
        # The same guide name can have a different shape and pigment under
        # a hat. Deduplicate identical charts across players and keep each
        # costume's paint when both styles are embedded in one viewer.
        key = name, texture
        if key not in self.materials:
            src = UsdShade.Shader.Get(prim.GetStage(), path.AppendChild("surface"))
            if not src:
                raise ValueError(f"Missing paint for {prim.GetPath()}")
            mat = {
                "name": name,
                "doubleSided": True,
                "pbrMetallicRoughness": {
                    "roughnessFactor": src.GetInput("specular_roughness").Get(),
                    "metallicFactor": src.GetInput("base_metalness").Get(),
                },
            }

            def extension(key, data):
                used = self.doc.setdefault("extensionsUsed", [])
                if key not in used:
                    used.append(key)
                mat.setdefault("extensions", {})[key] = data

            nap = src.GetInput("fuzz_weight")
            if nap and nap.Get():
                colour = src.GetInput("fuzz_color").Get()
                extension(
                    "KHR_materials_sheen",
                    {
                        "sheenColorFactor": [float(t) * nap.Get() for t in colour],
                        "sheenRoughnessFactor": src.GetInput("fuzz_roughness").Get(),
                    },
                )
            if path.name == "CrownGlass":
                # Keep the eyes legible on readers without refraction.
                mat["alphaMode"] = "BLEND"
                mat["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 1.0, 1.0, 0.048]
            if path.name in ("Chestnut", "ChestnutComb"):
                extension("KHR_materials_specular", {"specularFactor": 0.26})
                mat["pbrMetallicRoughness"]["roughnessFactor"] = 0.705
            if texture is not None:
                self.doc.setdefault("images", [])
                self.doc.setdefault("textures", [])
                self.doc["samplers"] = [
                    {"wrapS": 33071, "wrapT": 33071, "magFilter": 9729, "minFilter": 9987}
                ]

                def map_to(label, data):
                    source = self.add(
                        "images",
                        {
                            "name": label,
                            "mimeType": "image/png",
                            "bufferView": self.view(np.frombuffer(data, dtype="u1")),
                        },
                    )
                    return {"index": self.add("textures", {"source": source, "sampler": 0})}

                pbr = mat["pbrMetallicRoughness"]
                if isinstance(texture, muse_skin.Maps):
                    # The green channel is linear roughness. Give the dry
                    # regions headroom above the damp nose and lip.
                    pbr["roughnessFactor"] = 0.612
                    pbr["metallicRoughnessTexture"] = map_to(name + "_Film", texture.finish)
                    mat["normalTexture"] = map_to(name + "_Pores", texture.normal)
                    texture = texture.pigment
                pbr["baseColorTexture"] = map_to(name, texture)
            self.materials[key] = self.add("materials", mat)
        return self.materials[key]

    def write(self, path):
        self.blob.extend(bytes(-len(self.blob) % 4))
        self.doc["buffers"] = [{"byteLength": len(self.blob)}]
        header = json.dumps(self.doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 4)
        with Path(path).open("wb") as f:
            f.write(
                struct.pack("<4sIII4s", b"glTF", 2, len(header) + len(self.blob) + 28, len(header), b"JSON")
            )
            f.write(header)
            f.write(struct.pack("<I4s", len(self.blob), b"BIN\0"))
            f.write(self.blob)


def inverse_bind(transforms):
    """Preserve exact homogeneous entries, independent of the LAPACK build."""
    world = np.asarray(transforms, dtype=np.float64)
    if world.shape[1:] != (4, 4) or not np.allclose(world[:, :, 3], (0, 0, 0, 1), rtol=0, atol=1.0e-10):
        raise ValueError("Expected affine bind transforms in USD row-vector order")
    # A general 4x4 factorization can leave tiny nonzero perspective
    # terms. glTF requires these three elements to be exactly zero.
    result = np.zeros_like(world)
    result[:, :3, :3] = np.linalg.inv(world[:, :3, :3])
    result[:, 3:4, :3] = -world[:, 3:4, :3] @ result[:, :3, :3]
    result[:, 3, 3] = 1.0
    return result


def rig(
    scene,
    stage,
    *,
    actor="/Muse",
    player="Player",
    frames=None,
    namespace="",
    mirror_z=False,
    offset=None,
    loop=False,
):
    from pxr import UsdSkel

    skeleton = UsdSkel.Skeleton.Get(stage, actor + "/Rig")
    labels = list(skeleton.GetJointNamesAttr().Get())
    order = list(skeleton.GetJointsAttr().Get())
    t, q, scale = UsdSkel.DecomposeTransforms(skeleton.GetRestTransformsAttr().Get())
    if np.max(abs(np.asarray(scale) - 1.0)) > 0.0005:
        raise ValueError("Unexpected joint scale")
    t, q = np.asarray(t), np.asarray(q)
    if mirror_z:
        # Reflect vectors in Z. A quaternion's imaginary part is axial.
        t = t * [1, 1, -1]
        q = q * [-1, -1, 1, 1]
    bones = []
    for i, token in enumerate(order):
        path, _, name = token.rpartition("/")
        item = {
            "name": namespace + name,
            "translation": t[i].tolist(),
            "rotation": unit(q[i]).tolist(),
            "extras": {"sourceJoint": namespace + labels[i]},
        }
        joint = scene.add("nodes", item)
        if path:
            parent = scene.doc["nodes"][bones[order.index(path)]]
            parent.setdefault("children", []).append(joint)
        else:
            scene.root(joint)
        bones.append(joint)
    # Gf uses row-vector matrices. The flattened row-major storage is
    # already the required column-major transpose.
    matrices = inverse_bind(skeleton.GetBindTransformsAttr().Get())
    if mirror_z:
        matrices[:, 2, :] *= -1
        matrices[:, :, 2] *= -1
    scene.add(
        "skins",
        {
            "name": namespace + "Anny104",
            "skeleton": bones[0],
            "joints": bones,
            "inverseBindMatrices": scene.accessor(matrices.reshape(len(bones), 16)),
        },
    )
    source = UsdSkel.Animation.Get(stage, actor + "/" + player)
    return performance(
        scene, source, order, bones, np.asarray(t), frames, mirror_z=mirror_z, offset=offset, loop=loop
    )


def sample_clock(times, frames, fps, loop):
    """Keep the shutter samples inside a closed loop, or hold a take's last pose."""
    if loop:
        if not frames or 1.0 not in times or 1.0 + frames not in times:
            raise ValueError("A loop needs its first and matching return keys")
        clock = [t for t in times if 1.0 <= t <= 1.0 + frames]
        return clock, (np.asarray(clock) - 1.0) / fps
    end = times[-1] + 1.0 if frames is None else times[0] + frames
    if not times[-1] < end:
        raise ValueError("Animation extends beyond the shot")
    return [*times, times[-1]], (np.r_[times, end] - times[0]) / fps


def performance(scene, source, order, bones, rest, frames, *, mirror_z=False, offset=None, loop=False):
    """Sample another action on an existing skin, including shutter and root travel."""
    scene.weights.clear()
    stage = source.GetPrim().GetStage()
    if list(source.GetJointsAttr().Get()) != order:
        raise ValueError("Clip and skeleton use different joint orders")
    tr, ro = source.GetTranslationsAttr(), source.GetRotationsAttr()
    times = ro.GetTimeSamples()
    # The walking clip begins at centre shutter. A photographed insert
    # includes the lead-in to exposure one, down to the shutter fraction.
    clock, seconds = sample_clock(times, frames, stage.GetTimeCodesPerSecond(), loop)
    scene.time = scene.accessor(seconds, limit=True)

    def sampled(attr):
        values = np.array([np.asarray(attr.Get(t)) for t in clock])
        if loop and not np.allclose(values[0], values[-1], rtol=0, atol=1e-6):
            raise ValueError(f"Unclosed performance at {attr.GetPath()}")
        return values

    positions = sampled(tr)
    if offset is not None:
        positions[:, 0] += offset
    rotations = unit(sampled(ro))
    if mirror_z:
        positions[..., 2] *= -1
        rotations[..., :2] *= -1
    signs = (rotations[1:] * rotations[:-1]).sum(axis=2) < 0.0
    rotations[1:] *= np.cumprod(np.where(signs, -1.0, 1.0), axis=0)[..., None]
    for i, k in enumerate(bones):
        if np.max(abs(positions[:, i] - rest[i])) > 2.0e-6:
            scene.channel(k, "translation", scene.time, positions[:, i])
        scene.channel(k, "rotation", scene.time, rotations[:, i])
    scene.channels = list(source.GetBlendShapesAttr().Get() or [])
    if scene.channels:
        scene.curves = sampled(source.GetBlendShapeWeightsAttr())
    return clock if loop else times


def triangles(quads):
    if quads.shape[1] == 3:
        return quads
    if quads.shape[1] != 4:
        raise ValueError("Only triangles and quads can be transferred")
    return quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def strand_mesh(prim, points, *, sampling=None, seed=None):
    counts = np.asarray(prim.GetAttribute("curveVertexCounts").Get())
    if len(np.unique(counts)) != 1 or counts[0] < 2:
        raise ValueError(prim.GetPath())
    length = int(counts[0])
    grid = np.arange(len(points)).reshape(len(counts), length)
    if sampling is None:
        # Retain the silhouette and the fine pencil marks at the mouth,
        # eyes and brows. Reduce subpixel interior strokes in the bob.
        skip = 2 if prim.GetName() in {"Brushwork", "Filaments", "DryTip"} else 1
        step = 2 if length > 19 else 1
    else:
        skip, step = sampling
    grid = grid[::skip]
    if step > 1:
        grid = grid[:, np.unique(np.r_[np.arange(0, length, step), length - 1])]
    q = points[grid]
    t = unit(np.gradient(q, axis=1))
    direction = np.eye(3)[np.argmin(abs(t[:, 0]), axis=1)] if seed is None else seed
    u = np.empty_like(t)
    for j in range(grid.shape[1]):
        axis = t[:, j]
        n = unit(direction - axis * (direction * axis).sum(axis=1, keepdims=True))
        bad = (n * n).sum(axis=1) < 0.5
        if bad.any():
            n[bad] = unit(np.cross(axis[bad], np.eye(3)[np.argmin(abs(axis[bad]), axis=1)]))
        direction = u[:, j] = n
    v = unit(np.cross(t, u))
    a = np.linspace(0, np.pi * 2, 3, endpoint=False)[None, None, :, None]
    normals = u[:, :, None] * np.cos(a) + v[:, :, None] * np.sin(a)
    widths = np.asarray(prim.GetAttribute("widths").Get())
    w = np.broadcast_to(widths, (len(points),))[grid]
    pos = q[:, :, None] + normals * w[:, :, None, None] * 0.5
    cols = np.repeat(grid.ravel(), 3)
    faces = quad_grid((grid.shape[1], 3), True)[None] + np.arange(len(grid))[:, None, None] * (
        grid.shape[1] * 3
    )
    return pos.reshape(-1, 3), normals.reshape(-1, 3), faces.reshape(-1, 4), cols


def chart(prim, positions):
    n = np.asarray(prim.GetAttribute("faceVertexCounts").Get())
    if n.min() != n.max():
        raise ValueError(prim.GetPath())
    faces = np.asarray(prim.GetAttribute("faceVertexIndices").Get()).reshape(-1, int(n[0]))
    normals = np.asarray(prim.GetAttribute("normals").Get())
    indices = np.arange(len(positions))
    name = prim.GetName()
    # Keep every row of the inner lip. Across the philtrum the distance
    # between the lining and the face can be under a millimetre. Coarse
    # chords cross the skin there and at both corners of the closed mouth.
    # Decimate only the separate dental and ear charts.
    if "Tooth" in name or name.endswith(("Ear", "Gingiva", "Buccal", "Tongue")):
        stride = int(faces[0].max() - 1)
        if stride > 9 and len(positions) % stride == 0:
            rows = len(positions) // stride
            wrap = len(faces) == (rows - 1) * stride
            ref = quad_grid((rows, stride), wrap)
            if np.array_equal(faces, ref) or np.array_equal(faces, ref[:, ::-1]):
                flip = bool(faces[0, 0] != 0)
                step = 3 if rows >= 70 and stride >= 70 else 2
                jj = np.unique(np.r_[np.arange(0, rows, step), rows - 1])
                kk = np.arange(0, stride, step)
                if not wrap:
                    kk = np.unique(np.r_[kk, stride - 1])
                indices = indices.reshape(rows, stride)[np.ix_(jj, kk)].ravel()
                faces = quad_grid((len(jj), len(kk)), wrap)
                if flip:
                    faces = faces[:, ::-1]
    return positions[indices], normals[indices], faces, indices


def tints(prim, index, base, textured, *, skin_gain=None):
    """Keep moving cheek and cornea paint on ordinary glTF colour targets."""
    from .muse_performance import GAZE, TINTS

    name = prim.GetName()
    eye = muse_swatches.painted_eye(prim)
    if not eye and (name != "Mask" or not all(prim.HasAttribute("primvars:" + k + "Paint") for k in TINTS)):
        return None
    keys = GAZE if eye else TINTS

    if eye:
        colors = muse_swatches.eye_layers(prim)[:, index]
        if textured:
            # The high-detail texture carries the common iris fibres.
            colors = colors / np.maximum(colors.max(axis=0), 1e-6)
        neutral, *paint = np.clip(colors, 0.0, 1.0)
    else:
        neutral = np.full_like(base, 1 / muse_swatches.TINT_ROOM) if textured else np.clip(base, 0, 1)
        paint = [np.asarray(prim.GetAttribute("primvars:" + k + "Paint").Get())[index] for k in keys]
        if textured:
            # A little reflected light bounds the ratio at the mouth corners.
            bounce = 0.043 if skin_gain is None else 0.043 * np.asarray(skin_gain)
            paint = [neutral * (value + bounce) / (base + bounce) for value in paint]
        flecks = prim.GetAttribute("primvars:complexion")
        if flecks:
            # The MaterialX multiplier belongs on both moving colours.
            # Keep the same 8K maps and their original UV border.
            stain = np.asarray(flecks.Get())[index]
            neutral = np.clip(neutral * stain, 0.0, 1.0)
            paint = [value * stain for value in paint]
    return neutral, {
        key: np.clip(pigment, 0, 1) - neutral for key, pigment in zip(keys, paint, strict=True)
    }


def tint_morphs(scene, prim, index, base, textured, inside=None):
    interior = inside(prim, index, base) if inside else None
    source = (
        interior
        if interior is not None
        else tints(prim, index, base, textured, skin_gain=getattr(scene, "skin_gain", None))
    )
    if source is None:
        return None
    neutral, changes = source

    def color(a):
        return scene.accessor(a, target=34962)

    zero = None
    deltas = {}
    for key, pigment in changes.items():
        change = color(pigment)
        # The mirror has a separate channel for each eye. Both closed
        # smiles inherit the colour of the corresponding open smile.
        name = prim.GetName()
        alias = (
            "Blink" + ("Half" if key == "HalfSmile" else "Smile")
            if key in ("Smile", "HalfSmile")
            else name + key
        )
        deltas[key] = deltas[alias] = change
    if interior is None:
        zero = color(np.zeros_like(neutral))
    else:
        from pxr import UsdSkel

        names = UsdSkel.BindingAPI(prim).GetBlendShapesAttr().Get()
        if not names:
            zero = scene.accessor(np.zeros_like(neutral), limit=True, target=34962)
        elif any(k not in deltas for k in names):
            zero = color(np.zeros_like(neutral))
    return color(neutral), zero, deltas


def surface(scene, prim, prefix="", *, namespace="", mirror_z=False, retained=None, inside=None):
    from pxr import UsdGeom, UsdSkel

    original = np.asarray(prim.GetAttribute("points").Get(), dtype=float)
    line = prim.IsA(UsdGeom.BasisCurves)
    p, n, faces, index = (strand_mesh if line else chart)(prim, original)
    texture = uv = None
    cloth = prim.GetName() == "TailoredSerge" and prim.HasAttribute("primvars:st")
    if cloth or prim.HasAttribute("primvars:silkST"):
        from . import muse_silk

        convert = muse_swatches.serge if cloth else muse_silk.exchange
        index, faces, uv, texture = convert(prim, index, faces)
        p = original[index]
        n = np.asarray(prim.GetAttribute("normals").Get())[index]
    elif not line and scene.hero is not None:
        tex = muse_swatches.chart(
            prim,
            scene.hero.GetPrimAtPath(prim.GetPath()),
            skin_size=scene.skin_size,
            skin_gain=scene.skin_gain,
            skin_baker=scene.skin_baker,
        )
        if tex is not None:
            grid, texture = tex
            if retained is not None:
                # Keep selected meridians from the source surface, including
                # their original UVs on the full-resolution skin atlas.
                index, faces, y, x = retained
                grid = grid[y][:, np.r_[x, grid.shape[1] - 1]]
                seam, faces, uv = muse_swatches.seam(grid, np.arange(len(index)), faces)
                index = index[seam]
            else:
                index, faces, uv = muse_swatches.seam(grid, index, faces)
            if retained is not None or len(index) > len(p):
                p = original[index]
                n = np.asarray(prim.GetAttribute("normals").Get())[index]
    complexion = prim.GetName() == "Mask" and texture is not None
    if retained is not None and not complexion:
        raise ValueError("Face sampling requires the original textured mask")
    if complexion:
        authored = np.asarray(prim.GetAttribute("normals").Get())
        neutral = muse_swatches.soft_normals(prim, authored)
        n = neutral[index]
    poly = triangles(faces)
    if mirror_z:
        p = p * [1, 1, -1]
        n = n * [1, 1, -1]
        poly = poly[:, ::-1]
    bad = np.linalg.norm(n, axis=1) < 0.01
    if bad.any():
        n[bad] = smooth(p, poly)[bad]
    n = unit(n)
    n[np.linalg.norm(n, axis=1) < 0.9] = [0.0, 0.0, 1.0]
    color = np.broadcast_to(np.asarray(prim.GetAttribute("primvars:displayColor").Get()), original.shape)[
        index
    ]
    if cloth:
        color = color * 1.38
    rgb = np.rint(np.column_stack((np.clip(color, 0.0, 1.0), np.ones(len(color)))) * 65535)
    skin = UsdSkel.BindingAPI(prim)
    ji = skin.GetJointIndicesPrimvar()
    jw = skin.GetJointWeightsPrimvar()
    groups = ji.GetElementSize()
    if groups == 1:
        joints = np.zeros((len(p), 4), dtype=np.uint8)
        joints[:, 0] = int(ji.Get()[0])
        weights = np.zeros((len(p), 4))
        weights[:, 0] = 1.0
    elif groups == 4:
        joints = np.asarray(ji.Get()).reshape(-1, 4)[index]
        weights = np.asarray(jw.Get()).reshape(-1, 4)[index]
    else:
        raise ValueError(f"Unsupported joint count {groups}")
    attrs = {
        "POSITION": scene.accessor(p, limit=True, target=34962),
        "NORMAL": scene.accessor(n, target=34962),
        "JOINTS_0": scene.accessor(joints, "u1", target=34962),
        "WEIGHTS_0": scene.accessor(weights, target=34962),
    }
    dermis = isinstance(texture, muse_skin.Maps)
    if dermis:
        columns = grid.shape[1] - 1

        def along(q, m):
            # Reuse the same tangent on both copies of the back seam.
            count = grid.shape[0] * columns
            t = muse_skin.tangent(q[:count], m[:count], columns)
            return np.concatenate((t, t[::columns]))

        tangents = along(p, n)
        sign = np.full(len(p), -1.0 if mirror_z else 1.0)
        attrs["TANGENT"] = scene.accessor(np.column_stack([tangents, sign]), target=34962)
    pigments = tint_morphs(scene, prim, index, color, texture is not None, inside)
    if pigments:
        attrs["COLOR_0"] = pigments[0]
    elif texture is None or cloth:
        attrs["COLOR_0"] = scene.accessor(rgb, "<u2", normalize=True, target=34962)
    if texture is not None:
        attrs["TEXCOORD_0"] = scene.accessor(uv, target=34962)
    item = {
        "attributes": attrs,
        "mode": 4,
        "material": scene.material(prim, texture),
        "indices": scene.accessor(poly.ravel(), "<u2" if len(p) < 65535 else "<u4", target=34963),
    }
    key = namespace + prefix + prim.GetName()
    mesh = {"name": key, "primitives": [item]}
    names = tuple(skin.GetBlendShapesAttr().Get() or [])
    if names:
        targets = item["targets"] = []
        for path in skin.GetBlendShapeTargetsRel().GetTargets():
            shape = UsdSkel.BlendShape.Get(prim.GetStage(), path)
            subset = shape.GetPointIndicesAttr().Get()

            def transfer(field, subset=subset, *, normal=False):
                values = np.asarray(field.Get())
                if subset is not None:
                    expanded = np.zeros_like(original)
                    expanded[np.asarray(subset)] = values
                    values = expanded
                if normal and complexion:
                    values = muse_swatches.soft_normals(prim, authored + values) - neutral
                rows = values[index]
                if mirror_z:
                    rows[:, 2] *= -1
                return rows

            shift = transfer(shape.GetOffsetsAttr())
            target = {"POSITION": scene.accessor(shift, limit=True, target=34962)}
            offset = shape.GetNormalOffsetsAttr()
            if not line and offset.HasAuthoredValue():
                turn = transfer(offset, normal=True)
                target["NORMAL"] = scene.accessor(turn, target=34962)
                if dermis:
                    dt = along(p + shift, unit(n + turn)) - tangents
                    target["TANGENT"] = scene.accessor(dt, target=34962)
            if pigments:
                _, zero, changes = pigments
                target["COLOR_0"] = changes.get(names[len(targets)], zero)
            targets.append(target)
        mesh["extras"] = {"targetNames": list(names)}
        mesh["weights"] = [0.0] * len(names)
    elif pigments:
        # The maxillary teeth have fixed positions. Explicit zero position
        # samples also support viewers that gate colour on geometric morphs.
        _, zero, changes = pigments
        names = tuple(changes)
        item["targets"] = [{"POSITION": zero, "COLOR_0": changes[key]} for key in names]
        mesh["extras"] = {"targetNames": list(names)}
        mesh["weights"] = [0.0] * len(names)
    instance(scene, mesh, str(prim.GetPath()), alternative=bool(prefix))
    return mesh


def instance(scene, mesh, source, *, alternative=False, shared=None, namespace=""):
    """Bind a surface to the current skin and that skin's animation."""
    key = namespace + mesh["name"]
    node = scene.add(
        "nodes",
        {
            "name": key,
            "mesh": scene.add("meshes", mesh) if shared is None else shared,
            "skin": len(scene.doc["skins"]) - 1,
            "extras": {"sourcePath": source, "alternative": alternative},
        },
    )
    scene.root(node)
    if names := tuple(mesh.get("extras", {}).get("targetNames", ())):
        idx = [scene.channels.index(k) for k in names]
        curve = scene.curves[:, idx].ravel()
        if scene.pose_at_open:
            scene.doc["nodes"][node]["weights"] = curve[: len(names)].tolist()
        scene.weights[names] = scene.channel(
            node, "weights", scene.time, curve, reuse=scene.weights.get(names)
        )


def tie_choices(scene, stage):
    """Carry only the changed silk into the viewer, sharing its active skeleton."""
    switches = stage.GetDefaultPrim().GetVariantSets()
    if switches.GetVariantSelection("tieFit") != "Fitted":
        return
    original = list(scene.doc["nodes"])
    for loose, style in enumerate(("Fedora", "Loose")):
        for source in (stage, scene.hero if scene.hero is not stage else None):
            if source:
                available = source.GetDefaultPrim().GetVariantSets()
                available.SetSelection("styling", style)
                available.SetSelection("tieFit", "Raised")
        for node in original:
            info = node.get("extras", {})
            path = info.get("sourcePath", "")
            if info.get("alternative") != bool(loose) or not path.startswith(
                ("/Muse/Necktie/", "/Muse/Wardrobe/SilkBand", "/Muse/Wardrobe/FourInHand")
            ):
                continue
            info["tieFit"] = "Fitted"
            surface(scene, stage.GetPrimAtPath(path), "Loose_" if loose else "", namespace="Raised_")
            scene.doc["nodes"][-1]["extras"]["tieFit"] = "Raised"


def walker(
    source, style, level, *, viewer=False, skin_size=2048, inside=None, skin_gain=None, skin_baker=None
):
    """Build the skinned walk once. An ensemble may append its other actions before writing."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(Path(source).as_posix())
    stage.SetEditTarget(stage.GetSessionLayer())
    switches = stage.GetDefaultPrim().GetVariantSets()
    if "performance" in switches.GetNames():
        switches.SetSelection("performance", "Promenade")
    for key, value in (("detail", level), ("motion", "Promenade"), ("styling", style)):
        if value not in switches.GetVariantSet(key).GetVariantNames() or not switches.SetSelection(
            key, value
        ):
            raise ValueError(f"Missing variant {key}={value}")
    scene = Scene(skin_size=skin_size)
    scene.skin_baker = skin_baker
    if skin_gain is not None:
        gain = np.asarray(skin_gain, dtype=float)
        if gain.shape != (3,) or not np.isfinite(gain).all() or (gain <= 0).any():
            raise ValueError("Expected three positive skin gains")
        if (gain != 1).any():
            scene.skin_gain = tuple(gain)
    if level == "Hero":
        scene.hero = stage
    elif "Hero" in switches.GetVariantSet("detail").GetVariantNames():
        scene.hero = Usd.Stage.Open(Path(source).as_posix())
        scene.hero.SetEditTarget(scene.hero.GetSessionLayer())
        if "performance" in switches.GetNames():
            scene.hero.GetDefaultPrim().GetVariantSets().SetSelection("performance", "Promenade")
        scene.hero.GetDefaultPrim().GetVariantSets().SetSelection("detail", "Hero")
        scene.hero.GetDefaultPrim().GetVariantSets().SetSelection("styling", style)
    rig(scene, stage)
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.BasisCurves):
            surface(scene, prim, inside=inside)
    if viewer:
        # For the single-file viewer only. Both looks share a skeleton
        # and one action. Standalone GLBs keep one visible look each.
        if style != "Fedora":
            raise ValueError("The viewer starts in the fedora")
        switches.SetSelection("styling", "Loose")
        if scene.hero:
            scene.hero.GetDefaultPrim().GetVariantSets().SetSelection("styling", "Loose")
        for group in ("Hair", "Necktie"):
            for prim in stage.GetPrimAtPath("/Muse/" + group).GetChildren():
                surface(scene, prim, "Loose_")
        tie_choices(scene, stage)
    return scene


def export(source, path, style="Fedora", level="Stage", *, viewer=False, skin_size=2048):
    scene = walker(source, style, level, viewer=viewer, skin_size=skin_size)
    scene.write(path)
    return {
        "file": Path(path).name,
        "size": Path(path).stat().st_size,
        "meshes": len(scene.doc["meshes"]),
        "joints": len(scene.doc["skins"][0]["joints"]),
        "style": style,
        "level": level,
        "skin_size": skin_size,
    }
