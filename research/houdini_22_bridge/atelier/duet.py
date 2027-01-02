# SPDX-License-Identifier: MIT
"""Package the two clocks of Le miroir on one portable stage."""

from __future__ import annotations

import numpy as np

from . import looking_glass as glass
from . import muse_gltf, reflet, tabletop

ROLES = ("Visitor", "Answer")
PROPS = ("/World/Room/Books", "/World/Room/Frame")


def cues(controls):
    held = glass.CONTACT[1] + controls.get("lag", glass.DELAY) >= 76
    return (
        (9, "Look"),
        (33, "Reach"),
        (48, "Touch"),
        (76, "Hold" if held else "Retreat"),
        (86, "Turn"),
        (113, "Smile"),
    )


def reflected(scene, mesh, name):
    """Reuse paint, UVs and skin weights. Reflect vectors and winding.

    Use two right-handed rigs. An armature with a negative scale can flip
    bone directions on import, or leave the deformed mesh inside out.
    """

    def vectors(fields):
        result = fields.copy()
        for key in ("POSITION", "NORMAL"):
            if key not in fields:
                continue
            attr = scene.doc["accessors"][fields[key]]
            view = scene.doc["bufferViews"][attr["bufferView"]]
            rows = np.frombuffer(scene.blob, "<f4", 3 * attr["count"], offset=view["byteOffset"]).copy()
            rows = rows.reshape(-1, 3)
            rows[:, 2] *= -1
            result[key] = scene.accessor(rows, limit=key == "POSITION", target=34962)
        return result

    (original,) = mesh["primitives"]
    indices = scene.doc["accessors"][original["indices"]]
    view = scene.doc["bufferViews"][indices["bufferView"]]
    fmt = {5123: "<u2", 5125: "<u4"}[indices["componentType"]]
    faces = np.frombuffer(scene.blob, fmt, indices["count"], offset=view["byteOffset"])
    backwards = faces.reshape(-1, 3)[:, ::-1].copy()
    del faces
    new = scene.accessor(backwards.ravel(), fmt, target=34963)
    item = dict(original, indices=new, attributes=vectors(original["attributes"]))
    if "targets" in original:
        item["targets"] = [vectors(target) for target in original["targets"]]
    return dict(mesh, name=name, primitives=[item])


def wardrobe(prim):
    """Keep the filmed hand, matching fingernails and pose-space corrections."""
    name = prim.GetName()
    return name.startswith(("RightNail", "RightSignet", "CuffR", "CuffLapR", "SleeveStudR")) or name in {
        "RightHand",
        "FellR",
        "LawnSleeveR",
        *glass.EYE_KEYS,
    }


def proxy_actor(stage, component, actor, style):
    """Use the filmed rig with a lighter surface away from the hands and face."""
    from pxr import Usd, UsdSkel

    blocking = Usd.Stage.CreateInMemory()
    proxy = blocking.DefinePrim(actor)
    proxy.GetReferences().AddReference(component.as_posix())
    variants = proxy.GetVariantSets()
    for key, value in (("detail", "Stage"), ("styling", style), ("motion", "Promenade")):
        if not variants.SetSelection(key, value):
            raise ValueError(f"Missing {key}={value}")
    skel = UsdSkel.Skeleton.Get(stage, actor + "/Rig")
    local = UsdSkel.Skeleton.Get(blocking, actor + "/Rig")
    if list(skel.GetJointsAttr().Get()) != list(local.GetJointsAttr().Get()) or not np.array_equal(
        skel.GetBindTransformsAttr().Get(), local.GetBindTransformsAttr().Get()
    ):
        raise ValueError("Both levels must use the same bind pose")
    return blocking, proxy, skel


def mount(scene, skel, role, *, mirrored=False):
    """Carry the filmed placement on the armature, leaving skinned meshes at the root."""
    skeleton = scene.doc["skins"][-1]["skeleton"]
    placement = np.asarray(skel.ComputeLocalToWorldTransform(1))
    if np.linalg.det(placement) * (-1 if mirrored else 1) <= 0:
        raise ValueError("Unexpected actor orientation")
    if mirrored:
        # Row-vector convention. Geometry and local joint transforms
        # already include the change of basis, leaving a proper mount.
        placement = placement.copy()
        placement[2] *= -1
    node = scene.add("nodes", {"name": role, "matrix": placement.ravel().tolist(), "children": [skeleton]})
    roots = scene.doc["scenes"][0]["nodes"]
    roots[roots.index(skeleton)] = node


def export(stage, component, path):
    """Keep both poses on their original shutter samples, including the lead-in."""
    from pxr import Usd, UsdGeom

    scene = muse_gltf.Scene(pose_at_open=True)
    scene.doc["scenes"][0]["name"] = "Le miroir"
    clip = scene.doc["animations"][0]
    clip["name"] = "Touch"
    scene.hero = stage
    shared = {}
    times = None
    for i, (actor, role, style) in enumerate(zip(reflet.PLAYERS, ROLES, ("Fedora", "Loose"), strict=True)):
        # The published walk is never played. Its Stage variant supplies
        # the lighter topology for everything outside the contact area.
        _blocking, proxy, skel = proxy_actor(stage, component, actor, style)
        prefix = role + "_"
        stamps = muse_gltf.rig(
            scene,
            stage,
            actor=actor,
            player="Touch",
            frames=glass.FRAMES,
            namespace=prefix,
            mirror_z=bool(i),
        )
        if times is not None and stamps != times:
            raise ValueError("Both sides must share the shutter clock")
        times = stamps
        mount(scene, skel, role, mirrored=bool(i))
        for prim in Usd.PrimRange(proxy):
            if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.BasisCurves)):
                continue
            key = str(prim.GetPath())
            relative = key[len(actor) :]
            common = relative.startswith(("/Face/", "/Wardrobe/"))
            if common and i:
                mesh = reflected(scene, shared[relative], prefix + prim.GetName())
                muse_gltf.instance(scene, mesh, key)
                continue
            if wardrobe(prim):
                prim = stage.GetPrimAtPath(key)
            mesh = muse_gltf.surface(scene, prim, namespace=prefix, mirror_z=bool(i))
            if common:
                shared[relative] = mesh
    for prop in PROPS:
        tabletop.group(scene, stage, prop)
    clip["extras"] = {"fps": 24, "firstFrame": 1, "centreOffset": 1.0 - times[0]}
    scene.write(path)
    return clip["extras"]["centreOffset"]


def landmark(prim, query, skin, key):
    """Choose the surface vertex once, then keep its identity through motion."""
    from pxr import Vt

    from . import muse_fit

    points = prim.GetAttribute("points").Get()
    if key in glass.EYE_KEYS:
        side = glass.EYE_KEYS.index(key)
        centre = glass.EYES_LOCAL[side, :2] + [0.0, 0.0133 * muse_fit.HEAD_SCALE * glass.NEUTRAL]
        return int(np.argmin(np.linalg.norm(np.asarray(points)[:, :2] - centre, axis=1)))
    posed = Vt.Vec3fArray(points)
    tick = sum(glass.CONTACT) / 2
    if not skin.ComputeSkinnedPoints(query.ComputeSkinningTransforms(tick), posed, tick):
        raise ValueError(f"Unskinned {key}")
    return int(np.argmax(np.asarray(posed)[:, 2 if key == "RightHand" else 1]))


def trajectory(prim, skin, animation, index, matrices, curves):
    """Only evaluate blend-shape and skin weights for the selected vertex."""
    from pxr import UsdSkel

    points = prim.GetAttribute("points").Get()
    path = np.broadcast_to(np.array(points[index]), (len(matrices), 3)).astype(float)
    binding = UsdSkel.BindingAPI(prim)
    channels = binding.GetBlendShapesAttr().Get() or ()
    targets = binding.GetBlendShapeTargetsRel().GetTargets()
    for key, target in zip(channels, targets, strict=True):
        shape = UsdSkel.BlendShape.Get(prim.GetStage(), target)
        subset = shape.GetPointIndicesAttr().Get()
        k = index
        if subset is not None:
            found = np.flatnonzero(np.asarray(subset) == index)
            if not len(found):
                continue
            k = int(found[0])
        delta = np.array(shape.GetOffsetsAttr().Get()[k])
        path += curves[:, animation.index(key), None] * delta
    j, w = skin.ComputeVaryingJointInfluences(len(points))
    joints = np.asarray(j).reshape(len(points), -1)[index]
    weights = np.asarray(w).reshape(len(points), -1)[index]
    xf = np.einsum("k,tkij->tij", weights, matrices[:, joints])
    return np.einsum("ti,tij->tj", np.column_stack([path, np.ones(len(path))]), xf)


class RigSamples:
    """Evaluate the rig once for every tracked joint and surface point."""

    def __init__(self, stage, actor, ticks):
        from pxr import Usd, UsdSkel

        root = UsdSkel.Root.Get(stage, actor)
        cache = UsdSkel.Cache()
        cache.Populate(root, Usd.PrimDefaultPredicate)
        rig = UsdSkel.Skeleton.Get(stage, actor + "/Rig")
        pose = cache.GetSkelQuery(rig)
        model = np.asarray(rig.ComputeLocalToWorldTransform(1.0))
        joints = np.array([pose.ComputeJointSkelTransforms(t) for t in ticks])
        xf = np.linalg.inv(np.asarray(rig.GetBindTransformsAttr().Get())) @ joints
        anim = pose.GetAnimQuery()
        names = list(rig.GetJointNamesAttr().Get())
        order = list(anim.GetBlendShapeOrder())
        curves = np.asarray([anim.ComputeBlendShapeWeights(t) for t in ticks])
        self.cache, self.pose, self.model = cache, pose, model
        self.joints, self.names = joints, names
        self.order, self.xf, self.curves = order, xf, curves

    def surface(self, prim, index):
        skin = self.cache.GetSkinningQuery(prim)
        return trajectory(prim, skin, self.order, index, self.xf, self.curves) @ self.model

    def joint(self, key):
        return self.joints[:, self.names.index(key), 3] @ self.model


def tracks(stage, actor, role, ticks):
    from pxr import Usd, UsdGeom

    samples = RigSamples(stage, actor, ticks)
    root = stage.GetPrimAtPath(actor)
    meshes = {p.GetName(): p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)}
    for label, key in (
        ("Index pad", "RightHand"),
        ("Left iris", "LeftEye"),
        ("Right iris", "RightEye"),
        ("Ring", "RightSignetGarnet"),
    ):
        prim = meshes[key]
        index = landmark(prim, samples.pose, samples.cache.GetSkinningQuery(prim), key)
        path = samples.surface(prim, index)
        yield role + " · " + label, {"mesh": role + "_" + key, "index": index}, path
    for label, key in (
        ("Wrist", "wrist.R"),
        ("Elbow", "lowerarm01.R"),
        ("Shoulder", "upperarm01.R"),
        ("Pelvis", "root"),
        ("Left ankle", "foot.L"),
        ("Right ankle", "foot.R"),
    ):
        path = samples.joint(key)
        yield role + " · " + label, {"joint": role + "_" + key}, path


def measurements(stage, size):
    from pxr import UsdGeom

    from .continuity import camera_record

    cam = UsdGeom.Camera.Get(stage, reflet.CAMERA)
    if not cam or stage.GetTimeCodesPerSecond() != 24 or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError("Expected the mirror camera in metres at 24 fps")
    ticks = range(1, glass.FRAMES + 1)
    probes = [
        track
        for actor, role in zip(reflet.PLAYERS, ROLES, strict=True)
        for track in tracks(stage, actor, role, ticks)
    ]
    labels, bindings, paths = zip(*probes, strict=True)
    points = np.stack(paths, axis=1)
    contact = points[int(glass.CONTACT[0]) - 1, [0, len(bindings) // 2]]
    if np.max(np.linalg.norm(contact[:, :3] - glass.CONTACT_POINT, axis=1)) > 0.00015:
        raise ValueError("Either hand is off the glass")
    frames = []
    for t, sample in zip(ticks, points, strict=True):
        row = camera_record(cam.GetCamera(t), sample, size)
        row["separation"] = round(
            float(np.linalg.norm(sample[0, :3] - sample[len(bindings) // 2, :3])) * 1000, 3
        )
        frames.append(row)
    return {"names": labels, "mirror": bindings, "frames": frames, "size": size}
