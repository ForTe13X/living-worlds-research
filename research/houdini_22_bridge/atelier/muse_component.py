# SPDX-License-Identifier: MIT
"""Bundle one fitted OpenUSD character with the original skinned performances."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from . import muse_repertoire, take

FILE = "Rebel-Muse.usdz"
ROOT = "Rebel-Muse.usda"


def cue_sheet(performances, walk):
    """Keep the shutter samples on both sides of each integer frame range."""
    if set(performances) != muse_repertoire.BY_NAME.keys() or (
        walk.get("name"),
        walk.get("start"),
        walk.get("end"),
        walk.get("fps"),
    ) != ("Promenade", 1, 144, 24):
        raise ValueError("Expected the six recorded roles and the original 24 fps walk")
    cues = {}
    for name, role in muse_repertoire.BY_NAME.items():
        row = performances[name]
        if (row["first"], row["last"], row["cue"]) != (role.first, role.last, role.cue):
            raise ValueError(f"Unexpected recording clock for {name}")
        cues[name] = {
            "end": role.last - role.first + 1,
            "cue": role.cue - role.first + 1,
            "sourceFirst": role.first,
        }
    cues["Promenade"] = {"end": walk["end"], "cue": 61.5, "sourceFirst": walk["start"]}
    cues["Rest"] = {"end": 1, "cue": 1, "sourceFirst": 1}
    return cues


def portable_ports(source, layer):
    """Update early Studio shader declarations without altering the filmed layers."""
    from pxr import Sdf, Usd, UsdShade

    types = Sdf.ValueTypeNames
    # These are USD port types, not the names of the corresponding MaterialX types.
    upgrade = {
        ("UsdPrimvarReader_float3", types.Token): types.String,
        ("UsdPrimvarReader_float3", types.Float3): types.Color3f,
        **{
            (node, types.Vector3f): types.Float3
            for node in (
                "ND_bump_vector3",
                "ND_geompropvalue_vector3",
                "ND_multiply_vector3FA",
                "ND_fractal3d_float",
                "ND_open_pbr_surface_surfaceshader",
            )
        },
    }
    stage = Usd.Stage.Open(source.as_posix())
    for node in Usd.PrimRange(stage.GetPrimAtPath("/Muse/Looks")):
        shader = UsdShade.Shader(node)
        if not shader:
            continue
        identifier = shader.GetIdAttr().Get()
        for port in [*shader.GetInputs(), *shader.GetOutputs()]:
            kind = upgrade.get((identifier, port.GetTypeName()))
            if not kind:
                continue
            # The over only changes the declared type. Keep authored connections,
            # primvar reads, numeric settings and material bindings in their layers.
            prim = Sdf.CreatePrimInLayer(layer, node.GetPath())
            spec = Sdf.AttributeSpec(prim, port.GetFullName(), kind)
            if port.GetAttr().HasAuthoredValueOpinion():
                spec.default = port.GetAttr().Get()


def root_layer(source, target, notes):
    """Extend a private copy of the variant menu. Never edit the working stage."""
    from pxr import Sdf

    layer = Sdf.Layer.CreateAnonymous(ROOT)
    if not layer.ImportFromString(source.read_text(encoding="utf8")):
        raise ValueError("Could not read the performance menu")
    actor = layer.GetPrimAtPath("/Muse")
    if layer.defaultPrim != "Muse" or not actor:
        raise ValueError("Expected the Muse as the default prim")
    actor.kind = "component"
    actor.displayName = "Rebel Muse"
    actor.documentation = "Choose performance for the walk, a rest pose or one of six filmed gestures."
    layer.customLayerData = {"rebelMuse": notes}
    for name, style in (("Promenade", "Fedora"), ("Rest", "Loose")):
        part = Sdf.VariantSpec(actor.variantSets["performance"], name).primSpec
        part.referenceList.prependedItems = [Sdf.Reference("./Cast/Rebel-Muse.usda")]
        part.variantSelections["motion"] = name
        part.variantSelections["styling"] = style
    portable_ports(source, layer)
    if not layer.Export(target.as_posix()):
        raise ValueError("Could not write the character menu")


def check_layers(path, expected):
    """Hash the bytes inside the package against the issued layers, including inactive roles."""
    with ZipFile(path) as bundle:
        names = bundle.namelist()
        if names != list(expected):
            raise ValueError("Unexpected USDZ members or root layer")
        for name, digest in expected.items():
            actual = hashlib.sha256()
            with bundle.open(name) as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    actual.update(block)
            if digest != actual.hexdigest():
                raise ValueError(f"Changed component layer {name}")


def verify(path, cues):
    """Reject external dependencies and variants without a usable skeleton."""
    from pxr import Ar, Usd, UsdSkel, UsdUtils

    layers, assets, missing = UsdUtils.ComputeAllDependencies(path.as_posix())
    if (
        assets
        or missing
        or any(Path(Ar.SplitPackageRelativePathOuter(p.realPath)[0]) != path for p in layers)
    ):
        raise ValueError("Expected all layers inside the USDZ")
    stage = Usd.Stage.Open(path.as_posix())
    stage.SetEditTarget(stage.GetSessionLayer())
    actor = stage.GetDefaultPrim()
    variants = actor.GetVariantSet("performance")
    if set(variants.GetVariantNames()) != cues.keys() or stage.GetTimeCodesPerSecond() != 24:
        raise ValueError("Incomplete performance menu or wrong clock")
    for name, clip in cues.items():
        variants.SetVariantSelection(name)
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
        rig = cache.GetSkelQuery(UsdSkel.Skeleton.Get(stage, "/Muse/Rig"))
        if stage.GetCompositionErrors() or not rig or len(rig.GetJointOrder()) != 104:
            raise ValueError(f"Missing fitted skeleton for {name}")
        anim = rig.GetAnimQuery()
        if name == "Rest":
            if anim:
                raise ValueError("Rest must release the animation binding")
            continue
        ticks = anim.GetJointTransformTimeSamples() if anim else []
        if not ticks or ticks[0] > 1 or ticks[-1] < clip["end"]:
            raise ValueError(f"Incomplete animation range for {name}")


def publish(folder, source):
    from pxr import Sdf

    receipt = take.digest(source / "manifest.json")
    info, files = muse_repertoire.company(source, folder)
    layers = {name: sha for name, sha in files.items() if name.endswith((".usda", ".usdc"))}
    text = {name: files[name] for name in files.keys() - layers.keys()}
    index = info["component"]
    if index != "Repertoire.usda" or not take.match(source, {index: info["files"][index], **text}):
        raise ValueError("Changed performance menu, character identity or notices")
    walk = json.loads((source / "Cast/Source.json").read_bytes())["clip"]
    cues = cue_sheet(info["performances"], walk)
    notes = {
        "performances": cues,
        "repertoire": receipt,
        "avatar": info["avatar_sha256"],
        "notices": {
            Path(name).stem: (source / name).read_text(encoding="utf8")
            for name in sorted(text)
            if name != "Cast/Source.json"
        },
    }
    with TemporaryDirectory(dir=folder) as work:
        menu = Path(work) / ROOT
        root_layer(source / index, menu, notes)
        # The writer uses each layer's file date in its ZIP header. Repeat builds
        # of the same library should give the same archive and receipt.
        stamp = (source / index).stat().st_mtime_ns
        os.utime(menu, ns=(stamp, stamp))
        bundle = Path(work) / FILE
        with Sdf.ZipFileWriter.CreateNew(bundle.as_posix()) as writer:
            writer.AddFile(menu.as_posix(), ROOT)
            for name in layers:
                writer.AddFile((source / name).as_posix(), name)
        check_layers(bundle, {ROOT: take.digest(menu), **layers})
        verify(bundle, cues)
        if take.digest(source / "manifest.json") != receipt:
            raise ValueError("Repertoire changed while packaging")
        bundle.replace(folder / FILE)
    shutil.copyfile(Path(__file__).with_name("Component.md"), folder / "Notes.md")
    return {
        "study": "component",
        "asset": FILE,
        "repertoire_sha256": receipt,
        "avatar_sha256": info["avatar_sha256"],
        "performances": cues,
        "layers": len(layers) + 1,
    }
