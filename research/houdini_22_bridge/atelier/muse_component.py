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

from . import muse_blocking, muse_repertoire, take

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


def root_layer(source, target, notes, *, upgrade):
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
    if upgrade:
        muse_blocking.select(layer)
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
    dependencies = [p.realPath for p in layers] + list(assets)
    if missing or any(Path(Ar.SplitPackageRelativePathOuter(name)[0]) != path for name in dependencies):
        raise ValueError("Expected every layer and texture inside the USDZ")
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
    muse_blocking.check(stage)


def reference_offset(mark, cue):
    """The local performance starts at 1, even if the shot started in the middle."""
    return mark.frame(cue["sourceFirst"]) - 1


def read(source, folder, *, copy=False):
    """Validate the single-file actor and its cue sheet for the scene and exchange model."""
    from pxr import Usd

    dest = folder / "Company"
    receipt = "manifest.json"
    if not all(take.local_entry(source, dest, item) for item in (receipt, FILE)):
        raise ValueError("Expected a local component with its manifest")
    sha = take.digest(source / receipt)
    data = json.loads((source / receipt).read_bytes())
    if (
        data.get("study") != "component"
        or data.get("asset") != FILE
        or data.get("finish") not in (None, "CloseUp")
    ):
        raise ValueError("Expected a Rebel Muse USDZ release")
    files = {FILE: data["files"][FILE], receipt: sha}
    if copy:
        take.copy_verified(source, dest, files)
    elif not take.match(source, files):
        raise ValueError("The packaged character has changed")
    stage = Usd.Stage.Open(((dest if copy else source) / FILE).as_posix())
    notes = stage.GetRootLayer().customLayerData["rebelMuse"]
    if (
        stage.GetCompositionErrors()
        or stage.GetDefaultPrim().GetPath() != "/Muse"
        or stage.GetTimeCodesPerSecond() != 24
        or notes["avatar"] != data["avatar_sha256"]
        or notes["repertoire"] != data["repertoire_sha256"]
        or notes["performances"] != data["performances"]
        or stage.GetDefaultPrim().GetVariantSet("tieFit").GetVariantSelection() != data.get("tieFit", "")
        or stage.GetDefaultPrim().GetVariantSet("finish").GetVariantSelection() != data.get("finish", "")
    ):
        raise ValueError("The actor does not match the selected release")
    return data, notes["notices"], sha


def cast(source, folder):
    """Bring a single-file asset onto a new set, preserving its local action clock."""
    data, notices, _ = read(source, folder, copy=True)
    (folder / "LICENSE").write_text(notices["LICENSE"], encoding="utf8")
    return data


def capture(folder, source, light, *, movie, kind, roles, export):
    """Carry one composed shot from a sealed Houdini take into a single animated GLB."""
    stem, count = take.STUDIO[movie]
    filename = stem + ".glb"
    receipt = source / "shoot.json"
    raw = receipt.read_bytes()
    info = json.loads(raw)
    files = info["inputs"]
    sets = {"smile": {"Company/Hold.usdc", "Company/La-Doublure.usdc"}, "bleue": {"Arcade.usdc"}}
    required = {"Company/" + FILE, "Company/manifest.json", "Theatre.usdc"} | sets[movie]
    if (
        info.get("study") != movie
        or info.get("finish") != "CloseUp"
        or info["count"] != count
        or info["camera"] != "/Cameras/Dolly"
        or not required.issubset(files)
        or not all(take.local_entry(source, folder, k) for k in files)
        or not take.match(source, files)
    ):
        raise ValueError("Expected the sealed " + stem + " shoot or its Houdini delivery")
    model, notices, digest = read(source / "Company", folder)
    if info["component_sha256"] != digest or info["avatar_sha256"] != model["avatar_sha256"]:
        raise ValueError("The actor has changed since the sitting")
    stats = export(source / "Theatre.usdc", folder / filename, light)
    sha = hashlib.sha256(raw).hexdigest()
    if not take.match(source, {"shoot.json": sha, **files}):
        raise ValueError("The source shot changed during export")
    for name in ("LICENSE", "notices/Anny.txt", "notices/MPFB2.txt"):
        out = folder / name
        out.parent.mkdir(exist_ok=True)
        out.write_text(notices[out.stem], encoding="utf8")
    shutil.copyfile(Path(__file__).with_name(kind.title() + ".md"), folder / "Notes.md")
    return {
        "study": kind,
        "asset": filename,
        "roles": list(roles),
        "detail": "Stage" if light else "Hero",
        "count": count,
        "fps": 24,
        "shoot_sha256": sha,
        **{name: info[name] for name in ("finish", "component_sha256", "avatar_sha256")},
        **stats,
    }


def recorded(path, role):
    """Open a packaged performance on the original clock, including shutter samples."""
    from pxr import Sdf, Usd

    stage = Usd.Stage.CreateInMemory()
    stage.SetStartTimeCode(role.first)
    stage.SetEndTimeCode(role.last)
    stage.SetTimeCodesPerSecond(24)
    stage.SetFramesPerSecond(24)
    actor = stage.DefinePrim("/Muse")
    stage.SetDefaultPrim(actor)
    actor.GetReferences().AddReference(
        path.resolve().as_posix(), layerOffset=Sdf.LayerOffset(role.first - 1)
    )
    actor.GetVariantSet("performance").SetVariantSelection(role.name)
    if stage.GetCompositionErrors() or not actor.GetChild(role.action):
        raise ValueError(f"Missing {role.name} in the packaged actor")
    return stage


def actor_ref(mark, cues, directory="."):
    """Place the actor from either the portable set or a fresh shot."""
    from pxr import Sdf

    cue = cues[mark.name]
    if (
        not cue["sourceFirst"]
        <= mark.source
        <= mark.source + mark.end - mark.start
        < cue["sourceFirst"] + cue["end"]
    ):
        raise ValueError(f"The edit is outside {mark.name}'s recorded performance")
    return Sdf.Reference(directory + "/" + FILE, layerOffset=Sdf.LayerOffset(reference_offset(mark, cue)))


def pick(net, source, finish):
    """A native variant switch for the six placements in the shot."""
    import hou

    switch = net.createNode("setvariant", "Character")
    switch.setInput(0, source)
    options = [("detail", "Hero")]
    if finish:
        options.append(("finish", finish))
    switch.parm("num_variants").set(len(options))
    for i, (name, value) in enumerate(options, 1):
        switch.setParms(
            {f"primpattern{i}": "/World/*/Player", f"variantset{i}": name, f"variantname{i}": value}
        )
    switch.setColor(hou.Color((0.83, 0.49, 0.21)))
    switch.setComment(
        "Choose the character detail and finish for all six roles."
        if finish
        else "Choose the character detail for all six roles."
    )
    switch.setGenericFlag(hou.nodeFlag.DisplayComment, True)
    return switch


def scene(folder, shot, receipt, cues):
    """Put six references to one packaged actor back on their original camera marks."""
    from pxr import Sdf, Usd, UsdSkel

    from . import doublure

    shot_info = (shot / "shoot.json").read_bytes()
    data = json.loads(shot_info)
    film = shot / "Theatre.usdc"
    if (
        data.get("study") != "doublure"
        or data.get("repertoire_sha256") != receipt
        or data["inputs"]["Theatre.usdc"] != take.digest(film)
        or data.get("cast") != [mark._asdict() for mark in doublure.CAST]
    ):
        raise ValueError("Use La doublure filmed with this performance library")
    layer = Sdf.Layer.OpenAsAnonymous(film.as_posix())
    for mark in doublure.CAST:
        path = "/World/" + mark.name + "/Player"
        player = layer.GetPrimAtPath(path)
        original = Sdf.Reference(
            "./Company/Acting/" + mark.name + ".usdc", layerOffset=Sdf.LayerOffset(mark.frame(0))
        )
        if not player or player.referenceList.GetAppliedItems() != (original,):
            raise ValueError(f"Different reference or cue for {mark.name}")
        player.referenceList.prependedItems = [actor_ref(mark, cues)]
        player.variantSelections["performance"] = mark.name
    name = "La-Doublure.usdc"
    if layer.GetExternalReferences() != ("./" + FILE,) or not layer.Export((folder / name).as_posix()):
        raise ValueError("Unable to save the studio")
    stage = Usd.Stage.Open((folder / name).as_posix())
    if stage.GetCompositionErrors() or not stage.GetPrimAtPath(doublure.CAMERA):
        raise ValueError("Could not restore the studio and its camera")
    for mark in doublure.CAST:
        actor = stage.GetPrimAtPath("/World/" + mark.name + "/Player")
        rig = UsdSkel.BindingAPI(actor.GetChild("Rig"))
        sources = rig.GetAnimationSourceRel().GetTargets()
        if len(sources) != 1 or sources[0].name != muse_repertoire.BY_NAME[mark.name].action:
            raise ValueError(f"Unexpected acting take for {mark.name}")
    return {"scene": name, "source_shoot_sha256": hashlib.sha256(shot_info).hexdigest()}


def publish(folder, source, studio=None, *, close_up=False, tailored=False):
    from pxr import Sdf

    close_up = close_up or tailored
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
        # Older Hero libraries have no Stage correction layer. Carry all
        # recorded layers byte for byte, adding only the missing companion.
        proxy = muse_blocking.FILE
        members = {name: source / name for name in layers}
        upgrade = proxy not in info["files"]
        if upgrade:
            members[proxy] = Path(work) / proxy
            muse_blocking.fit(source, members[proxy])
            layers[proxy] = take.digest(members[proxy])
        else:
            if not take.local_entry(source, folder, proxy):
                raise ValueError("Expected a local Stage layer")
            members[proxy] = source / proxy
            layers[proxy] = info["files"][proxy]
        root_layer(source / index, menu, notes, upgrade=upgrade)
        if close_up:
            from . import muse_closeup

            for item in muse_closeup.package(menu, members, tailored=tailored):
                members[item.name] = item
                layers[item.name] = take.digest(item)
        # The writer uses each layer's file date in its ZIP header. Repeat builds
        # of the same library should give the same archive and receipt.
        stamp = (source / index).stat().st_mtime_ns
        for path in (menu, *members.values()):
            if path.parent == menu.parent:
                os.utime(path, ns=(stamp, stamp))
        bundle = Path(work) / FILE
        with Sdf.ZipFileWriter.CreateNew(bundle.as_posix()) as writer:
            writer.AddFile(menu.as_posix(), ROOT)
            for name in layers:
                writer.AddFile(members[name].as_posix(), name)
        check_layers(bundle, {ROOT: take.digest(menu), **layers})
        verify(bundle, cues)
        if take.digest(source / "manifest.json") != receipt:
            raise ValueError("Repertoire changed while packaging")
        bundle.replace(folder / FILE)
    shutil.copyfile(Path(__file__).with_name("Component.md"), folder / "Notes.md")
    result = {
        "study": "component",
        "asset": FILE,
        "repertoire_sha256": receipt,
        "avatar_sha256": info["avatar_sha256"],
        "performances": cues,
        "layers": sum(name.endswith((".usda", ".usdc")) for name in layers) + 1,
    }
    if close_up:
        result["finish"] = "CloseUp"
    if tailored:
        result["tieFit"] = "Fitted"
        result["textures"] = sum(name.endswith(".png") for name in layers)
    if studio:
        result.update(scene(folder, studio, receipt, cues))
    return result
