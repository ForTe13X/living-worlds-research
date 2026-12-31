"""Construct a portable Solaris network. Each Python LOP authors one editable layer."""

from __future__ import annotations

import shutil
from pathlib import Path

import hou

from .sitting import DENTAL_CONTROLS


def package_sources(folder, modules):
    """Keep each HIP usable after the output directory is moved."""
    destination = folder / "source" / "atelier"
    destination.mkdir(parents=True, exist_ok=True)
    for module in dict.fromkeys(("__init__", "forms", "stage", *modules)):
        name = module + ".py"
        shutil.copy2(Path(__file__).with_name(name), destination / name)
    if "mise" in modules:
        shutil.copy2(Path(__file__).with_name("cues.py"), destination / "cues.py")
    if "hairshade" in modules:
        shutil.copy2(Path(__file__).with_name("gilt.csv"), destination / "gilt.csv")
    for palette in (
        "modelling",
        "streaks",
        "hairshade",
        "clothshade",
        "combing",
        "filbert",
        "freckles",
        "lash_fan",
        "fringe",
        "muse_groom",
        "feather",
        "brows",
        "grainline",
    ):
        if palette in modules:
            name = palette + ".csv"
            shutil.copy2(Path(__file__).with_name(name), destination / name)


def begin(hip, end=1):
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.hipFile.setName(hip.as_posix())
    hou.setFps(24)
    hou.playbar.setFrameRange(1, end)
    hou.playbar.setPlaybackRange(1, end)
    hou.setFrame(1)
    return hou.node("/stage")


def controls(stage, name, values, groups):
    node = stage.createNode("null", name)
    node.setColor(hou.Color((0.83, 0.49, 0.21)))
    parms = node.parmTemplateGroup()
    for title, group in groups:
        rows = []
        for key, label, lo, hi in group:
            value = values[key]
            if isinstance(value, bool):
                row = hou.ToggleParmTemplate(key, label, default_value=value)
            else:
                cls = hou.IntParmTemplate if isinstance(value, int) else hou.FloatParmTemplate
                row = cls(
                    key,
                    label,
                    1,
                    default_value=(value,),
                    min=lo,
                    max=hi,
                    min_is_strict=True,
                    max_is_strict=True,
                )
            rows.append(row)
        parms.append(
            hou.FolderParmTemplate(
                "controls_" + str(len(parms.entries())), title, rows, folder_type=hou.folderType.Simple
            )
        )
    node.setParmTemplateGroup(parms)
    node.setParms(values)
    return node


def direction(stage, values, groups, adjustments):
    """Leave Reset at the authored direction, even in an alternate take."""
    node = controls(stage, "Direction", values, groups)
    node.setParms(adjustments or {})
    button = hou.ButtonParmTemplate("copy_direction", "Copy retake settings")
    button.setHelp("Copy the current scalar direction for a fresh render_atelier.py take.")
    # Store the complete callback in the HIP. It needs no studio checkout.
    callback = f"""import hou
node = kwargs["node"]
flags, edits = [], []
for name in {sorted(values)!r}:
    parm = node.parm(name)
    if parm.isTimeDependent():
        raise hou.Error("Only static direction can be copied: " + name)
    value = parm.eval()
    if name == "hero":
        flags.append("--hero" if value else "--stage")
    elif name == "shutter":
        flags.extend(["--shutter", str(value)])
    else:
        edits.append(name + "=" + str(value))
settings = " ".join(flags + ["--direct", *edits])
if hou.isUIAvailable():
    hou.ui.copyTextToClipboard(settings)
    hou.ui.setStatusMessage("Copied retake settings for render_atelier.py")
else:
    print(settings)"""
    button.setScriptCallback(callback)
    button.setScriptCallbackLanguage(hou.scriptLanguage.Python)
    node.addSpareParmTuple(button)
    return node


def local_imports(relative="."):
    """Import the HIP's own procedural sources in a Python SOP or LOP."""
    return f"""from importlib import import_module, util
from pathlib import Path
from types import SimpleNamespace
import sys
import hou
source = (Path(hou.hipFile.path()).parent / {relative!r} / 'source' / 'atelier').resolve()
# A HIP-local namespace prevents a second session from inheriting a different
# edition of the module from sys.modules.
package = '_atelier_' + format(abs(hash(str(source))), 'x')
if package not in sys.modules:
    spec = util.spec_from_file_location(package, source/'__init__.py')
    sys.modules[package] = util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[package])
node = hou.pwd()
"""


def layer(prev, name, operation, keys="", control="Pose", module="portrait"):
    """Read only the relevant dials before locking the active USD layer."""
    node = prev.parent().createNode("pythonscript", name)
    node.setInput(0, prev)
    node.setColor(hou.Color((0.23, 0.39, 0.46)))
    init = local_imports(prev.parent().userData("shot_directory") or ".")
    call = f"author = import_module(package + '.{module}').{operation}\n"
    if keys:
        call += f"panel = node.parent().node('{control}')\n"
        call += f"params = SimpleNamespace(**{{k: panel.evalParm(k) for k in {keys.split()!r}}})\n"
        call += "author(node.editableStage(), params)"
    else:
        call += "author(node.editableStage())"
    node.parm("python").set(init + call)
    return node


PORTRAIT_MODULES = (
    "portrait",
    "portrait_lamps",
    "face",
    "dentition",
    "bite",
    "casting",
    "colour_notes",
    "modelling",
    "pigment",
    "millinery",
    "tresses",
    "strays",
    "streaks",
    "hairshade",
    "clothshade",
    "waves",
    "fibre",
    "filbert",
    "grainline",
    "freckles",
    "lash_fan",
    "fringe",
    "feather",
    "brows",
    "combing",
    "tailoring",
    "sitting",
)


def package_portrait(folder, *extra):
    package_sources(folder, (*PORTRAIT_MODULES, *extra))


def portrait_graph(hip: Path, turn=False):
    from .pigment import LABELS
    from .portrait import presets

    package_portrait(hip.parent)
    stage = begin(hip)
    groups = [
        (
            "Expression",
            [
                ("smile", "Smile", 0.0, 1.0),
                ("blink", "Lid closure", 0.0, 1.0),
                ("arch", "Lift brow", -1.0, 1.0),
                ("gaze", "Gaze yaw", -32.0, 32.0),
                ("elevation", "Gaze elevation", -9.0, 9.0),
                ("spark", "Iris glint offset (mm)", -2.5, 3.5),
            ],
        ),
        (
            "Sculpt",
            [
                ("lid", "Eye opening (mm)", -1.5, 1.5),
                ("crease", "Upper lid fold height (mm)", -0.86, 1.24),
                ("fan", "Sweep of upper lashes", 0.0, 1.2),
                ("brow_sweep", "Comb the brows", 0.0, 1.1),
                ("bridge", "Nose projection (mm)", -3.0, 3.0),
                ("alar", "Nostril spacing per side (mm)", -1.2, 1.2),
                ("mouthspan", "Mouth width per side (mm)", -2.0, 2.0),
                ("crook", "Smile asymmetry (mm)", -2.0, 2.0),
                ("fold_l", "Smile fold at negative X (mm)", -4.0, 4.0),
                ("fold_r", "Smile fold at positive X (mm)", -4.0, 4.0),
                ("cushion", "Lower lid fullness (mm)", -2.0, 2.0),
                ("masseter", "Masseter width per side (mm)", -3.0, 3.0),
                ("malar", "Cheek lift width (mm)", -1.0, 10.0),
                ("taper", "Jaw taper (mm)", -1.0, 8.0),
                ("chin", "Chin width (mm)", -2.0, 8.0),
                ("lead", "Jaw lateral offset (mm)", -4.0, 4.0),
                ("jaw", "Jaw width per side (mm)", -2.5, 2.5),
            ],
        ),
        (
            "Dental arches",
            DENTAL_CONTROLS,
        ),
        (
            "Pose",
            [
                ("yaw", "Head yaw", -34.0, 34.0),
                ("pitch", "Pitch", -8.0, 10.0),
                ("roll", "Roll", -16.0, 16.0),
                ("shoulder", "Shoulder yaw", -39.0, 39.0),
                ("lean", "Lean", -12.0, 12.0),
                ("offsetx", "Horizontal offset (mm)", -18.0, 18.0),
                ("offsety", "Height (mm)", -18.0, 10.0),
            ],
        ),
        (
            "Wardrobe and detail",
            [
                ("tie", "Knot offset (mm)", -12.0, 12.0),
                ("drop", "Knot drop (mm)", -6.0, 6.0),
                ("lapel", "Collar width per side (mm)", -23.0, 9.0),
                ("opening", "Notch width per side (mm)", -4.0, 13.0),
                ("lift", "Collar lift (mm)", -4.0, 16.0),
                ("slope", "Near armhole cut (mm)", -8.0, 36.0),
                ("crown", "Crown gather (mm)", -10.0, 10.0),
                ("wave", "Wave gather (mm)", -10.0, 10.0),
                ("crest", "Temple gather (mm)", -9.0, 9.0),
                ("ends", "Nape sweep (mm)", -13.0, 13.0),
                ("feather", "Loose stroke bend and pressure", 0.0, 1.15),
                ("flyaway", "Loose strand spread", 0.24, 1.48),
                ("combing", "Fit curl directions", 0.0, 1.28),
                ("fedora", "Wear hat", 0, 1),
                ("density", "Hair density", 0.1, 2.5),
                ("streak", "Longitudinal dye", 0.0, 1.45),
                ("hairshade", "Cross-light on locks", 0.0, 1.45),
                ("clothshade", "Costume and neck glaze", 0.0, 1.45),
                ("weft", "Follow cut and grain", 0.0, 1.0),
                ("seed", "Groom seed", 1, 2048),
                ("freckles", "Freckle pressure", 0.0, 2.0),
                ("detail", "Face resolution", 0.46, 1.8),
            ],
        ),
        (
            "Paint and materials",
            [
                ("skin", "Skin base weight", 0.45, 1.0),
                ("oil", "Skin roughness", 0.21, 0.80),
                ("linen", "Linen base weight", 0.45, 1.0),
                ("lustre", "Chestnut specular weight", 0.0, 1.0),
                ("felt", "Felt roughness", 0.35, 0.99),
            ],
        ),
        (
            "Studio",
            [
                ("key", "Key", 0.0, 12.0),
                ("rim", "Golden rim", 0.0, 175.0),
                ("bounce", "Eye fill", 0.0, 55.0),
                ("rake", "Edge light", 0.0, 66.0),
                ("cheek", "Cheek light", 0.0, 28.0),
                ("pearl", "Eye light", 0.0, 385.0),
                ("lens", "Focal length (mm)", 85.0, 137.0),
            ],
        ),
    ]
    dials = controls(stage, "Pose", presets(turn), groups)
    layer(
        dials, "Dental_cast", "cast", "smile hinge arcspan maxilla midline overjet bite", module="casting"
    )

    # A fan adjustment should not recook the head or the coat. Compose
    # the independent prim sets from the shared look definitions.
    def compose(name, *branches):
        join = stage.createNode("merge", name)
        for k, branch in enumerate(branches):
            join.setInput(k, branch)
        return join

    looks = layer(dials, "Pigments", "finishes", "oil skin linen lustre felt")
    head = "yaw pitch roll offsetx offsety "
    shape = (
        head
        + "smile blink lid crease bridge alar mouthspan crook jaw lead malar fold_l fold_r cushion masseter taper chin hinge arcspan maxilla midline overjet bite "
    )
    bust = layer(looks, "Sculpt", "sculpt", shape + "fedora detail")
    pupils = layer(looks, "Eyes", "eyes", shape + "gaze elevation spark detail")
    fan = layer(looks, "Lashes", "lashes", shape + "fan")
    brows = layer(looks, "Brows", "brows", shape + "arch brow_sweep")
    spots = layer(looks, "Freckles", "marks", shape + "freckles")
    palette = controls(
        stage,
        "Palette",
        {k: 1.0 for k in LABELS},
        [("Regional colour", [(k, title, 0.0, 2.0) for k, title in LABELS.items()])],
    )
    # Each slider acts on a group of smooth patches. The geometry,
    # subsurface shader and all pigment overrides remain separate.
    palette.setInput(0, bust)
    skin = layer(palette, "Complexion", "layer", " ".join(LABELS), control="Palette", module="pigment")
    suit = layer(looks, "Tailoring", "costume", "shoulder lean tie drop lapel opening lift slope")
    # Clay keeps the original full bust and costume. Omit only the
    # portrait glazes from the palette, the hair and the hat.
    relief = compose("Anatomy", suit, bust, spots, pupils, brows, fan)
    layer(relief, "Clay", "clay", head + "smile detail", module="casting")
    hat = layer(looks, "Felt", "hat", head + "fedora")
    fabrics = compose("Wardrobe", suit, hat)
    dress = layer(
        fabrics, "Dressing", "apply", head + "shoulder lean fedora clothshade", module="clothshade"
    )
    groom = layer(
        looks,
        "Marcel",
        "waves",
        head + "fedora density streak hairshade seed crown wave crest ends flyaway feather combing",
    )
    woven = layer(dress, "Grainline", "apply", "fedora weft", module="grainline")
    prev = compose("Sitting", woven, skin, spots, pupils, brows, fan, groom)
    prev = layer(prev, "Studio", "portrait_lights", "key rim bounce rake cheek fedora pearl")
    prev = layer(prev, "Bristles", "bristles", "")
    return layer(prev, "Camera", "portrait_camera", "lens")
