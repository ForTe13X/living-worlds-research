"""Two independent, editable SOP studies for the Crosswind shoot."""

from __future__ import annotations

import hou
import numpy as np

from . import brocade, live


def sculpt(parent, title, module, operation, **arguments):
    """Use a live Python SOP so wheel, sites and cloth remain editable."""
    node = parent.createNode("python", title)
    code = live.local_imports() + f"make = import_module(package+'.{module}').{operation}\n"
    parms = node.parmTemplateGroup()
    for name, value in arguments.items():
        parms.append(hou.IntParmTemplate(name, name.capitalize(), 1, default_value=(value,)))
    node.setParmTemplateGroup(parms)
    call = ", ".join([f"{k}=node.evalParm('{k}')" for k in arguments])
    node.parm("python").set(code + f"make(node.geometry(), {call})\n")
    node.setColor(hou.Color((0.18, 0.43, 0.39)))
    return node


def finish(parent, node):
    node.setDisplayFlag(True)
    node.setRenderFlag(True)
    node.setColor(hou.Color((0.58, 0.28, 0.11)))
    parent.layoutChildren()
    parent.parent().layoutChildren()
    hou.setFrame(1)
    hou.hipFile.save(save_to_recent_files=False)


def drop(folder, ticks):
    live.begin(folder / "Kiln.hiplc", ticks)
    live.package_sources(folder, ("kiln",))
    g = hou.node("/obj").createNode("geo", "Porcelain")
    wheel = sculpt(g, "Throw", "kiln", "throw", segments=272, steps=197)
    seed = sculpt(g, "Veins", "kiln", "scatter", seed=924)
    cuts = g.createNode("voronoifracture::3.0", "Split")
    cuts.setInput(0, wheel)
    cuts.setInput(1, seed)

    def placed(name, output, mode, vex):
        pose = g.createNode("xform", name + "_pose")
        pose.setInput(0, cuts, output)
        pose.parmTuple("r").set((17.0, 18.0, 28.0))
        pose.parmTuple("t").set((-0.058, 0.468265, 0.005))
        w = g.createNode("attribwrangle", name)
        w.setInput(0, pose)
        w.setParms({"class": mode, "snippet": vex})
        return w

    thrown = placed("Release", 0, 2, "v@v=set(.26,-.41,-.08);")
    # The thin foot gives first. Every broken bond is the solver's decision.
    glue = placed(
        "Clay_bonds",
        1,
        1,
        's@constraint_name="Glue"; s@constraint_type="all";\n'
        "f@strength=.079+.195*smooth(.46,.56,@P.y); f@halflife=.076;",
    )
    bullet = g.createNode("rbdbulletsolver", "First_contact")
    bullet.setInput(0, thrown)
    bullet.setInput(1, glue)
    bullet.setParms(
        {
            "useground": 1,
            "substeps": 6,
            "substep": 8,
            "glue_propagationiterations": 5,
            "contactbreakingthreshold": 0.00053,
            "constraintsolvertolerance": 0.00001,
            "penetrationthreshold": -0.000023,
            "splitimpulseerp": 0.94,
            "numiteration": 57,
            "margin": 0.000081,
            "ground_margin": 0.00023,
            "usescale": 1,
            "scale": 4.0,
            "timescale": 1.0 / 24.0,
            "bounce": 0.142,
            "ground_bounce": 0.161,
            "friction": 0.746,
            "ground_friction": 0.823,
            "density": 2300.0,
            "bullet_linear_sleep_threshold": 0.019,
            "bullet_angular_sleep_threshold": 0.158,
            "cachemaxsize": 1024,
        }
    )
    finish(g, bullet)
    return wheel, cuts, bullet


def checked(node, index=0):
    geo = node.geometry(index)
    trouble = node.errors() + node.warnings()
    if geo is None or trouble:
        raise RuntimeError(f"{node.path()} failed at {hou.frame()} {trouble}")
    return geo


def xyz(geo, attrib="P"):
    return np.frombuffer(geo.pointFloatAttribValuesAsString(attrib), dtype="f").reshape(-1, 3).astype(float)


def stage_axes(node):
    """First-frame wheel-to-world transform, with stone at y=0."""
    rot = node.input(0).input(0)
    if rot.type().name() != "xform":
        raise ValueError("Expected the common release pose before the solver")
    motion = hou.hmath.buildRotate(rot.parmTuple("r").eval()) * hou.hmath.buildTranslate(
        rot.parmTuple("t").eval()
    )
    return np.asarray(motion.asTuple(), float).reshape(4, 4)


def streamer(folder, steps, m, n):
    live.begin(folder / "Brocade.hiplc", steps)
    live.package_sources(folder, ("brocade",))
    g = hou.node("/obj").createNode("geo", "Streamer")
    st = sculpt(g, "Pleats", "brocade", "cut", across=m, along=n)
    # The two stiffness exponents take their numeric tokens. The
    # much smaller bend term lets the crest roll through the fabric.
    setup = g.createNode("vellumconstraints", "brocade")
    setup.setInput(0, st)
    setup.setParms(
        {
            "constrainttype": "cloth",
            "triangulation": 2,
            "domass": 3,
            "density": 0.113,
            "dothickness": 1,
            "thickness": 0.0019,
            "stretchstiffness": 1.4,
            "stretchstiffnessexp": 8,
            "stretchdampingratio": 0.001,
            "bendstiffness": 2.41,
            "bendstiffnessexp": -4,
            "benddampingratio": 0.035,
            "dragnormal": 8.65,
            "dragtangent": 0.069,
            "pingroup": "bar",
            "pintype": 0,
        }
    )
    sim = g.createNode("vellumsolver", "breeze")
    sim.setInput(0, setup)
    sim.setInput(1, setup, 1)
    sim.setParms(
        {
            "timescale": 0.389,
            "substeps": 16,
            "niter": 204,
            "smoothiter": 8,
            "windspeed": 1.0,
            "winddrag": 0.805,
            "collisionsiter": 5,
            "postcollisioniter": 3,
            "cachemaxsize": 512,
        }
    )
    for key, ex in [
        ("windx", "-4.12+.811*sin($FF*6.12-34)"),
        ("windy", ".751+1.12*sin(27+7.41*$FF)+.435*cos(14.28*$FF)"),
        ("windz", ".116+1.946*cos($FF*7.85)+.841*sin(13.34*$FF)+.263*sin(19.14*$FF)"),
    ]:
        sim.parm(key).setExpression(ex, hou.exprLanguage.Hscript)
    finish(g, sim)
    return setup, sim


def billow(folder, steps=151, m=25, n=177):
    """Bake native Vellum on the CPU without competing with Karma."""
    import os

    from . import take

    if os.environ.get("HOUDINI_OCL_DEVICETYPE") != "CPU" or not hou.opencl.devices(
        hou.openCLDeviceType.CPU
    ):
        raise RuntimeError("Run the silk solve with Houdini's bundled CPU OpenCL runtime")
    folder.mkdir(exist_ok=False, parents=True)
    setup, sim = streamer(folder, steps, m, n)
    vel = []
    poses = []
    forces = []
    for t in range(1, steps + 1):
        hou.setFrame(t)
        geo = checked(sim)
        if t == 1:
            mass = sum(geo.pointFloatAttribValues("mass"))
            cloth = checked(setup, 1)
            stiffness = np.unique(cloth.primFloatAttribValues("stiffness"))
            if not np.allclose(stiffness, [0.000241, 1.4e8]):
                raise ValueError(f"Unexpected Vellum constraints {stiffness}")
        poses.append(xyz(geo).reshape(m, n, 3))
        vel.append(xyz(geo, "v").reshape(m, n, 3))
        forces.append(sim.parmTuple("wind").eval())
        if t % 12 == 0:
            print(f"Wind tick {t} / {steps}", flush=True)
    poses = np.asarray(poses)
    velocity = np.asarray(vel)
    rate = hou.fps() / sim.evalParm("timescale")
    np.savez_compressed(folder / "Pleats.npz", posed=poses, velocity=velocity, wind=forces, rate=rate)
    (warp, weft), twist = brocade.strain(poses)
    # Discard the release and the first half second before the camera rolls.
    on = slice(31, None)
    metrics = {
        "ticks": steps,
        "cloth_hz": rate,
        "dimensions": [m, n],
        "mass_g": float(mass * 1000.0),
        "first_exposed_tick": 32,
        "stiffness": stiffness.tolist(),
        "pin_drift_mm": float(1000.0 * np.max(np.linalg.norm(poses[:, :, 0] - poses[0, :, 0], axis=-1))),
        "peak_warp_strain": float(np.max(abs(warp[on]))),
        "peak_weft_strain": float(np.max(abs(weft[on]))),
        "peak_length_strain": float(np.max(abs(warp[on].mean(axis=2)))),
        "min_facet_cosine": float(twist[on].min()),
        "min_y_m": float(poses[on, ..., 1].min()),
        "nearest_z_m": float(poses[on, ..., 2].max()),
    }
    take.write(folder / "Cloth.json", metrics)
    print("Cloth audit", metrics, flush=True)
    if not (
        metrics["pin_drift_mm"] < 0.001
        and metrics["peak_warp_strain"] < 0.026
        and metrics["peak_weft_strain"] < 0.026
        and metrics["min_y_m"] > 0.0
        and metrics["min_facet_cosine"] > 0.0
    ):
        raise ValueError("The silk has moved off the bar, stretched or folded through itself")
    return metrics
