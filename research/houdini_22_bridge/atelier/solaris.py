"""Solaris render settings and supervised Karma XPU invocation for the atelier."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

from PIL import Image


def settings(
    prev, camera, picture, width, height, samples, denoise=True, name="Karma_XPU", *, bristles=False
):
    krs = prev.parent().createNode("karmarendersettings", name)
    krs.setInput(0, prev)
    y = krs.parm("resolutiony")
    y.lock(False)
    y.deleteAllKeyframes()
    krs.setParms(
        {
            "camera": camera,
            "picture": str(picture),
            "res_mode": "manual",
            "resolutionx": width,
            "resolutiony": height,
            "engine": "xpu",
            "samplesperpixel": samples,
            "denoiser": "optix" if denoise else "off",
            "denoise_usealbedo": 1,
            "denoise_useN": 1,
            "denoise_cpu_only": 0,
            "diffuselimit": 2,
            "reflectionlimit": 2,
            "ssslimit": 2,
        }
    )
    if bristles:
        krs.setParms({"extrarendervars": 7})
        krs.setParms(
            {
                "name1": "medium",
                "dataType1": "color3f",
                "format1": "color3h",
                "sourceName1": "bristles",
                "sourceType1": "primvar",
                "name2": "occupied",
                "dataType2": "float",
                "format2": "half",
                "sourceName2": "occupied",
                "sourceType2": "primvar",
                "name3": "weave",
                "dataType3": "color3f",
                "format3": "color3h",
                "sourceName3": "weave",
                "sourceType3": "primvar",
                "name4": "tuft",
                "dataType4": "color3f",
                "format4": "color3h",
                "sourceName4": "tangentInk",
                "sourceType4": "primvar",
                "name5": "lay",
                "dataType5": "color3f",
                "format5": "color3h",
                "sourceName5": "skinAxis",
                "sourceType5": "primvar",
                "name6": "weft",
                "dataType6": "color3f",
                "format6": "color3h",
                "sourceName6": "biasAxis",
                "sourceType6": "primvar",
                "name7": "edges",
                "dataType7": "color3f",
                "format7": "color3h",
                "sourceName7": "edgeMasks",
                "sourceType7": "primvar",
            }
        )
    krs.setDisplayFlag(True)
    return krs


def exposure(stage, camera, frames):
    """Supply the actual shutter interval to Karma for every varying primvar.

    USD normally supplies the *bracketing* authored times, up to a complete
    frame on either side of the exposure. Sample the composed values before
    any writes, so this does not change the source timing or round differently
    as more frames are added. Transform ops are sampled by the camera rig.
    """
    from pxr import UsdGeom

    cam = UsdGeom.Camera.Get(stage, camera)
    a = cam.GetShutterOpenAttr().Get()
    b = cam.GetShutterCloseAttr().Get()
    if a == b:
        return
    stamps = {float(f) + x for f in frames for x in (a, 0.0, b)}
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            if attr.GetNumTimeSamples() < 2 or attr.GetName().startswith("xformOp:"):
                continue
            times = sorted(stamps.difference(attr.GetTimeSamples()))
            samples = [attr.Get(t) for t in times]
            for t, value in zip(times, samples):
                attr.Set(value, t)


def local_outputs(layer, folder: Path, *, sequence=None):
    """Keep the render targets portable in a flattened, standalone USD.

    A RenderProduct name is a token, so USD's asset path rewriter skips it.
    Solaris may author a default or one opinion at every shutter sample.
    Resolve relative to the take before moving it. Reject external targets.
    """
    from pxr import Usd

    folder = Path(folder).resolve()
    stage = Usd.Stage.Open(layer)
    products = [
        prim.GetAttribute("productName")
        for prim in stage.Traverse()
        if prim.GetTypeName() == "RenderProduct"
    ]
    if not products:
        raise ValueError("Missing USD render product")
    if sequence is not None and len(products) == 1 and products[0].GetNumTimeSamples() <= 1:
        # A held KineFX pose can leave only the current render filename
        # on a stage with animated transforms. Evaluate just the output
        # parameter over the shot, without cooking the geometry 144 times.
        picture, end_frame = sequence
        for frame in range(1, end_frame + 1):
            products[0].Set(picture.evalAsStringAtFrame(frame), frame)
    for name in products:
        edits = []
        for time_code in [Usd.TimeCode.Default(), *name.GetTimeSamples()]:
            value = name.Get(time_code)
            if not value:
                continue
            path = (folder / value).resolve()
            if path == folder or not path.is_relative_to(folder):
                raise ValueError(f"Render output outside the take: {value}")
            edits.append((time_code, "./" + path.relative_to(folder).as_posix()))
        if not edits:
            raise ValueError(f"Missing render output on {name.GetPath()}")
        for time_code, value in edits:
            if not name.Set(value, time_code):
                raise ValueError(f"Could not set output on {name.GetPath()}")


def save_stage(krs, outpath: Path, *, shutter_frames=(), end_frame=None, keep_assets=False):
    """Flatten once after the final LOP cook, including authored time samples."""
    from pxr import Usd, UsdGeom

    stage = krs.stage()
    if not stage or krs.errors():
        raise RuntimeError(krs.errors())
    if keep_assets:
        from pxr import UsdUtils

        # Resolve references in the original layer stack first. An anonymous
        # flattened layer has no owning directory for relative asset paths.
        layer = UsdUtils.FlattenLayerStack(stage)
    else:
        layer = stage.Flatten(addSourceFileComment=False)
    if end_frame is not None:
        # A reference does not carry its layer's timeline onto the root.
        # Author the shot duration on the exported layer, outside the LOP.
        layer.startTimeCode = 1
        layer.endTimeCode = end_frame
        layer.framesPerSecond = layer.timeCodesPerSecond = 24.0
    if shutter_frames:
        exposure(Usd.Stage.Open(layer), krs.parm("camera").eval(), shutter_frames)
    sequence = (krs.parm("picture"), end_frame) if end_frame is not None else None
    local_outputs(layer, outpath.parent, sequence=sequence)
    if keep_assets:

        def local(name):
            if not name:
                return name
            path = Path(name).resolve()
            if not path.is_file() or not path.is_relative_to(outpath.parent.resolve()):
                raise ValueError(f"Missing or external reference in the stage: {name}")
            return "./" + path.relative_to(outpath.parent.resolve()).as_posix()

        UsdUtils.ModifyAssetPaths(layer, local)
    if not layer.Export(str(outpath)):
        raise OSError(outpath)
    check = Usd.Stage.Open(str(outpath))
    if not check.GetPrimAtPath(krs.parm("camera").eval()).IsA(UsdGeom.Camera):
        raise RuntimeError("Missing render camera")
    if not any(prim.GetTypeName() == "RenderSettings" for prim in check.Traverse()):
        raise RuntimeError("Missing Karma render settings")


# A disabled XPU device stays disabled for the life of this husk. It can
# spend the rest of a long batch on the CPU and even return exit code zero.
_DEVICE = re.compile(
    rb"\bcudaError\w+|KarmaXPU: device .*critical error|denoise plugin:.*faile?d", re.IGNORECASE
)
_FAULT = re.compile(
    rb"\bcritical error\b|[1-9]\d* total errors?\b|\bfatal error\b|"
    rb"unsupported AOV settings for: (?:medium|occupied|weave|tuft|lay|weft|edges)",
    re.IGNORECASE,
)


# A wedged XPU kernel can still report a heartbeat every two minutes.
# Check a repeated nonzero sample and the frame number, never the total
# duration of a render or a silent interval building the scene.
_SAMPLE = re.compile(rb"^\[[\d:]+\]\s+([\d.]+%(?: \(\d+/\d+, [\d.]+%\))?) Lap=")


def _run_husk(cmd, logfile, *, env=None):
    """Stop only this child on device loss. Always reap it before a retry."""
    faults = []
    retry = False
    progress = None
    changed = 0.0
    with (
        logfile.open("wb", buffering=0) as log,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env) as worker,
    ):
        try:
            for row in worker.stdout:
                log.write(row)
                retry = bool(_DEVICE.search(row))
                if b"Lap=" in row and "xpu" in cmd and (sample := _SAMPLE.match(row)):
                    mark = sample[1]
                    now = time.monotonic()
                    if mark != progress or mark.startswith(b"0.0%"):
                        progress, changed = mark, now
                    elif now - changed >= 235:
                        message = f"Karma XPU stalled at {mark.decode()} for {now - changed:.0f}s"
                        log.write((message + "\n").encode())
                        faults.append(message)
                        retry = True
                if retry or _FAULT.search(row):
                    faults.append(row.decode("utf8", "replace").rstrip())
                if retry:
                    worker.kill()
                    break
        except BaseException:
            worker.kill()
            raise
    return worker.returncode, faults, retry


def _stamp(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


def check_gate(image, path):
    """Find daylight through an intended backdrop before committing the plate.

    Karma's outermost reconstruction samples can reach beyond the image.
    Inspect the interior alpha, before the display transform discards it.
    """
    if image.mode == "RGB":
        return
    if image.mode != "RGBA":
        raise ValueError(f"Unexpected image mode for a covered set in {path}")
    width, height = image.size
    pad = int(min(width, height) > 2)
    alpha = image.getchannel("A").crop((pad, pad, width - pad, height - pad))
    if alpha.getextrema()[0] < 240:
        box = alpha.point([255] * 240 + [0] * 16).getbbox()
        region = tuple(n + pad for n in box)
        raise ValueError(f"Uncovered background in {path} at {region}")


def render(
    husk,
    usd,
    camera,
    output,
    width,
    height,
    samples,
    frames=(1,),
    *,
    bristles=False,
    log=None,
    threads=None,
    cpu=False,
    optix_only=False,
    opaque=False,
):
    """Render from USD with an outer GPU lease. Check every frame individually."""
    env = None
    if optix_only:
        if cpu:
            raise ValueError("Choose either CPU or OptiX rendering")
        # Only this renderer and its retry inherit the device selection.
        # The compositor and other workers in the studio keep their own settings.
        env = os.environ.copy()
        env["KARMA_XPU_DISABLE_EMBREE_DEVICE"] = "1"
        env.setdefault("KARMA_XPU_NUM_PER_DEVICE_BLENDING_THREADS", "4")
        print("Karma XPU using OptiX only", flush=True)
    out = Path(output)
    out.parent.mkdir(exist_ok=True, parents=True)
    cmd = [
        str(husk),
        *(["--threads", str(threads)] if threads else []),
        "--engine",
        "cpu" if cpu else "xpu",
        "--camera",
        camera,
        "--res",
        str(width),
        str(height),
        "--pixel-samples",
        str(samples),
        "--fast-exit",
        "1",
        "--verbose",
        "3",
        "--output",
        str(out),
        "--usd-input",
        str(usd),
    ]
    if len(frames) == 1:
        cmd += ["--frame", str(frames[0]), "--frame-count", "1"]
    else:
        cmd += ["--frame-list", *map(str, frames)]
    logfile = Path(log) if log is not None else Path(usd).with_suffix(".husk.log")
    start = time.monotonic()
    targets = [Path(str(out).replace("$F4", str(f).zfill(4))) for f in frames]
    for attempt in range(2):
        previous = {path: _stamp(path) for path in targets}
        code, faults, retry = _run_husk(cmd, logfile, env=env)
        if not attempt and retry:
            diagnostic = logfile.with_suffix(f".{time.time_ns()}.failed")
            logfile.rename(diagnostic)
            print(f"Rejected a failed GPU render. Retrying once. See {diagnostic}", flush=True)
            continue
        if code or faults:
            message = "\n".join(faults) or logfile.read_text(encoding="utf8", errors="replace")[-2000:]
            raise RuntimeError(f"{logfile}\n{message}")
        break
    for actual in targets:
        # The previous attempt may already have written a complete but
        # rejected plate. Never let that file satisfy a successful retry.
        if _stamp(actual) == previous[actual]:
            raise RuntimeError(f"husk did not write a fresh frame to {actual}")
        if actual.suffix.lower() == ".exr":
            from . import plates

            plates.check(actual, width, height, bristles=bristles)
            continue
        with Image.open(actual) as image:
            image.load()
            if image.size != (width, height):
                raise ValueError(f"{actual} has unexpected dimensions {image.size}")
            if opaque:
                check_gate(image, actual)
    return time.monotonic() - start
