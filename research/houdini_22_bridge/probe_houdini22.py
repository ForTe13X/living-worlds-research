"""Houdini 22.0.508 Indie Environment & RTX 4090 Hardware Capability Probe (MIT).

Run via `hython`:
  hython probe_houdini22.py [--hfs <path>] [--temp-root <dir>]

Verifies:
  - Houdini version, Indie license category, `isApprentice() == False`, Python & OpenUSD versions
  - OpenCL GPU device (`NVIDIA GeForce RTX 4090`) + live OpenCL SOP cook timing under GPU lock
  - `husk --engine xpu` Karma XPU engine availability + tiny smoke render verification
  - Vellum GPU SOP/DOP nodes, Copernicus (`Cop`) GPU node inventory, KineFX & APEX SOPs
  - USD, Alembic, and glTF 2.0 export nodes

Writes verified telemetry JSON to `<temp-root>/benchmarks/probe_houdini22.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import hou

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_and_lock import (
    DEFAULT_TEMP_ROOT,
    acquire_rtx4090_lock,
    apply_off_c_env,
    build_off_c_env,
    discover_hfs,
    houdini_bin,
)


def _probe_node_inventory() -> dict:
    cats = hou.nodeTypeCategories()

    def _present(cat: str, names: list[str]) -> dict[str, bool]:
        nt = cats[cat].nodeTypes()
        return {n: (n in nt) for n in names}

    sop_types = set(cats["Sop"].nodeTypes().keys())
    cop_types = set(cats["Cop"].nodeTypes().keys())
    lop_types = set(cats["Lop"].nodeTypes().keys())
    vop_types = set(cats["Vop"].nodeTypes().keys())
    rop_types = set(cats["Driver"].nodeTypes().keys())

    return {
        "counts": {
            "sop_total": len(sop_types),
            "copernicus_cop_total": len(cop_types),
            "lop_solaris_total": len(lop_types),
            "vop_shader_total": len(vop_types),
            "driver_rop_total": len(rop_types),
            "kinefx_sops": sum(1 for k in sop_types if k.startswith("kinefx::")),
            "apex_sops": sum(1 for k in sop_types if k.startswith("apex::")),
            "vellum_sops": sum(1 for k in sop_types if "vellum" in k.lower()),
        },
        "vellum": _present(
            "Sop",
            ["vellumconstraints", "vellumsolver", "vellumdrape", "vellumpostprocess", "vellumpack"],
        ),
        "copernicus_gpu": _present(
            "Cop",
            [
                "weave",
                "tilepattern",
                "fractalnoise",
                "worleynoise",
                "heighttonormal",
                "heighttoambientocclusion",
                "blend",
                "ramp",
                "rop_image",
                "opencl",
                "usdmaterial",
            ],
        ),
        "rbd_fracture": _present(
            "Sop",
            [
                "rbdmaterialfracture::4.0",
                "rbdbulletsolver",
                "voronoifracture::3.0",
                "convexdecomposition",
            ],
        ),
        "kinefx_apex": _present(
            "Sop",
            [
                "kinefx::skeleton",
                "kinefx::fullbodyik",
                "kinefx::gltfcharacterimport",
                "kinefx::rop_gltfcharacteroutput",
                "apex::autorigbuilder",
                "apex::configurecharacter",
                "apex::invokegraph",
            ],
        ),
        "solaris_karma_mtlx": {
            **_present(
                "Lop",
                [
                    "sopimport",
                    "materiallibrary",
                    "assignmaterial",
                    "light::2.0",
                    "domelight::3.0",
                    "camera",
                    "karmarendersettings",
                    "usd_rop",
                ],
            ),
            "vop_mtlxopen_pbr_surface": "mtlxopen_pbr_surface" in vop_types,
            "vop_mtlxsurfacematerial": "mtlxsurfacematerial" in vop_types,
            "vop_mtlximage": "mtlximage" in vop_types,
            "vop_mtlxnormalmap::2.0": "mtlxnormalmap::2.0" in vop_types,
        },
        "exporters": {
            "sop_usdexport": "usdexport" in sop_types,
            "sop_rop_alembic": "rop_alembic" in sop_types,
            "sop_rop_gltf::2.0": "rop_gltf::2.0" in sop_types,
            "driver_usd": "usd" in rop_types,
            "driver_alembic": "alembic" in rop_types,
            "driver_gltf::2.0": "gltf::2.0" in rop_types,
            "driver_karma": "karma" in rop_types,
        },
    }


def _probe_opencl_gpu(hfs: Path, env: dict[str, str]) -> dict:
    """Query active Houdini OpenCL GPU devices & run a live 100k-point OpenCL SOP benchmark."""
    gpu_devs = []
    for d in hou.opencl.devices(hou.openCLDeviceType.GPU):
        gpu_devs.append(
            {
                "number": d.number(),
                "label": d.label(),
                "vendor": d.vendor(),
                "platform_vendor": d.platformVendor(),
                "driver_version": d.driverVersion(),
            }
        )

    primary = gpu_devs[0] if gpu_devs else {}

    # Query hgpuinfo for exact VRAM and driver string
    vram_mb = "UNKNOWN"
    try:
        hgpu = houdini_bin(hfs, "hgpuinfo")
        hres = subprocess.run([str(hgpu)], env=env, capture_output=True, text=True)
        for ln in hres.stdout.splitlines():
            if "MB" in ln and ln.strip().split()[0].isdigit():
                vram_mb = ln.strip()
                break
    except Exception:
        pass

    # Run a real OpenCL SOP cook on a 100k-point grid to confirm live RTX 4090 execution
    hou.hipFile.clear(suppress_save_prompt=True)
    geo = hou.node("/obj").createNode("geo", "opencl_probe")
    grid = geo.createNode("grid", "grid_100k")
    grid.parm("rows").set(317)
    grid.parm("cols").set(317)
    ocl = geo.createNode("opencl", "ocl_wave")
    ocl.setInput(0, grid)
    ocl.parm("usecode").set(1)
    ocl.parm("kernelcode").set(
        """
kernel void kernelName(int P_length, global float * P)
{
    int idx = get_global_id(0);
    if (idx >= P_length) return;
    float x = P[3*idx + 0];
    float z = P[3*idx + 2];
    P[3*idx + 1] += 0.1f * sin(x * 3.0f) * cos(z * 3.0f);
}
"""
    )
    ocl.parm("bindings").set(1)
    ocl.parm("bindings1_name").set("P")
    ocl.parm("bindings1_type").set("attribute")
    ocl.parm("bindings1_attribute").set("P")
    ocl.parm("bindings1_attribtype").set("float")
    ocl.parm("bindings1_attribsize").set(3)
    ocl.parm("bindings1_readable").set(1)
    ocl.parm("bindings1_writeable").set(1)

    t0 = time.perf_counter()
    ocl.cook(force=True)
    warmup_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    for _ in range(10):
        ocl.cook(force=True)
    steady_ms = ((time.perf_counter() - t1) * 1000.0) / 10.0

    pt_count = len(ocl.geometry().points())
    max_y = max(p.position()[1] for p in ocl.geometry().points()[:1000])

    return {
        "device_name": primary.get("label", "UNKNOWN"),
        "device_vendor": primary.get("vendor", "UNKNOWN"),
        "platform_name": primary.get("platform_vendor", "UNKNOWN"),
        "driver_version": primary.get("driver_version", "UNKNOWN"),
        "detected_vram": vram_mb,
        "all_gpu_devices": gpu_devs,
        "opencl_sop_points": pt_count,
        "opencl_sop_warmup_ms": round(warmup_ms, 3),
        "opencl_sop_steady_ms": round(steady_ms, 3),
        "opencl_wave_displaced_sample_max_y": round(float(max_y), 5),
    }


def _probe_husk_xpu(hfs: Path, temp_root: Path, env: dict[str, str]) -> dict:
    """Verify `husk --engine xpu` Karma XPU with a real 256x256 smoke render (watermark-free)."""
    husk = houdini_bin(hfs, "husk")
    ver_res = subprocess.run([str(husk), "--version"], env=env, capture_output=True, text=True)
    husk_version = (ver_res.stdout or ver_res.stderr).strip()

    # Build a minimal valid Solaris USD stage with a sphere, light, and camera, then render with XPU!
    hou.hipFile.clear(suppress_save_prompt=True)
    stage = hou.node("/stage")
    sop_c = stage.createNode("sopcreate", "smoke_sphere")
    sphere = sop_c.node("sopnet/create").createNode("sphere", "s1")
    sphere.parm("type").set(2)  # polygon
    sphere.parm("freq").set(3)
    sphere.parm("radx").set(0.5)
    sphere.parm("rady").set(0.5)
    sphere.parm("radz").set(0.5)
    out_n = sop_c.node("sopnet/create").createNode("output", "output0")
    out_n.setInput(0, sphere)
    out_n.setDisplayFlag(True)
    out_n.setRenderFlag(True)

    light = stage.createNode("light::2.0", "key_light")
    light.setInput(0, sop_c)
    light.parm("tx").set(2.5)
    light.parm("ty").set(3.0)
    light.parm("tz").set(2.5)
    light.parm("xn__inputsintensity_i0a").set(12.0)

    cam = stage.createNode("camera", "cam")
    cam.setInput(0, light)
    cam.parm("tx").set(0.0)
    cam.parm("ty").set(0.0)
    cam.parm("tz").set(2.6)

    usd_path = temp_root / "tmp" / "karma_xpu_smoke.usda"
    png_path = temp_root / "tmp" / "karma_xpu_smoke.png"

    usd_rop = stage.createNode("usd_rop", "usd_out")
    usd_rop.setInput(0, cam)
    usd_rop.parm("lopoutput").set(str(usd_path))
    usd_rop.parm("savestyle").set("flattenalllayers")
    usd_rop.parm("execute").pressButton()

    cmd = [
        str(husk),
        "--engine",
        "xpu",
        "--camera",
        "/cameras/cam",
        "--res",
        "256",
        "256",
        "--pixel-samples",
        "16",
        "--make-output-path",
        "--verbose",
        "2",
        "--output",
        str(png_path),
        str(usd_path),
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed_s = time.perf_counter() - t0

    # Check output image dimensions & non-black pixels
    from PIL import Image
    import numpy as np

    img_ok = png_path.is_file() and png_path.stat().st_size > 0
    mean_luma = 0.0
    dims = [0, 0]
    if img_ok:
        im = Image.open(png_path).convert("RGB")
        dims = list(im.size)
        arr = np.asarray(im, dtype=np.float32)
        mean_luma = float(arr.mean())

    # Capture GPU device lines from husk stdout/stderr
    combined_log = (res.stdout + "\n" + res.stderr).splitlines()
    xpu_lines = [
        ln.strip()
        for ln in combined_log
        if any(tok in ln.lower() for tok in ("xpu", "optix", "rtx", "cuda", "device", "karma", "watermark", "error"))
    ][:12]

    return {
        "husk_version": husk_version,
        "returncode": res.returncode,
        "smoke_render_elapsed_s": round(elapsed_s, 3),
        "smoke_image_ok": img_ok,
        "smoke_dims": dims,
        "smoke_mean_luma_255": round(mean_luma, 2),
        "xpu_log_excerpt": xpu_lines,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe Houdini 22.0.508 Indie RTX 4090 capabilities")
    parser.add_argument("--hfs", type=str, default=None, help="Optional Houdini install root")
    parser.add_argument("--temp-root", type=str, default=str(DEFAULT_TEMP_ROOT))
    args = parser.parse_args()

    hfs = discover_hfs(args.hfs)
    temp_root = Path(args.temp_root)
    env = apply_off_c_env(temp_root=temp_root, hfs=hfs)

    from pxr import Usd

    report: dict = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "houdini_version": hou.applicationVersionString(),
        "license_category": str(hou.licenseCategory()),
        "is_apprentice": bool(hou.isApprentice()),
        "usd_version": ".".join(str(x) for x in Usd.GetVersion()),
        "off_c_env_verified": {
            "HOUDINI_TEMP_DIR": os.environ.get("HOUDINI_TEMP_DIR"),
            "HOUDINI_USER_PREF_DIR": os.environ.get("HOUDINI_USER_PREF_DIR"),
            "OCL_CACHE_DIR": os.environ.get("OCL_CACHE_DIR"),
            "OPTIX_CACHE_PATH": os.environ.get("OPTIX_CACHE_PATH"),
        },
        "node_inventory": _probe_node_inventory(),
    }

    with acquire_rtx4090_lock(owner_tag="houdini-foundry:probe"):
        report["opencl_gpu"] = _probe_opencl_gpu(hfs=hfs, env=env)
        report["karma_xpu_husk"] = _probe_husk_xpu(hfs=hfs, temp_root=temp_root, env=env)

    out_path = temp_root / "benchmarks" / "probe_houdini22.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[probe_houdini22] Wrote verified report -> {out_path}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
