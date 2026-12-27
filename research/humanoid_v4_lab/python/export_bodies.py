"""Body & Rig Pillar (Tier-1, 100% Permissive Apache-2.0 / CC0):
Integrates and verifies Meta MHR v1.2.2 (127J, Apache-2.0) and NAVER Anny v0.6.2
(104J + ARKit-52 facial actions, Apache-2.0 + MakeHuman/FaceUnits CC0-1.0) on
Windows 11 + Python 3.13. Exports real skinned/rigged .glb and Z-up meter .obj
meshes plus skeleton JSONs into `$HUMANOID_V4_TEMP/exports/`.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

from env_and_lock import BENCHMARKS_DIR, EXPORTS_DIR, TEMP_ROOT, UPSTREAM_DIR, configure_off_c_env

configure_off_c_env()

import torch


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def _quat_from_rotmat(r: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to glTF quaternion [x, y, z, w]."""
    t = np.trace(r)
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float32)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-8 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    norms = np.where(norms > 1e-10, norms, 1.0)
    return (vn / norms).astype(np.float32)


def write_obj(path: Path, verts: np.ndarray, faces: np.ndarray, uvs: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Humanoid v4 Lab Permissive Export ({path.name})\n"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    if uvs is not None and len(uvs) == len(verts):
        for uv in uvs:
            lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
        for f in faces:
            a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
            lines.append(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    else:
        for f in faces:
            a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
            lines.append(f"f {a} {b} {c}\n")
    path.write_text("".join(lines), encoding="utf-8")


def export_rigged_glb(
    out_path: Path,
    mesh_name: str,
    verts_yup: np.ndarray,
    faces: np.ndarray,
    joint_names: list[str],
    joint_parents: list[int],
    joint_world_mats_yup: np.ndarray,
    skin_joints_4: np.ndarray,
    skin_weights_4: np.ndarray,
    morph_deltas: dict[str, np.ndarray] | None = None,
    extras_meta: dict | None = None,
) -> dict:
    """Write a standards-compliant glTF 2.0 binary (.glb) with full rigged Skin,
    joint hierarchy, inverseBindMatrices, 4-influence skin weights, and optional morph targets.
    """
    verts = np.ascontiguousarray(verts_yup, dtype=np.float32)
    normals = compute_vertex_normals(verts, faces)
    indices = np.ascontiguousarray(faces.reshape(-1), dtype=np.uint32)
    joints_u16 = np.ascontiguousarray(skin_joints_4, dtype=np.uint16)
    weights_f32 = np.ascontiguousarray(skin_weights_4, dtype=np.float32)
    w_sum = weights_f32.sum(axis=1, keepdims=True)
    weights_f32 = np.where(w_sum > 1e-8, weights_f32 / np.maximum(w_sum, 1e-8), np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))

    n_joints = len(joint_names)
    ibms = np.zeros((n_joints, 4, 4), dtype=np.float32)
    for j in range(n_joints):
        ibms[j] = np.linalg.inv(joint_world_mats_yup[j]).astype(np.float32)
    # glTF matrices are column-major!
    ibms_col = np.ascontiguousarray(np.transpose(ibms, (0, 2, 1)), dtype=np.float32)

    bin_chunks = bytearray()
    buffer_views = []
    accessors = []

    def add_accessor(
        arr: np.ndarray,
        component_type: int,
        acc_type: str,
        target: int | None = None,
        with_minmax: bool = False,
    ) -> int:
        raw = _pad4(arr.tobytes())
        offset = len(bin_chunks)
        bin_chunks.extend(raw)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": arr.nbytes}
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        acc: dict = {
            "bufferView": bv_idx,
            "componentType": component_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if with_minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    pos_acc = add_accessor(verts, 5126, "VEC3", target=34962, with_minmax=True)
    nrm_acc = add_accessor(normals, 5126, "VEC3", target=34962)
    jnt_acc = add_accessor(joints_u16, 5123, "VEC4", target=34962)
    wgt_acc = add_accessor(weights_f32, 5126, "VEC4", target=34962)
    idx_acc = add_accessor(indices, 5125, "SCALAR", target=34963)
    ibm_acc = add_accessor(ibms_col.reshape(n_joints, 16), 5126, "MAT4")

    # Optional morph targets (e.g. ARKit-52 facial expressions)
    targets = []
    target_names = []
    if morph_deltas:
        for mname, delta in morph_deltas.items():
            d32 = np.ascontiguousarray(delta, dtype=np.float32)
            m_acc = add_accessor(d32, 5126, "VEC3", target=34962, with_minmax=True)
            targets.append({"POSITION": m_acc})
            target_names.append(mname)

    # Build node graph: node 0 = root wrapper, node 1 = skinned mesh, nodes 2..2+n_joints-1 = joints
    children_of: dict[int, list[int]] = {j: [] for j in range(n_joints)}
    root_joints: list[int] = []
    for j, p in enumerate(joint_parents):
        if p < 0 or p >= n_joints or p == j:
            root_joints.append(j)
        else:
            children_of[p].append(j)

    joint_node_offset = 2
    nodes: list[dict] = [
        {"name": f"{mesh_name}_Root", "children": [1] + [joint_node_offset + r for r in root_joints]},
        {"name": mesh_name, "mesh": 0, "skin": 0},
    ]

    for j in range(n_joints):
        p = joint_parents[j]
        if p < 0 or p >= n_joints or p == j:
            local_m = joint_world_mats_yup[j]
        else:
            local_m = np.linalg.inv(joint_world_mats_yup[p]) @ joint_world_mats_yup[j]
        t_vec = local_m[:3, 3]
        q_xyzw = _quat_from_rotmat(local_m[:3, :3])
        node: dict = {
            "name": joint_names[j],
            "translation": [float(t_vec[0]), float(t_vec[1]), float(t_vec[2])],
            "rotation": [float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])],
        }
        if children_of[j]:
            node["children"] = [joint_node_offset + c for c in children_of[j]]
        nodes.append(node)

    prim: dict = {
        "attributes": {
            "POSITION": pos_acc,
            "NORMAL": nrm_acc,
            "JOINTS_0": jnt_acc,
            "WEIGHTS_0": wgt_acc,
        },
        "indices": idx_acc,
        "material": 0,
    }
    if targets:
        prim["targets"] = targets

    mesh_obj: dict = {"name": mesh_name, "primitives": [prim]}
    if target_names:
        mesh_obj["weights"] = [0.0] * len(target_names)
        mesh_obj["extras"] = {"targetNames": target_names}

    gltf: dict = {
        "asset": {
            "version": "2.0",
            "generator": "humanoid_v4_lab permissive exporter (MIT)",
            "extras": extras_meta or {},
        },
        "scene": 0,
        "scenes": [{"name": "HumanoidV4Scene", "nodes": [0]}],
        "nodes": nodes,
        "meshes": [mesh_obj],
        "skins": [
            {
                "name": f"{mesh_name}_Skin",
                "joints": [joint_node_offset + j for j in range(n_joints)],
                "skeleton": joint_node_offset + (root_joints[0] if root_joints else 0),
                "inverseBindMatrices": ibm_acc,
            }
        ],
        "materials": [
            {
                "name": "SkinBaseMat",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.76, 0.60, 0.50, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.55,
                },
            }
        ],
        "buffers": [{"byteLength": len(bin_chunks)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    bin_bytes = _pad4(bytes(bin_chunks), b"\x00")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_bytes), 0x004E4942))
        f.write(bin_bytes)

    return {
        "path": str(out_path),
        "bytes": total_len,
        "vertices": int(verts.shape[0]),
        "triangles": int(faces.shape[0]),
        "joints": n_joints,
        "morph_targets": len(target_names),
    }


def _top4_skinning(skin_indices: np.ndarray, skin_weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compress arbitrary K-influence skinning to top-4 normalized glTF influences."""
    if skin_indices.shape[1] <= 4:
        k = skin_indices.shape[1]
        j4 = np.zeros((skin_indices.shape[0], 4), dtype=np.uint16)
        w4 = np.zeros((skin_weights.shape[0], 4), dtype=np.float32)
        j4[:, :k] = skin_indices
        w4[:, :k] = skin_weights
    else:
        order = np.argsort(-skin_weights, axis=1)[:, :4]
        rows = np.arange(skin_indices.shape[0])[:, None]
        j4 = skin_indices[rows, order].astype(np.uint16)
        w4 = skin_weights[rows, order].astype(np.float32)
    s = w4.sum(axis=1, keepdims=True)
    w4 = np.where(s > 1e-8, w4 / np.maximum(s, 1e-8), np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    return j4, w4


def _yup_to_zup(pts: np.ndarray) -> np.ndarray:
    """Convert glTF/MHR Y-up (X right, Y up, Z front) to Blender/Newton Z-up (X right, Y back, Z up)."""
    out = np.empty_like(pts)
    out[:, 0] = pts[:, 0]
    out[:, 1] = -pts[:, 2]
    out[:, 2] = pts[:, 1]
    return out


def run_mhr_pillar() -> dict:
    """Test and export Meta MHR v1.2.2 (127J, Apache-2.0) in Pure-PyTorch mode + PyMomentum check."""
    sys.path.insert(0, str(UPSTREAM_DIR / "MHR"))
    import mhr
    from mhr import FACE_EXPRESSION_NAMES, MHR

    report: dict = {
        "component": "Meta MHR",
        "license": "Apache-2.0",
        "version": "1.2.2+f03a9bf",
    }

    # Probe PyMomentum Windows wheel status honestly
    try:
        import pymomentum.geometry as pym_geo

        report["pymomentum_windows_status"] = f"OK ({getattr(pym_geo, '__name__', 'loaded')})"
    except Exception as exc:
        report["pymomentum_windows_status"] = f"UNAVAILABLE: {exc}"

    assets_dir = Path(os.environ.get("MHR_ASSETS_DEST", str(TEMP_ROOT / "mhr_assets"))) / "assets"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report["torch_device"] = str(device)

    t0 = time.perf_counter()
    model = MHR.from_files(folder=assets_dir, device=device, lod=1)
    load_ms = (time.perf_counter() - t0) * 1000.0

    # Read rig metadata for exact 127J hierarchy and skinning weights
    rig = np.load(assets_dir / "rig.npz", allow_pickle=True)
    lod = np.load(assets_dir / "lod1.npz", allow_pickle=True)
    joint_names = [str(x) for x in rig["joint_names"]]
    joint_parents = [int(x) for x in rig["joint_parents"]]
    param_names = [str(x) for x in rig["parameter_names"]]
    faces = lod["faces"].astype(np.int32)
    j4, w4 = _top4_skinning(lod["skin_indices"], lod["skin_weights"])

    # Build a graceful heroic A-pose with expressive warm face & sculpted lean athletic identity
    identity = torch.zeros((1, 45), dtype=torch.float32, device=device)
    identity[0, 0] = 0.72   # tall athletic stature
    identity[0, 1] = -0.78  # lean athletic build & tapered waist
    identity[0, 2] = -0.25  # balanced heroic torso proportion
    identity[0, 20] = 0.22  # sculpted facial structure

    pose_params = torch.zeros((1, 204), dtype=torch.float32, device=device)
    # MHR's native zero pose is already an anatomical ~45 deg A-pose; apply a subtle
    # contrapposto martial-scholar relaxation (zero backward shoulder twist!)
    def _set_param(name: str, val: float) -> None:
        if name in param_names:
            idx = param_names.index(name)
            if idx < 204:
                pose_params[0, idx] = val

    _set_param("l_uparm_ry", -0.18)
    _set_param("r_uparm_ry", -0.24)
    _set_param("l_elbow_bend", 0.14)
    _set_param("r_elbow_bend", 0.20)
    _set_param("spine_twist0", 0.05)
    _set_param("head_twist", -0.07)

    expr = torch.zeros((1, 72), dtype=torch.float32, device=device)
    expr[0, FACE_EXPRESSION_NAMES.index("lipCornerPuller_L")] = 0.42
    expr[0, FACE_EXPRESSION_NAMES.index("lipCornerPuller_R")] = 0.38
    expr[0, FACE_EXPRESSION_NAMES.index("cheekRaiser_L")] = 0.28
    expr[0, FACE_EXPRESSION_NAMES.index("cheekRaiser_R")] = 0.26
    expr[0, FACE_EXPRESSION_NAMES.index("innerBrowRaiser_L")] = 0.18
    expr[0, FACE_EXPRESSION_NAMES.index("innerBrowRaiser_R")] = 0.18

    # Forward pass (neutral rest + posed/expressed verification)
    with torch.no_grad():
        v_rest, skel_rest = model(
            torch.zeros_like(identity),
            torch.zeros_like(pose_params),
            torch.zeros_like(expr),
        )
        t_fwd0 = time.perf_counter()
        v_posed, skel_posed = model(identity, pose_params, expr)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fwd_ms = (time.perf_counter() - t_fwd0) * 1000.0

    # MHR outputs centimeters in Y-up; convert cleanly to meters and ground heels at y = 0.0
    v_posed_m = v_posed[0].detach().cpu().numpy().astype(np.float32) * 0.01
    v_rest_m = v_rest[0].detach().cpu().numpy().astype(np.float32) * 0.01
    y_floor = float(v_posed_m[:, 1].min())
    v_posed_m[:, 1] -= y_floor
    v_rest_m[:, 1] -= float(v_rest_m[:, 1].min())

    # Skeleton state shape: (1, 127, 8) = [tx, ty, tz, qx, qy, qz, qw, scale]
    sk_np = skel_posed[0].detach().cpu().numpy().astype(np.float32)
    joint_mats_yup = np.zeros((len(joint_names), 4, 4), dtype=np.float32)
    joint_pos_zup = np.zeros((len(joint_names), 3), dtype=np.float32)
    for j in range(len(joint_names)):
        tx, ty, tz = sk_np[j, 0] * 0.01, sk_np[j, 1] * 0.01 - y_floor, sk_np[j, 2] * 0.01
        qx, qy, qz, qw = sk_np[j, 3], sk_np[j, 4], sk_np[j, 5], sk_np[j, 6]
        qn = float(np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw))
        if qn > 1e-8:
            qx, qy, qz, qw = qx / qn, qy / qn, qz / qn, qw / qn
        else:
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
        rot = np.array(
            [
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ],
            dtype=np.float32,
        )
        m4 = np.eye(4, dtype=np.float32)
        m4[:3, :3] = rot
        m4[:3, 3] = [tx, ty, tz]
        joint_mats_yup[j] = m4
        joint_pos_zup[j] = [tx, -tz, ty]

    # Include 6 representative facial expression morph targets in the exported .glb
    shape_vecs = lod["shape_vectors"]  # (117, 18439, 3) in cm
    morph_deltas = {}
    for ename in ("jawDrop", "lipCornerPuller_L", "lipCornerPuller_R", "eyesClosed_L", "eyesClosed_R", "innerBrowRaiser_L"):
        eidx = FACE_EXPRESSION_NAMES.index(ename)
        morph_deltas[ename] = (shape_vecs[45 + eidx] * 0.01).astype(np.float32)

    glb_info = export_rigged_glb(
        out_path=EXPORTS_DIR / "mhr_v4_lod1_127j_rigged.glb",
        mesh_name="MHR_LOD1_127J",
        verts_yup=v_posed_m,
        faces=faces,
        joint_names=joint_names,
        joint_parents=joint_parents,
        joint_world_mats_yup=joint_mats_yup,
        skin_joints_4=j4,
        skin_weights_4=w4,
        morph_deltas=morph_deltas,
        extras_meta={
            "source": "facebookresearch/MHR (LOD1, 127J)",
            "license": "Apache-2.0",
            "identity_params": 45,
            "pose_params": 204,
            "expression_params": 72,
        },
    )

    v_zup = _yup_to_zup(v_posed_m)
    obj_path = EXPORTS_DIR / "mhr_v4_body_zup.obj"
    write_obj(obj_path, v_zup, faces)

    skel_json_path = EXPORTS_DIR / "mhr_v4_skeleton_127j.json"
    skel_json_path.write_text(
        json.dumps(
            {
                "skeleton": "MHR-127J",
                "license": "Apache-2.0",
                "joint_names": joint_names,
                "joint_parents": joint_parents,
                "joint_positions_zup_m": joint_pos_zup.tolist(),
                "height_m": float(v_zup[:, 2].max() - v_zup[:, 2].min()),
                "bbox_min_zup_m": [float(x) for x in v_zup.min(axis=0)],
                "bbox_max_zup_m": [float(x) for x in v_zup.max(axis=0)],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    param_delta_mm = float(np.linalg.norm(v_posed_m - v_rest_m, axis=1).mean() * 1000.0)
    report.update(
        {
            "status": "PASS",
            "load_ms": round(load_ms, 2),
            "forward_ms": round(fwd_ms, 2),
            "height_m": round(float(v_zup[:, 2].max() - v_zup[:, 2].min()), 4),
            "mean_pose_identity_expr_disp_mm": round(param_delta_mm, 2),
            "glb": glb_info,
            "obj_zup": str(obj_path),
            "skeleton_json": str(skel_json_path),
        }
    )
    return report


def run_anny_pillar() -> dict:
    """Test and export NAVER Anny v0.6.2 (104J + all 52 ARKit CC0 facial actions, Apache-2.0)."""
    sys.path.insert(0, str(UPSTREAM_DIR / "anny" / "src"))
    import anny

    report: dict = {
        "component": "NAVER Anny",
        "license": "Apache-2.0 (code) + CC0-1.0 (MakeHuman/MPFB2 & FaceUnits01)",
        "version": "0.6.2+8f35dc2",
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report["torch_device"] = str(device)

    t0 = time.perf_counter()
    # Strictly permissive native topology="anny" + rig="anny" (NEVER touch smpl/smplx!)
    model = anny.Anny(
        rig="anny",
        topology="anny",
        local_changes="default",
        facial_actions="all",
    ).to(device=device, dtype=torch.float32)
    load_ms = (time.perf_counter() - t0) * 1000.0

    # Verify full-lifespan WHO phenotype (balanced athletic male Northern Song martial scholar, ~1.79 m)
    # + natural calm ARKit-52 facial micro-expression with bright open eyes!
    phenotype_kwargs = {
        "gender": torch.tensor([0.05], device=device),
        "age": torch.tensor([0.56], device=device),
        "muscle": torch.tensor([0.66], device=device),
        "weight": torch.tensor([0.38], device=device),
        "height": torch.tensor([0.52], device=device),
        "proportions": torch.tensor([0.55], device=device),
    }
    facial_actions = {
        "mouthSmileLeft": torch.tensor([0.30], device=device),
        "mouthSmileRight": torch.tensor([0.27], device=device),
        "cheekSquintLeft": torch.tensor([0.15], device=device),
        "cheekSquintRight": torch.tensor([0.13], device=device),
        "browInnerUp": torch.tensor([0.08], device=device),
        "eyeWideLeft": torch.tensor([0.06], device=device),
        "eyeWideRight": torch.tensor([0.06], device=device),
    }

    pose = torch.eye(4, device=device, dtype=torch.float32)[None, None].repeat(1, model.bone_count, 1, 1)
    with torch.no_grad():
        out_neutral = model(pose_parameters=pose)
        t_fwd0 = time.perf_counter()
        out_expr = model(
            pose_parameters=pose,
            phenotype_kwargs=phenotype_kwargs,
            facial_actions=facial_actions,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        fwd_ms = (time.perf_counter() - t_fwd0) * 1000.0

    # Anny outputs Z-up meters; ground feet at z = 0.0
    v_zup = out_expr["vertices"][0].detach().cpu().numpy().astype(np.float32)
    v_neu_zup = out_neutral["vertices"][0].detach().cpu().numpy().astype(np.float32)
    z_floor = float(v_zup[:, 2].min())
    v_zup[:, 2] -= z_floor
    v_neu_zup[:, 2] -= float(v_neu_zup[:, 2].min())
    faces = model.faces.detach().cpu().numpy().astype(np.int32)

    bone_poses_zup = out_expr["bone_poses"][0].detach().cpu().numpy().astype(np.float32)
    bone_poses_zup[:, 2, 3] -= z_floor
    bone_labels = list(model.bone_labels)
    bone_parents = [int(p) for p in model.bone_parents]

    # Convert Z-up -> Y-up for standards-compliant glTF .glb export: R_z2y maps (x, y, z) -> (x, z, -y)
    z2y = np.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
        dtype=np.float32,
    )
    z2y_inv = z2y.T
    v_yup = np.stack([v_zup[:, 0], v_zup[:, 2], -v_zup[:, 1]], axis=1).astype(np.float32)
    joint_mats_yup = np.einsum("ij,njk,kl->nil", z2y, bone_poses_zup, z2y_inv).astype(np.float32)

    # Extract top-4 vertex skinning weights from Anny model
    if hasattr(model, "vertex_bone_indices") and hasattr(model, "vertex_bone_weights"):
        raw_idx = model.vertex_bone_indices.detach().cpu().numpy()
        raw_w = model.vertex_bone_weights.detach().cpu().numpy()
        j4, w4 = _top4_skinning(raw_idx, raw_w)
    else:
        j4 = np.zeros((len(v_yup), 4), dtype=np.uint16)
        w4 = np.zeros((len(v_yup), 4), dtype=np.float32)
        w4[:, 0] = 1.0

    # Bake 6 ARKit-52 facial morph deltas directly into Anny .glb!
    morph_deltas = {}
    with torch.no_grad():
        base_f = model(pose_parameters=pose, phenotype_kwargs=phenotype_kwargs)["vertices"][0].detach().cpu().numpy()
        base_f[:, 2] -= z_floor
        base_yup = np.stack([base_f[:, 0], base_f[:, 2], -base_f[:, 1]], axis=1).astype(np.float32)
        for fname in ("jawOpen", "mouthSmileLeft", "mouthSmileRight", "eyeBlinkLeft", "eyeBlinkRight", "browInnerUp"):
            v_f = model(
                pose_parameters=pose,
                phenotype_kwargs=phenotype_kwargs,
                facial_actions={fname: torch.tensor([1.0], device=device)},
            )["vertices"][0].detach().cpu().numpy()
            v_f[:, 2] -= z_floor
            v_f_yup = np.stack([v_f[:, 0], v_f[:, 2], -v_f[:, 1]], axis=1).astype(np.float32)
            morph_deltas[fname] = (v_f_yup - base_yup).astype(np.float32)

    glb_info = export_rigged_glb(
        out_path=EXPORTS_DIR / "anny_v4_104j_arkit52_rigged.glb",
        mesh_name="Anny_104J_ARKit52",
        verts_yup=v_yup,
        faces=faces,
        joint_names=bone_labels,
        joint_parents=bone_parents,
        joint_world_mats_yup=joint_mats_yup,
        skin_joints_4=j4,
        skin_weights_4=w4,
        morph_deltas=morph_deltas,
        extras_meta={
            "source": "naver/anny (rig=anny 104J, topology=anny, facial_actions=all 52 ARKit)",
            "license": "Apache-2.0 + CC0-1.0",
            "arkit52_facial_actions": len(model.facial_action_labels),
        },
    )

    obj_path = EXPORTS_DIR / "anny_v4_body_zup.obj"
    write_obj(obj_path, v_zup, faces)

    # Export exact Anny native CC0 face-part segmentation masks (open eyes, sclera, cavities, feet, head)
    # so Cycles OptiX shaders & zero-clip scholar boots target exact anatomical triangles!
    from anny.face_segmentation import get_face_segmentation_mask

    seg_labels = [
        "eye_front.L",
        "eye_front.R",
        "eye_back.L",
        "eye_back.R",
        "eye_cavity.L",
        "eye_cavity.R",
        "mouth_cavity",
        "tongue",
        "foot.L",
        "foot.R",
        "head",
    ]
    seg_faces: dict[str, list[int]] = {}
    for lbl in seg_labels:
        mask_np = get_face_segmentation_mask(model, [lbl]).detach().cpu().numpy()
        seg_faces[lbl] = np.where(mask_np)[0].astype(int).tolist()

    def _eye_center(lbl_f: str, lbl_b: str) -> list[float]:
        f_idx = np.asarray(seg_faces[lbl_f] + seg_faces[lbl_b], dtype=np.int32)
        v_idx = np.unique(faces[f_idx])
        c = 0.5 * (v_zup[v_idx].min(axis=0) + v_zup[v_idx].max(axis=0))
        return [float(c[0]), float(c[1]), float(c[2])]

    mouth_v = np.unique(faces[np.asarray(seg_faces["mouth_cavity"], dtype=np.int32)])
    mouth_front_pts = v_zup[mouth_v]
    mouth_y_min = float(mouth_front_pts[:, 1].min())
    mouth_lip_pts = mouth_front_pts[mouth_front_pts[:, 1] < mouth_y_min + 0.018]
    lip_center = mouth_lip_pts.mean(axis=0) if len(mouth_lip_pts) > 0 else mouth_front_pts.mean(axis=0)

    seg_json_path = EXPORTS_DIR / "anny_v4_segmentation.json"
    seg_json_path.write_text(
        json.dumps(
            {
                "source": "naver/anny body_parts_segmentation.yaml (Apache-2.0 + CC0-1.0)",
                "face_count": int(len(faces)),
                "eye_center_L_zup": _eye_center("eye_front.L", "eye_back.L"),
                "eye_center_R_zup": _eye_center("eye_front.R", "eye_back.R"),
                "lip_center_zup": [float(lip_center[0]), float(lip_center[1]), float(lip_center[2])],
                "seg_faces": seg_faces,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    skel_json_path = EXPORTS_DIR / "anny_v4_skeleton_104j.json"
    skel_json_path.write_text(
        json.dumps(
            {
                "skeleton": "Anny-104J",
                "license": "Apache-2.0 + CC0-1.0",
                "joint_names": bone_labels,
                "joint_parents": bone_parents,
                "joint_positions_zup_m": bone_poses_zup[:, :3, 3].tolist(),
                "arkit52_facial_actions": list(model.facial_action_labels),
                "height_m": float(v_zup[:, 2].max() - v_zup[:, 2].min()),
                "bbox_min_zup_m": [float(x) for x in v_zup.min(axis=0)],
                "bbox_max_zup_m": [float(x) for x in v_zup.max(axis=0)],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    disp_mm = float(np.linalg.norm(v_zup - v_neu_zup, axis=1).mean() * 1000.0)
    report.update(
        {
            "status": "PASS",
            "load_ms": round(load_ms, 2),
            "forward_ms": round(fwd_ms, 2),
            "height_m": round(float(v_zup[:, 2].max() - v_zup[:, 2].min()), 4),
            "arkit52_channels": len(model.facial_action_labels),
            "mean_phenotype_expr_disp_mm": round(disp_mm, 2),
            "glb": glb_info,
            "obj_zup": str(obj_path),
            "skeleton_json": str(skel_json_path),
        }
    )
    return report


def main() -> None:
    results = {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "pillars": {},
    }
    for key, fn in (("mhr_127j", run_mhr_pillar), ("anny_104j", run_anny_pillar)):
        try:
            results["pillars"][key] = fn()
        except Exception as exc:
            import traceback

            results["pillars"][key] = {
                "status": "ERROR",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
    out = BENCHMARKS_DIR / "body_pillar_report.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
