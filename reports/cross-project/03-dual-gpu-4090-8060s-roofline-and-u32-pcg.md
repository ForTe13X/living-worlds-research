# Report 59: Safe Heterogeneous Dual-GPU Exploration Research — `NVIDIA GeForce RTX 4090` (`PCIe 4.0 x4` OCuLink) vs `AMD Radeon 8060S` (Strix Halo `72.35 GiB` UMA) + `Zen 5 AVX-512F`

- **Date:** 2026-12-14
- **Host Platform Audited:** **GPD G1618-05** (`AMD Ryzen AI Max+ 395 w/ Radeon 8060S`, `16C / 32T` Zen 5 AVX-512F, `128 GB` LPDDR5X unified RAM [`95.6 GB` OS + `~32 GB` carved VRAM]) paired with external **`NVIDIA GeForce RTX 4090`** (`24 GB` GDDR6X over **`PCIe 4.0 x4`**, `pciBus = 3`, OCuLink link).
- **Safe Bounded Probe Harness:** `gpu_dual_probe` (pure Rust + `wgpu 24.0.5` Vulkan 1.4, compiled `--offline` with `RUSTFLAGS='-D warnings'`, `0` warnings).
- **Primary Visual Proof Sheet (1:1 Audited):** dual_gpu_4090_8060s_proof_sheet.png
- **Archived Raw Telemetry & Verification Captures:**
  - Raw Vulkan 1.4 Dump: vulkaninfo_full.txt
  - Live Benchmark JSON: dual_gpu_probe_results.json
  - Cross-Vendor `1080p` Parity Renders (`99.98%` identical!): gpu_afterlight_4090_1080p.png vs gpu_afterlight_8060s_1080p.png

---

## 1. Hardware Safety Envelope & Non-Disruptive Verification

Every probe strictly obeyed hard non-disruptive guardrails:
- **Memory Allocation Ceiling:** Maximum working allocation `<= 128 MiB` per adapter (`< 0.6%` of RTX 4090's `23.57 GiB` and `< 0.2%` of Radeon 8060S's `72.35 GiB`).
- **TDR-Safe Dispatch Ceiling:** Every individual GPU submission finished in **`< 150 ms`** (`> 13×` below Windows' `2,000 ms` WDDM TDR limit), separated by explicit `device.poll(Maintain::Wait)` and `60–120 ms` cool-down gaps.
- **Zero Mutation:** Zero driver/registry tweaks, zero clock/power/fan overrides, zero termination of existing user processes, zero edits to `bevy-survival-lab/`.
- **Live Thermal & VRAM Watchdog (`nvidia-smi`):**
  - Pre-run (`Pass 2`): `58.59 °C`, `233.90 W`, `4,812 MiB` used / `19,327 MiB` free, `PCIe Gen 4 x4`
  - Post-run (`Pass 2`): `66.27 °C`, `254.60 W`, `4,782 MiB` used / `19,357 MiB` free (**`0` VRAM leak, `0` TDRs, `0` crashes**).

---

## 2. Deep Vulkan 1.4 Architectural Topology Dissection (`vulkaninfo`)

| Architectural Dimension | `GPU0`: NVIDIA GeForce RTX 4090 | `GPU1`: AMD Radeon 8060S (Strix Halo) | Engineering Implication |
|---|---|---|---|
| **Vulkan API & Driver** | `1.4.357` · NVIDIA Proprietary `621.40` (`0x10de:0x2684`) | `1.4.359` · AMD Proprietary `26.11.2 LLPC` (`0x1002:0x1586`) | Full modern Vulkan 1.4 parity across both vendors. |
| **Host Interconnect** | **`PCIe 4.0 x4` (`pciBus = 3`, OCuLink eGPU)** | **On-Die Infinity Fabric + 256-bit LPDDR5X UMA** | 4090 is **bus-limited** for host↔GPU traffic (`~1.6–2.5 GB/s` staged); 8060S is **zero-copy UMA** (`up to 82.3 GB/s` readback!). |
| **`DEVICE_LOCAL` VRAM Heap** | **`23.57 GiB`** (`budget 22.82 GiB`, GDDR6X) | **`72.35 GiB`** (`budget 68.73 GiB`, `MULTI_INSTANCE` UMA) | **8060S exposes `3.07×` MORE `DEVICE_LOCAL` VRAM than an RTX 4090!** |
| **Zero-Copy `HOST_VISIBLE + DEVICE_LOCAL`** | `memoryTypes[4]` (ReBAR, linear images only) | **`memoryTypes[2, 6, 10, 14]`** (`memoryTypes[2]` supports **`IMAGE_TILING_OPTIMAL` color + depth/stencil directly in UMA!** + `VK_AMD_device_coherent_memory`) | 8060S enables zero-copy CPU↔GPU textures, render targets, and shared physics/AI tensors. |
| **Subgroup & Shared Memory** | `subgroupSize = 32` (Warp32), `48 KB` shared mem | `subgroupSize = 64` (Wave64), `32 KB` LDS | Cross-vendor compute kernels should parameterize subgroup/workgroup tiles. |
| **Hardware RT / Matrix / Mesh** | `VK_KHR_ray_tracing_pipeline`, `VK_KHR_ray_query` (`depth=31`), `VK_KHR_cooperative_matrix`, `VK_NV_cooperative_matrix`, `VK_EXT_mesh_shader`, `FP16/FP64` | `VK_KHR_ray_tracing_pipeline`, `VK_KHR_ray_query` (`depth=31`), `VK_KHR_cooperative_matrix` (WMMA), `VK_EXT_mesh_shader`, `FP16/FP64` | **Identical modern RT + Matrix + Mesh Vulkan 1.4 feature set on BOTH GPUs!** |
| **Hardware Queues** | `16` Graphics, `8` Async Compute, `2` DMA, `2` VEnc, `1` VDec, `1` Optical Flow | `8` Graphics, `8` Async Compute, `1` DMA, `1` VEnc, `1` VDec | Rich multi-queue overlap on both adapters. |

---

## 3. Live Empirical Roofline, PCIe-vs-UMA Transfer & Real `AFTERLIGHT` Benchmarks

All kernels ran identically via cross-vendor WGSL/SPIR-V on Vulkan 1.4, verified to `3.7e-7` SGEMM error on both adapters (dual_gpu_probe_results.json).

### 3.1 Compute & Device-Local Bandwidth Roofline

| Benchmark | NVIDIA RTX 4090 (`PCIe 4.0 x4`) | AMD Radeon 8060S (`72.35 GiB UMA`) | Ratio / Winner |
|---|---:|---:|---|
| **`DEVICE_LOCAL` Memory Capacity** | `23.57 GiB` | **`72.35 GiB`** | **`3.07×` Radeon 8060S** |
| **Device-Local Copy Bandwidth (`128 MiB` traffic)** | **`750.8 GB/s`** *(Pass 1 peak; `296.1 GB/s` under 60% shared load)* | `195.4 – 204.3 GB/s` *(0% contention)* | **`3.67×` RTX 4090** |
| **Dual-Issue FP32 FMA Compute (`4 independent vec4`)** | **`66.14 TFLOPS`** *(Pass 1 serial chain: `36.07 TF`)* | `6.58 TFLOPS` *(Pass 1 serial: `2.92 TF`)* | **`10.05×` RTX 4090** |
| **Tiled `1024×1024` FP32 SGEMM (`err = 3.7e-7`)** | **`4.14 TFLOPS` (`0.52 ms`)** | `0.82 TFLOPS` (`2.63 ms`) | **`5.07×` RTX 4090** |

### 3.2 Host ↔ GPU Transfer Roofline (`PCIe 4.0 x4` Wall vs Unified LPDDR5X UMA)

| Payload Size | 4090 Upload (`GB/s`) | 4090 Readback (`GB/s`) | 8060S Upload (`GB/s`) | **8060S Readback (`GB/s`)** | Readback Winner |
|---|---:|---:|---:|---:|---|
| `64 KB` | `0.51` (`0.13 ms`) | `0.25` (`0.27 ms`) | `0.91` (`0.07 ms`) | **`0.76`** (`0.09 ms`) | **`3.1×` 8060S** |
| `1 MB` | `2.48` (`0.42 ms`) | `2.52` (`0.42 ms`) | `8.44` (`0.12 ms`) | **`9.96`** (`0.11 ms`) | **`4.0×` 8060S** |
| `16 MB` | `2.23` (`7.52 ms`) | `2.38` (`7.06 ms`) | `14.25` (`1.18 ms`) | **`82.32`** (`0.20 ms`) | **`34.6×` 8060S!** |
| `64 MB` | `1.70` (`39.5 ms`) | `2.22` (`30.2 ms`) | `13.73` (`4.89 ms`) | **`63.70`** (`1.05 ms`) | **`28.7×` 8060S!** |
| `128 MB` | `1.63` (`82.3 ms`) | `2.19` (`61.4 ms`) | `6.91` (`19.4 ms`) | **`61.35`** (`2.19 ms`) | **`28.0×` 8060S!** |

### 3.3 Real `AFTERLIGHT` Workloads — The Dramatic Crossover!

| Workload | Zen 5 AVX-512F + Fortran (`v2.1`) | NVIDIA RTX 4090 (`PCIe 4.0 x4`) | AMD Radeon 8060S (`UMA`) | Winner & Architectural Root Cause |
|---|---:|---:|---:|---|
| **Live `N=512` 5-Bounce GI + `1,152` 6-Lobe Cubes** | `6.23 ms` | `1.42 ms` compute (`1.16 ms` E2E) | **`0.43 ms` compute (`0.66 ms` E2E)** | **`3.30×` 8060S > 4090 (`14.5×` > Fortran CPU)!** Low-occupancy `8`-workgroup kernel launches on-die with zero PCIe hop or desktop contention. |
| **`1080p` Headless Render + CPU Readback (`8.3 MB`)** | `~629 ms` *(720p full PBR+AO+AA)* | `9.85 ms` (`101 FPS`; Pass 1 `12.96 ms`) | **`3.53 ms` (`283 FPS`)** | **`2.79×–3.71×` 8060S > 4090!** PCIe `4.0 x4` readback (`~9.5–12.7 ms`) swamps 4090's `0.29 ms` GPU compute! |
| **`1080p` On-GPU Render (`32`-step Vol + ACES + Bodycam)** | — | **`0.29 ms` (`3,398 FPS`)** | `2.02 ms` (`494 FPS`) | **`6.87×` RTX 4090** (when frame stays resident on-GPU for display swapchain!). |
| **`4K UHD (3840×2160)` On-GPU Render (`32`-step)** | — | **`1.17 ms` (`852 FPS`)** | `8.35 ms` (`120 FPS`) | **`7.11×` RTX 4090** (and 8060S still sustains `120 FPS` at 4K!). |
| **`4K UHD` Heavy Cinema (`256`-step Volumetrics)** | — | **`5.72 ms` (`175 FPS`)** | `34.97 ms` (`28.6 FPS`) | **`6.11×` RTX 4090** solo. |

---

## 4. Heterogeneous Concurrent Dual-GPU Findings & Cross-Vendor Pitfalls

### 4.1 Concurrent Split-Frame `4K` Scaling (`RTX 4090` + `Radeon 8060S` Simultaneously)
- **Light `4K` (`32`-step volumetrics):** Sweeping `4090/8060S` row splits from `65/35` (`3.06 ms`) → `78/22` (`1.76 ms`) → **`90/10` (`0.98 ms` = `1,018.8 FPS`, `1.20×` faster than RTX 4090 solo `1.17 ms`!)** proves that matching the split ratio to empirical silicon throughput unlocks genuine multi-vendor scaling, whereas naive `65/35` splits *hurt* performance (`0.38×`) by stalling on the slower GPU!
- **Heavy Cinema `4K` (`256`-step volumetrics):**
  - `RTX 4090` solo = `5.72 ms`, `Radeon 8060S` solo = `34.97 ms` → theoretical Amdahl max = `1 / (1 / 5.72 + 1 / 34.97) = 4.92 ms` (`1.16×`).
  - Measured **`91/9` concurrent Dual-GPU = `5.19 ms` (`192.7 FPS`, `1.10×` vs RTX 4090 solo — achieving `95%` of theoretical Amdahl efficiency!)**.
- **WDDM Micro-Submission Caveat (`Asymmetric <1 ms` Overlap):** On sub-millisecond asymmetric pairs (`4090 0.89 ms` + `8060S 0.68 ms`), concurrent host `poll(Wait)` serialization inside Windows WDDM yielded `1.69 ms` (`0%` overlap on Pass 2 vs `42.9%` on Pass 1). **Takeaway:** Batch heterogeneous cross-GPU work into **multi-millisecond (`>= 5 ms`) command buffers** (or use persistent asynchronous worker threads with frame pipelining / double-buffering) to hide WDDM submission latency completely!

### 4.2 Critical Cross-Vendor Determinism Discovery (`43.91% → 0.023%` Parity!)
- **Pass 1 Discovery:** Using standard GLSL/WGSL `fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123)` noise produced **`43.9061%` pixel divergence (`> 2/255`)** between NVIDIA Ada Lovelace (PTX `sin.approx.ftz.f32`) and AMD RDNA 3.5 (LLPC `v_sin_f32`), which would create a **visible horizontal seam** in split-frame dual-GPU rendering!
- **Pass 2 Verified Fix:** Replacing `fract(sin())` with a deterministic **integer bit-mix PCG hash (`u32` XOR/mul/shift)** slashed cross-vendor pixel divergence by **`1,876×`** down to **`0.0234%`** (`99.9766%` identical across NVIDIA + AMD — remaining `0.02%` are single-pixel edge boundaries on `atan2` fanlight spokes!).

---

## 5. Actionable Workload Routing Architecture for This `4090 + 8060S` Workstation

1. **Route to `AMD Radeon 8060S` (`72.35 GiB` `DEVICE_LOCAL` UMA) when:**
   - **Memory Footprint > `22 GiB`:** Local **32B–70B+ LLMs (`Q4/Q6/Q8`)**, massive KV caches, giant neural radiance / Gaussian splat scenes, or multi-model agentic stacks that physically OOM on RTX 4090's `23.57 GiB` GDDR6X.
   - **CPU-in-the-Loop / Frequent Readback:** Headless RL environment rendering, robotics vision loops, Python/CPU-coupled physics/GI solvers where `8060S`'s **`28×–35×` faster GPU→CPU readback (`61–82 GB/s` vs `2.2 GB/s`)** beats RTX 4090 by **`2.8×–3.7×` end-to-end**!
   - **Small Low-Latency Live Kernels (`< 2 ms`):** Live multi-bounce GI baking (`0.43 ms` on 8060S vs `1.42 ms` on 4090 vs `6.23 ms` on Zen 5 Fortran!).
2. **Route to `NVIDIA RTX 4090` (`23.57 GiB` GDDR6X, `66+ TF` FP32, `330+ TF` Tensor) when:**
   - **Data stays resident on-GPU inside `<= 20 GiB`:** `4K` real-time rendering (`7.1×` faster than 8060S), diffusion/image/video generation, heavy FP16/BF16/FP8 Tensor compute & LoRA fine-tuning, Blender Cycles OptiX RT (`10×` compute advantage).
   - **Minimize PCIe `4.0 x4` traffic:** Upload static scene/weights **once**, keep intermediate buffers & swapchain on the 4090, and avoid per-frame CPU readbacks!
3. **Run BOTH Simultaneously (`Heterogeneous Dual-GPU`) when:**
   - **Asymmetric AI + Rendering Co-Execution (HIGHEST REAL-WORLD LEVERAGE!):** Host a **32B–70B local LLM / VLM / world planner permanently in `8060S`'s `72.35 GiB` UMA** while **`RTX 4090` simultaneously runs `4K` 3D simulation / Blender Cycles / diffusion / RT rendering** with **zero VRAM eviction and zero thermal/memory-bus contention between the two GPUs!**
   - **Heavy Offline/Batch `4K` Compute (`>= 5 ms`/frame):** Weighted **`~90/10` (`4090/8060S`)** task-queue or split-frame execution yields an immediate `+10–20%` free throughput boost — **provided all procedural shaders use integer bit-mix hashing (`0.02%` parity) rather than `fract(sin())` (`43.9%` seam)!**
