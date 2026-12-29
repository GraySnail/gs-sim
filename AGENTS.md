# AGENTS.md — AI Coding Agent Guide for GS-Sim

This file defines the repository layout, build/test commands, and hard architectural invariants for AI coding agents working in `GraySnail/gs-sim`.

Before making structural changes, consult [`docs/sim-engine-design.md`](docs/sim-engine-design.md), [`docs/project-structure.md`](docs/project-structure.md), and [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md).

---

## 1. Repository Architecture & Module Map

GS-Sim is a **Linux + C++17 + Vulkan 1.3** autonomous driving simulation engine organized into strictly layered CMake targets:

| Layer / Target | Source Paths | Responsibility | Allowed GPU/Window Deps |
| --- | --- | --- | --- |
| `sim_core` | `engine/core/` | `RationalTime`, math/coords, config, events, metrics, deterministic RNG | **NONE** |
| `sim_assets` | `engine/assets/`, `engine/materials/`, `engine/streaming/` | Asset manifest/index, 5-domain physical materials, pure-CPU single-path `.gstex` BC5/BC7 codec & textures, LOD/meshlet streaming | **NONE** |
| `sim_collision` | `simulation/collision/`, `simulation/physics/` | Raycast, static-mesh BVH/collision queries, **Jolt Physics v5.2.0** sole physics backend (`IPhysicsBackend`) | **NONE** |
| `sim_world` | `simulation/world/`, `road/`, `vehicle/`, `control/`, `scenario/`, `snapshot/`, `sampling/`, `weather/` | World state, OpenDRIVE road queries, Ego calibrated 14-DOF (`.tir` / FMI 2.0 `.fmu` with terrain query) & NPC tiered dynamics, OpenSCENARIO `.xosc`, Esmini adapter, weather | **NONE** |
| `sim_runtime` | `simulation/clock/`, `scheduler/`, `runtime/`, `replay/` | 11-phase deterministic scheduler, multi-rate step loop, lifecycle controller, replay | **NONE** |
| `sim_sensors` | `sensors/` | Camera math/distortion, LiDAR, Radar, IMU, GNSS, Ultrasonic, GT, `StreamDescriptor` | **NONE** |
| `sim_io` | `interfaces/` | POSIX SHM `BufferLeasePool`, UDS/TCP wire protocol, Server/Client SDK, HIL, ROS 2 CDR, dynamic CUDA `OPAQUE_FD` interop | **NONE** (CUDA via `dlopen` only) |
| `sim_viz` | `interfaces/viz/` | Zero-ROS visualization stack: chunked MCAP v1.0 writer, Foxglove WebSocket server (Lichtblick), loopback-secured Web Control Console | **NONE** |
| `gs_sim_c_api` | `interfaces/c_api/` | **Always `SHARED`** (`libgs_sim_c_api.so.1.0.0`), stable C11/C++14 ABI (`gs_sim_c_api.cpp` compiled exclusively here) | **NONE** |
| `sim_gpu` | `engine/rhi/vulkan/`, `engine/scene/`, `engine/shaders/`, `engine/renderer/` | Headless Vulkan 1.3 RHI, VMA 3.0.1, 13 SPIR-V shaders, `.gstex` BC5/BC7 4:1 GPU upload, `MapStreamingSceneBridge` BLAS streaming, BLAS/TLAS + `GL_EXT_ray_query` photoreal PT + GPU LiDAR/Radar, fast raster, DDGI/SHaRC + per-camera SVGF, ACES ISP | **Vulkan 1.3 headless only** (NO X11/Wayland) |
| `sim_app_nogpu_lib` / `gs_sim_nogpu` | `app/` | Strictly CPU/no-GPU engine binary | **NONE** |
| `sim_app_lib` / `gs_sim_server` | `app/` | Full engine binary (`GS_ENABLE_VULKAN=1` when `sim_gpu` built) | `sim_gpu` only |
| `gs_sim_client`, `gs_sim_hil_receiver`, `gs_sim_viz_bridge` | `app/` | Standalone cross-process UDS/TCP client, HIL receiver & Lichtblick/MCAP visualization bridge CLIs | **NONE** |
| `map_converter`, `asset_compiler` | `tools/map_converter/`, `tools/asset_compiler/` | Offline OpenDRIVE converter & meshoptimizer/LOD/`.gstex` BC5-BC7 asset compiler | **NONE** |
| Python toolchain | `tools/asset_manager/`, `map_generator/`, `map_validator/`, `blender/`, `agent_refiner/`, `vehicle_calibration/`, `benchmark/` | Asset lock/sync, L2 map orchestration, validation, Blender 4.0 M3 rendering, vendor-agnostic AI Agent scene refinement, vehicle `.tir` calibration, CARLA A/B harness | Blender headless (optional) |

---

## 2. Hard Architectural Invariants (DO NOT VIOLATE)

### 2.1 Zero-GPU, Headless Boundary & Visualization Security Defaults
- **NEVER** link Vulkan, CUDA, X11, Wayland, GLFW, or SDL into `sim_core`, `sim_assets`, `sim_collision`, `sim_world`, `sim_runtime`, `sim_sensors`, `sim_io`, `sim_viz`, `gs_sim_c_api`, `sim_app_nogpu_lib`, `gs_sim_nogpu`, `gs_sim_client`, `gs_sim_hil_receiver`, `gs_sim_viz_bridge`, `map_converter`, or `asset_compiler`.
- CUDA external memory interop in `interfaces/cuda/cuda_external_interop.cpp` MUST stay runtime-loaded via `dlopen("libcuda.so.1")` — never add link-time `-lcuda` or `-lcudart`.
- `sim_gpu` MUST remain **strictly headless** (no `VK_KHR_surface` / X11 / Wayland swapchain requirements) and pass on Mesa Lavapipe (`llvmpipe`).
- **`gs_sim_viz_bridge` security defaults**: WebSocket and Web Control Console servers MUST bind to `127.0.0.1` by default (`--bind`), support `--auth-token` for `/api/*` endpoints, enforce `--mcap-dir` directory containment with path-traversal and symlink rejection, and support `--observer-only` (`ClientRole::kObserver`) so passive visualizers never steal stepping authority.

### 2.2 Public C ABI & C++14 Client Compatibility
- `interfaces/c_api/gs_sim_c_api.h` MUST remain valid **C11** and **strict C++14** (`-std=c++14`). Never expose STL types, C++17 syntax, or `gs::` internals in this header.
- `gs_sim_c_api` builds as a versioned shared library (`libgs_sim_c_api.so.1.0.0`) with `-fvisibility=hidden` and linker version script `interfaces/c_api/gs_sim_c_api.map`. Keep `interfaces/c_api/gs_sim_c_api.cpp` compiled exclusively in `gs_sim_c_api` (never duplicated in `sim_io`).
- Every new C API function MUST be annotated with `GS_SIM_API` and added to `interfaces/c_api/gs_sim_c_api.map`.
- Verify zero C++ symbol leakage after any C ABI edit (`nm -D --defined-only build/interfaces/libgs_sim_c_api.so` must show **only** `gs_sim_*` symbols, zero `_Z*` symbols).
- `test_cpp14_client` links dynamically against `gs_sim_c_api` and compiles with strict C++14; it must always pass.

### 2.3 Determinism, Physics Tiering & ODR Safety
- Use exact `RationalTime` for all simulation timestamps and scheduling; never accumulate floating-point `dt` in scheduler clocks.
- Preserve the 11-phase same-timestamp `ExecutionPhase` order in `simulation/scheduler/`.
- **Jolt Physics sole backend**: `sim_collision` uses **Jolt Physics v5.2.0** as the sole rigid-body/collision solver backend behind `IPhysicsBackend`, wired directly into `SimEngineApp` with Stage `03 -> 04` `proposed_states` commit (no legacy parallel solver divergence).
- **Ego vs NPC tiered dynamics rule**: The **Ego** vehicle executes high-fidelity dynamics (calibrated 14-DOF vehicle model with Pacejka `.tir` tire parameters or hardened FMI 2.0 `.fmu` co-simulation wired with terrain/ground query and Jolt contact queries), whereas **NPC** actors MUST remain on tiered LOD kinematic/simplified dynamics (`NpcLodManager`) so traffic density never starves the 14-DOF Ego / HIL real-time budget.
- Maintain **single pose writer** semantics: sensors read frozen world snapshots only and never mutate simulation state.
- On `Reset`, retire/invalidate active `BufferLease` handles cleanly so stale SHM leases cannot corrupt new episodes.
- Keep `sim_sensors`'s `StreamDescriptor` separate from `sim_io`'s `IoStreamDescriptor` to avoid C++ ODR collisions.

### 2.4 Vulkan Shaders, Single-Path `.gstex` BC5/BC7 & Third-Party Header Isolation
- All **13** GLSL shaders under `engine/shaders/` are compiled offline to SPIR-V during CMake build using `glslangValidator -V` (see `engine/rhi/vulkan/CMakeLists.txt`). After editing any `.comp`/`.vert`/`.frag` shader, rebuild so `.spv` binaries regenerate.
- **Single-path `.gstex` BC5/BC7 texture pipeline**: Compiled material/map textures MUST follow the unified single-path `.gstex` BC5 (normal maps) / BC7 (sRGB albedo & linear ORM/roughness) pure-CPU codec + 4:1 GPU block-compressed upload pipeline without maintaining duplicate uncompressed runtime texture code paths.
- Keep `#define STB_IMAGE_STATIC` isolated in both `engine/assets/texture_loader.cpp` and `engine/renderer/raytracing/photoreal_vulkan_renderer.cpp` so `stb_image` symbols do not collide across translation units or shared library boundaries.
- Root `CMakeLists.txt` sets `CMAKE_CXX_STANDARD 17`, `CMAKE_CXX_EXTENSIONS OFF`, `CMAKE_POSITION_INDEPENDENT_CODE ON`, `BUILD_SHARED_LIBS OFF` (default static internal libraries), and applies `-Wall -Wextra` to all GS-Sim targets (excluding third-party `FetchContent` JoltPhysics). Both `-DBUILD_SHARED_LIBS=OFF` and `-DBUILD_SHARED_LIBS=ON` must build cleanly.

### 2.5 External Asset Repository Separation
- Large PBR textures, 2K HDRIs, and GLB assets are stored in the separate private repository `GraySnail/gs-sim-assets` and pinned in [`assets.lock.json`](assets.lock.json).
- `asset_library/` is gitignored. **NEVER** commit binary assets under `asset_library/` into `gs-sim`.
- To fetch or verify assets:
  ```bash
  python3 tools/asset_manager/sync_assets.py
  python3 tools/asset_manager/sync_assets.py --verify-only
  ```

### 2.6 Blender 4.0.2 + pyenv Isolation & Vendor-Agnostic AI Agent Refinement
- Ubuntu's `/usr/bin/blender` links system Python 3.12 and requires apt package `python3-numpy` for `io_scene_gltf2`.
- When invoking Blender from a `pyenv` Python environment, keep the `PATH` / `PYTHON*` sanitization in `tools/blender/generate_map.py` (`_ensure_blender_system_python_paths`) and `tests/test_blender_m3.py` (`_clean_blender_env`) so pyenv's `_ctypes` ABI does not conflict with Blender's embedded Python.
- Offline 3D map refinement lives in `tools/agent_refiner/` (see [`docs/ai-agent-blender-map-pipeline.md`](docs/ai-agent-blender-map-pipeline.md)) and MUST remain vendor-agnostic via `AgentProposerBackend` (`callable`, `generic_cli`, `frozen_replay`) with strict L2-05 5-action allowlist enforcement.

---

## 3. Standard Build, Test & Audit Commands

### Configure & Build
```bash
# Default build (static internal libs + shared libgs_sim_c_api.so)
cmake -B build -G Ninja
cmake --build build -j"$(nproc)"

# Shared internal libraries build check
cmake -B build_shared -G Ninja -DBUILD_SHARED_LIBS=ON
cmake --build build_shared -j"$(nproc)"

# Strictly No-GPU build check
cmake -B build_nogpu -G Ninja -DGS_BUILD_GPU=OFF
cmake --build build_nogpu -j"$(nproc)"
```

### Run Tests
```bash
# All C++ CTest suites (must run with repo root as WORKING_DIRECTORY, configured in tests/CMakeLists.txt)
ctest --test-dir build --output-on-failure

# All Python toolchain / L2 pipeline / Blender M3 tests
GS_TOOLS_BIN_DIR=build/tools python3 -m unittest -v \
  tests/test_toolchain.py \
  tests/test_l2_pipeline.py \
  tests/test_blender_m3.py
```

### Local NVIDIA RTX Hardware Verification
```bash
# One-click Ubuntu 24.04 + NVIDIA RTX (e.g. RTX 3060 12 GB) hardware verification script
./scripts/verify_rtx_gpu.sh
```

### Architecture & ABI Audits
```bash
# 1. Verify ZERO Vulkan/CUDA/X11/Wayland linkage on non-GPU binaries
for bin in build/app/gs_sim_nogpu build/app/gs_sim_client build/app/gs_sim_hil_receiver \
           build/app/gs_sim_viz_bridge build/tools/map_converter build/tools/asset_compiler \
           build/interfaces/libgs_sim_c_api.so; do
  [ -e "$bin" ] || continue
  echo "=== $bin ==="
  ldd "$bin" | grep -iE "vulkan|cuda|x11|wayland" && exit 1 || echo "OK (zero GPU/window deps)"
done

# 2. Verify C ABI exports only gs_sim_* symbols (zero C++ _Z* symbols)
nm -D --defined-only build/interfaces/libgs_sim_c_api.so | grep -E " _Z" && exit 1 || echo "OK (clean C ABI)"

# 3. Verify asset library matches assets.lock.json
python3 tools/asset_manager/sync_assets.py --verify-only
```

---

## 4. Coding & Delivery Checklist

Before finishing a change:
1. Run `cmake --build build -j"$(nproc)"` with zero new warnings (`-Wall -Wextra`).
2. Run `ctest --test-dir build --output-on-failure` and relevant Python tests.
3. If modifying CMake targets, `interfaces/`, or `app/`, run the `ldd` zero-GPU audit (including `gs_sim_viz_bridge`) and `nm` C ABI audit above.
4. If modifying visual rendering shaders or assets, visually inspect rendered frames (`--dump-frames`) across `day` / `wet` / `sunset` presets.
5. Keep [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md) and [`README.md`](README.md) in sync when adding new subsystems, CLI flags, or design items.
