# GS-Sim — Linux / Vulkan 1.3 自动驾驶仿真引擎

GS-Sim 是一个面向自动驾驶研发、闭环感知/规控验证与硬件在环（HIL）测试的高性能 **Linux + C++17 + Vulkan 1.3** 仿真引擎，提供确定性多频调度运行时、无头（Headless）照片级光线追踪/光栅化混合渲染器、5 域统一物理材质体系、Jolt Physics + 14 自由度标定车辆动力学、GPU 加速 LiDAR/Radar 仿真、MCAP/Lichtblick 可视化桥接以及厂商无关的 AI Agent 离线地图与资产工具链。

- 详细模块设计文档：[`docs/`](docs/)（主方案见 [`docs/sim-engine-design.md`](docs/sim-engine-design.md)）
- 功能实现与验收清单：[`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md)
- AI 编程协作与架构约束指南：[`AGENTS.md`](AGENTS.md)

---

## 核心特性

- **确定性多频运行时（`sim_core`, `sim_runtime`）**
  - 基于精确有理数时钟 `RationalTime`（无浮点累积误差）与 11 阶段同时间戳确定性执行序 `ExecutionPhase`。
  - 支持 `SYNCHRONOUS`、`REAL_TIME`、`FAST` 三种步进模式，提供状态快照（Snapshot）、回放（Replay）、可观测指标导出（`MetricsRegistry`）与 `Reset` 生命周期管理。
- **世界模型、Jolt Physics 物理与分级车辆动力学（`sim_world`, `sim_collision`）**
  - 右手坐标系（ENU / ISO 8855）、OpenDRIVE 道路拓扑查询与 OpenSCENARIO `.xosc` 解析器 / `EsminiCompatibleAdapter`。
  - **Jolt Physics** 作为 `sim_collision` 唯一物理/碰撞求解后端（`IPhysicsBackend`），保障刚体接触、连续碰撞与多速率射线查询的确定性。
  - **主车（Ego）vs NPC 分级动力学**：主车支持经实车标定的 **14-DOF 车辆动力学**（加载 Pacejka `.tir` 轮胎参数文件）及 **FMI 2.0 `.fmu` 联合仿真**，并配套 `calibrate_vehicle.py` 参数辨识工具；交通流 NPC 采用分级 LOD 运动学/简化动力学，确保大规模场景与 HIL 实时帧预算。
- **无头 Vulkan 1.3 照片级渲染与单路径 BC5/BC7 纹理管线（`sim_gpu`）**
  - 无需 X11/Wayland 桌面环境，支持 NVIDIA RTX 硬件光追 GPU 与 Mesa Lavapipe（`llvmpipe`）软件 Vulkan 1.3 无头运行。
  - 双质量管线：`fast` 实时多视角光栅化管线 + `photoreal` 多反弹路径追踪管线（`VK_KHR_acceleration_structure` + `GL_EXT_ray_query` + VMA 3.0.1 + 3 级 DDGI / SHaRC 多相机共享辐射缓存 + A-Trous 双边降噪 + Bloom + ACES ISP）。
  - **统一单路径 BC5/BC7 原生块压缩纹理**：法线贴图使用 BC5，反照率（sRGB）与 ORM/粗糙度使用 BC7，消除未压缩冗余运行时分支并显著降低显存占用。
  - 支持 `day` / `wet` / `sunset` / `night` 天气与光照预设、2K 纯天空 HDRI 与 2K PBR 材质贴图。
- **GPU 加速多传感器与 5 域统一物理材质（`sim_sensors`, `sim_assets`）**
  - Camera（针孔 / 190° 鱼眼畸变）、**GPU 硬件光追 LiDAR / 毫米波 Radar**（基于共享 TLAS `GL_EXT_ray_query`，支持 `.pcd` 点云导出 `--dump-lidar`、强度/多回波/多普勒/RCS）、IMU、GNSS、Ultrasonic 及 GT 真值输出。
  - 光学、激光雷达、毫米波雷达、超声波、摩擦/动力学 5 域统一物理材质与 `libmeshoptimizer` Meshlet / LOD 编译管线。
- **跨进程 Server-Client、HIL、可视化桥接与生态互操作（`sim_io`, `gs_sim_c_api`, `gs_sim_viz_bridge`）**
  - Linux `AF_UNIX` UDS + POSIX 共享内存零拷贝帧环（`BufferLease`）与 TCP 回环协议。
  - **`gs_sim_viz_bridge`**：严格零 GPU 依赖的可视化与录包桥接服务，支持导出标准 **MCAP (`.mcap`)** 录包并对接 **Lichtblick** / Web Console 进行多相机、点云与车辆状态可视化回放。
  - 独立版本化共享 C ABI 动态库 `libgs_sim_c_api.so.1.0.0`（隐藏全部内部 C++ 符号，仅导出 `gs_sim_*` 符号，支持 C11 / C++14 / Python `ctypes` 接入）。
  - 支持 ROS 2 / DDS CDR 桥接与 CUDA `VK_KHR_external_memory_fd`（`OPAQUE_FD`）外部内存动态互操作。
- **资产代码分离与厂商无关 AI Agent 离线地图工具链（`tools/`）**
  - 二进制 PBR / HDRI / GLB 资产托管在独立私有仓库 [`GraySnail/gs-sim-assets`](https://github.com/GraySnail/gs-sim-assets)，通过 [`assets.lock.json`](assets.lock.json) 与 [`tools/asset_manager/sync_assets.py`](tools/asset_manager/sync_assets.py) 按版本与 SHA-256 锁定同步。
  - 提供 C++ `map_converter` / `asset_compiler` 与 Python L2 地图编排器、校验器、Blender 4.0 无头渲染（M3）、厂商无关 AI Agent 精修护栏（[`tools/agent_refiner/`](tools/agent_refiner/)，支持 `callable` / `generic_cli` / `frozen_replay`）、车辆参数标定脚本与 CARLA A/B 基准测试框架。

---

## 仓库目录结构

```text
gs-sim/
├── app/                   # CLI 入口（gs_sim_server, gs_sim_nogpu, gs_sim_client, gs_sim_hil_receiver, gs_sim_viz_bridge）
├── docs/                  # 系统架构、子模块设计方案与示例配置
├── engine/
│   ├── core/              # 基础类型、RationalTime、事件总线、配置与指标（sim_core）
│   ├── assets/            # 资产元数据、单路径 BC5/BC7 纹理、流式加载与 5 域物理材质（sim_assets）
│   ├── materials/         # PBR 与多物理域材质定义
│   ├── streaming/         # 资产分块流式管理
│   ├── rhi/vulkan/        # Vulkan 1.3 RHI、光追加速结构、VMA 分配器（sim_gpu）
│   ├── renderer/          # Fast 光栅化、Photoreal 路径追踪、SHaRC/DDGI 与 GPU LiDAR/Radar 渲染器
│   ├── scene/             # 场景图、相机/天气预设与程序化高精几何
│   └── shaders/           # GLSL 着色器（编译期经 glslangValidator 编译为 SPIR-V）
├── simulation/
│   ├── collision/         # Jolt Physics 唯一物理后端、几何碰撞与射线检测（sim_collision）
│   ├── world/             # 世界状态、道路、14-DOF/.tir/FMU 主车动力学、NPC 分级动力学、场景、天气与快照（sim_world）
│   └── runtime/           # 调度器、步进运行时与回放系统（sim_runtime）
├── sensors/               # Camera / LiDAR / Radar / IMU / GNSS / Ultrasonic / GT（sim_sensors）
├── interfaces/            # 共享内存、UDS/TCP、HIL、MCAP、ROS 2 CDR、CUDA 互操作与 C ABI（sim_io, gs_sim_c_api）
├── tools/                 # map_converter, asset_compiler, sync_assets.py, agent_refiner, Blender M3, 车辆标定与校验工具
├── scripts/               # 本地硬件一键验收脚本（verify_rtx_gpu.sh）
├── examples/              # OpenSCENARIO (.xosc) 与运行配置示例
├── tests/                 # C++ GTest 套件 + Python unittest 套件
├── assets.lock.json       # 外部资产仓库版本与 SHA-256 锁文件
├── CMakeLists.txt         # 顶层 CMake 构建入口
├── IMPLEMENTATION_STATUS.md
└── AGENTS.md
```

---

## 环境依赖（Ubuntu 24.04 LTS）

建议使用 **Ubuntu 24.04 (x86_64)**、**GCC 13+**、**CMake >= 3.20**、**Ninja** 与 **Python 3.12**：

### 硬件 NVIDIA RTX 显卡（Ubuntu 24.04 推荐最小依赖）

```bash
sudo apt-get update
sudo apt-get install -y \
  cmake ninja-build g++ pkg-config \
  vulkan-tools libvulkan-dev glslang-tools spirv-tools \
  libglm-dev libyaml-cpp-dev nlohmann-json3-dev libgtest-dev \
  libstb-dev libmeshoptimizer-dev libvulkan-memory-allocator-dev \
  python3-pil python3-numpy
```

> **说明**：
> - 配备 NVIDIA RTX 显卡（如 **RTX 3060 12 GB** / RTX 40xx / RTX 50xx）的本地机器只需上述核心包与官方 NVIDIA 驱动，并可直接运行 `./scripts/verify_rtx_gpu.sh --install-deps` 一键安装依赖并完成全量实机验证。
> - **无物理 GPU 的云端/CPU 环境**：额外安装 `mesa-vulkan-drivers`，系统会自动通过 **Lavapipe (`llvmpipe`)** 提供完整的软件 Vulkan 1.3 光追支持。
> - **离线 Blender M3 制图工具链（可选）**：如需运行 `tools/blender/generate_map.py` 与 `tests/test_blender_m3.py`，额外安装 `blender ffmpeg`。
> - 若仅构建纯 CPU 规控/CI 节点（`-DGS_BUILD_GPU=OFF`），无需安装 Vulkan/Mesa/Blender 相关包。

---

## 快速开始

### 1. 同步外部资产库

`asset_library/` 已被 `.gitignore` 忽略。请使用锁文件从独立资产仓库 `GraySnail/gs-sim-assets` 拉取并校验全部锁定资产（脚本会自动检测当前仓库 `origin` 协议并在 SSH / HTTPS 之间无交互回退）：

```bash
# 拉取 assets.lock.json 锁定版本并做全量 SHA-256 校验（支持 SSH 自动回退）
python3 tools/asset_manager/sync_assets.py

# 仅离线校验本地 asset_library/ 完整性
python3 tools/asset_manager/sync_assets.py --verify-only

# 如需显式指定 SSH 地址或本地资产仓库克隆路径
python3 tools/asset_manager/sync_assets.py --repo-override git@github.com:GraySnail/gs-sim-assets.git
```

### 2. 编译项目

默认配置为**内部库静态链接（`BUILD_SHARED_LIBS=OFF`）+ 独立共享 C ABI 动态库 `libgs_sim_c_api.so.1.0.0`**，兼顾运行期零依赖部署与外部客户端二进制 ABI 隔离：

```bash
# 标准构建（含 Vulkan GPU 渲染、Jolt Physics、离线 C++ 工具与全部测试）
cmake -B build -G Ninja
cmake --build build -j"$(nproc)"
```

常用构建选项：

| CMake 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `-DBUILD_SHARED_LIBS=ON` | `OFF` | 将内部库也编译为 `.so` 动态库，适合日常高频增量开发 |
| `-DGS_BUILD_GPU=OFF` | `ON` | 关闭 `sim_gpu`，构建纯 CPU / 零 Vulkan 依赖环境 |
| `-DGS_BUILD_TOOLS=OFF` | `ON` | 跳过离线 C++ 工具（`map_converter`、`asset_compiler`） |
| `-DGS_BUILD_TESTS=OFF` | `ON` | 跳过 GTest 单元测试目标 |

### 3. 运行测试套件

```bash
# 1) 运行全部 C++ GTest / 集成测试（包含 strict C++14 客户端测试）
ctest --test-dir build --output-on-failure

# 2) 运行全部 Python 工具链 / L2 地图流水线 / Blender M3 测试
GS_TOOLS_BIN_DIR=build/tools python3 -m unittest -v \
  tests/test_toolchain.py \
  tests/test_l2_pipeline.py \
  tests/test_blender_m3.py
```

### 4. 本地 Ubuntu 24.04 + NVIDIA RTX 3060 (12 GB) 一键硬件验收

在本地配备 NVIDIA RTX 显卡的 Ubuntu 24.04 主机上，可直接执行：

```bash
./scripts/verify_rtx_gpu.sh
```

脚本会自动检测真实 NVIDIA Vulkan ICD（避免静默回退到 `llvmpipe`，如需在纯软件环境试跑可追加 `--allow-software`）、同步锁定资产、Release 编译、运行全量 CTest（覆盖硬件光追、SHaRC 多相机、原生 BC5/BC7、GPU LiDAR/Radar、Jolt + 14-DOF/FMU 及 CUDA `OPAQUE_FD` 互操作）、执行 1080p `day`/`wet`/`sunset` 照片级渲染（含 `--dump-frames` 与 `--dump-lidar`）及压力基准测试，并将汇总报告写入 `/tmp/gs_sim_rtx3060_report/summary.json`。

---

## 运行示例

### 1. 照片级 Vulkan 相机与 GPU LiDAR/Radar 渲染

```bash
# 晴天预设，8 SPP 路径追踪，导出前后相机帧（PPM/PNG）、LiDAR 点云（.pcd）与性能指标
./build/app/gs_sim_server \
  --config docs/examples/run.yaml \
  --backend vulkan \
  --quality photoreal \
  --preset day \
  --rt-spp 8 \
  --steps 2 \
  --dump-frames /tmp/gs_render_day \
  --dump-lidar /tmp/gs_render_day/lidar \
  --metrics-out /tmp/gs_render_day/metrics.json
```

支持的 `--preset` 预设：`day`（晴天）、`wet`（阴天湿滑路面）、`sunset`（黄昏）、`night`（夜间）。快速光栅化模式使用 `--quality fast`。

### 2. 零 GPU 确定性仿真与 1 km × 1 km 压力基准

```bash
# 严格零 Vulkan/CUDA 依赖的无头二进制（Jolt Physics + 14-DOF/.tir/FMU）
./build/app/gs_sim_nogpu --config docs/examples/run.yaml --steps 20

# 运行内置 1 km x 1 km 压力基准测试
./build/app/gs_sim_server --benchmark-stress
```

### 3. 跨进程 Server-Client、HIL 与 Lichtblick / MCAP 可视化桥接

```bash
# 终端 1：启动 AF_UNIX UDS 服务端（默认支持 POSIX 共享内存零拷贝）
./build/app/gs_sim_server --serve-uds /tmp/gs_sim.sock --max-sessions 3

# 终端 2：同步闭环客户端步进并注入制动/转向控制
./build/app/gs_sim_client \
  --uds /tmp/gs_sim.sock \
  --config docs/examples/run.yaml \
  --steps 5 \
  --brake 0.4 --steer 0.05

# 终端 3：HIL 实时接收端验证
./build/app/gs_sim_hil_receiver \
  --uds /tmp/gs_sim.sock \
  --config docs/examples/run.yaml \
  --steps 5 --realtime

# 终端 4：可视化桥接（导出 .mcap 或对接 Lichtblick / Web Console）
./build/app/gs_sim_viz_bridge --help
```

### 4. 使用 C ABI 动态库（C11 / C++14 / Python）

头文件位于 [`interfaces/c_api/gs_sim_c_api.h`](interfaces/c_api/gs_sim_c_api.h)，编译产物位于 `build/interfaces/libgs_sim_c_api.so.1.0.0`：

```bash
# 验证仅导出 gs_sim_* 稳定 C 符号（零 C++ ABI 泄漏）
nm -D --defined-only build/interfaces/libgs_sim_c_api.so
```

```python
import ctypes
lib = ctypes.CDLL("./build/interfaces/libgs_sim_c_api.so.1")
print(lib.gs_sim_c_api_version())
```

### 5. 离线地图、厂商无关 AI Agent 精修与车辆标定工具链

```bash
# OpenDRIVE -> 道路网格 / 地图包（含 BC5/BC7 与 meshoptimizer LOD）
./build/tools/map_converter --help
./build/tools/asset_compiler --help

# L2 地图流水线编排、校验、Blender 4.0 无头渲染与厂商无关 AI Agent 精修护栏
python3 tools/map_generator/orchestrator.py --help
python3 tools/map_validator/validator.py --help
python3 tools/blender/generate_map.py --help
python3 tools/agent_refiner/refiner.py emit-schema

# 14-DOF 车辆与 .tir 轮胎参数标定
python3 tools/vehicle_calibration/calibrate_vehicle.py --help
```

---

## 设计文档索引

| 文档 | 内容 |
| --- | --- |
| [`docs/sim-engine-design.md`](docs/sim-engine-design.md) | 总体架构与核心技术选型 |
| [`docs/project-structure.md`](docs/project-structure.md) | 目录划分、模块边界与依赖约束 |
| [`docs/simulation-runtime.md`](docs/simulation-runtime.md) | 多频确定性调度、11 阶段执行序与回放 |
| [`docs/rendering-architecture.md`](docs/rendering-architecture.md) | Vulkan 1.3 无头渲染、光追、DDGI/SHaRC、单路径 BC5/BC7 与后处理 |
| [`docs/sensor-system.md`](docs/sensor-system.md) | Camera / GPU LiDAR / Radar / IMU / GNSS / Ultrasonic 模型 |
| [`docs/physical-material.md`](docs/physical-material.md) | 5 域统一物理材质体系 |
| [`docs/physics-system.md`](docs/physics-system.md) | Jolt Physics 碰撞检测与局部求解 |
| [`docs/vehicle-control.md`](docs/vehicle-control.md) | 主车 14-DOF / `.tir` / FMI 2.0 `.fmu` 动力学与控制接口 |
| [`docs/server-client.md`](docs/server-client.md) | 跨进程协议、共享内存零拷贝与版本化 C ABI |
| [`docs/hil-architecture.md`](docs/hil-architecture.md) | 实时硬件在环（HIL）流水线与时延预算 |
| [`docs/asset-library.md`](docs/asset-library.md) / [`docs/asset-specification.md`](docs/asset-specification.md) | 通用资产规范、预算表与资产管理 |
| [`docs/ai-agent-blender-map-pipeline.md`](docs/ai-agent-blender-map-pipeline.md) | L2/M3 厂商无关 AI Agent 自动化地图生成、精修护栏与 Blender 无头审核流水线 |
| [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md) | 全量设计项实现状态与验收记录 |
