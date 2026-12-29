# GS-Sim — Linux / Vulkan 1.3 自动驾驶仿真引擎

GS-Sim 是一个面向自动驾驶研发、闭环感知/规控验证与硬件在环（HIL）测试的高性能 **Linux + C++17 + Vulkan 1.3** 仿真引擎，提供确定性多频调度运行时、无头（Headless）照片级光线追踪/光栅化混合渲染器、5 域统一物理材质体系、多传感器仿真、OpenDRIVE/OpenSCENARIO 支持以及完整的离线地图与资产工具链。

- 详细模块设计文档：[`docs/`](docs/)（主方案见 [`docs/sim-engine-design.md`](docs/sim-engine-design.md)）
- 功能实现与验收清单：[`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md)
- AI 编程协作与架构约束指南：[`AGENTS.md`](AGENTS.md)

---

## 核心特性

- **确定性多频运行时（`sim_core`, `sim_runtime`）**
  - 基于精确有理数时钟 `RationalTime`（无浮点累积误差）与 11 阶段同时间戳确定性执行序 `ExecutionPhase`。
  - 支持 `SYNCHRONOUS`、`REAL_TIME`、`FAST` 三种步进模式，提供状态快照（Snapshot）、回放（Replay）、可观测指标导出（`MetricsRegistry`）与 `Reset` 生命周期管理。
- **世界模型、动力学与场景系统（`sim_world`, `sim_collision`）**
  - 右手坐标系（EN-U / ISO 8855）、OpenDRIVE 道路拓扑查询、动力学/运动学车辆模型与闭环控制器。
  - 可插拔物理后端（`IPhysicsBackend` + 内置确定性碰撞/射线检测）。
  - OpenSCENARIO `.xosc` 解析器、状态机触发器与 `EsminiCompatibleAdapter`。
- **无头 Vulkan 1.3 照片级渲染（`sim_gpu`）**
  - 无需 X11/Wayland 桌面环境，支持硬件 GPU 与 Mesa Lavapipe（`llvmpipe`）软件 Vulkan 1.3 无头运行。
  - 双质量管线：`fast` 实时多视角光栅化管线 + `photoreal` 多反弹路径追踪管线（`VK_KHR_acceleration_structure` + `GL_EXT_ray_query` + VMA 3.0.1 + 3 级 DDGI + A-Trous 双边降噪 + Bloom + ACES ISP）。
  - 支持 `day` / `wet` / `sunset` / `night` 天气与光照预设、2K 纯天空 HDRI 与 2K PBR 材质贴图。
- **传感器与 5 域统一物理材质（`sim_sensors`, `sim_assets`）**
  - Camera（针孔 / 鱼眼畸变）、LiDAR（机械式/固态扫描、强度/回波）、Radar（多普勒/RCS）、IMU、GNSS、Ultrasonic 及 GT 真值输出。
  - 光学、激光雷达、毫米波雷达、超声波、摩擦/动力学 5 域统一物理材质与 `libmeshoptimizer` Meshlet / LOD 编译管线。
- **跨进程 Server-Client、HIL 与生态互操作（`sim_io`, `gs_sim_c_api`）**
  - Linux `AF_UNIX` UDS + POSIX 共享内存零拷贝帧环（`BufferLease`）与 TCP 回环协议。
  - 独立版本化共享 C ABI 动态库 `libgs_sim_c_api.so.1.0.0`（隐藏全部内部 C++ 符号，仅导出 20 个 `gs_sim_*` 符号，支持 C11 / C++14 / Python `ctypes` 接入）。
  - 支持 ROS 2 / DDS CDR 桥接与 CUDA `VK_KHR_external_memory_fd`（`OPAQUE_FD`）外部内存动态互操作。
- **资产代码分离与离线地图工具链（`tools/`）**
  - 二进制 PBR / HDRI / GLB 资产托管在独立私有仓库 [`GraySnail/gs-sim-assets`](https://github.com/GraySnail/gs-sim-assets)，通过 [`assets.lock.json`](assets.lock.json) 与 [`tools/asset_manager/sync_assets.py`](tools/asset_manager/sync_assets.py) 按版本与 SHA-256 锁定同步。
  - 提供 C++ `map_converter` / `asset_compiler` 与 Python L2 地图编排器、校验器、Blender 4.0 无头渲染（M3）及 CARLA A/B 基准测试框架。

---

## 仓库目录结构

```text
gs-sim/
├── app/                   # CLI 入口（gs_sim_server, gs_sim_nogpu, gs_sim_client, gs_sim_hil_receiver）
├── docs/                  # 22 份系统架构、子模块设计方案与示例配置
├── engine/
│   ├── core/              # 基础类型、RationalTime、事件总线、配置与指标（sim_core）
│   ├── assets/            # 资产元数据、流式加载与 5 域物理材质（sim_assets）
│   ├── materials/         # PBR 与多物理域材质定义
│   ├── streaming/         # 资产分块流式管理
│   ├── rhi/vulkan/        # Vulkan 1.3 RHI、光追加速结构、VMA 分配器（sim_gpu）
│   ├── renderer/          # Fast 光栅化与 Photoreal 路径追踪渲染器
│   ├── scene/             # 场景图、相机/天气预设与程序化高精几何
│   └── shaders/           # GLSL 着色器（编译期经 glslangValidator 编译为 SPIR-V）
├── simulation/
│   ├── collision/         # 几何碰撞、射线检测与可插拔物理接口（sim_collision）
│   ├── world/             # 世界状态、道路、车辆、控制、场景、天气与快照（sim_world）
│   └── runtime/           # 调度器、步进运行时与回放系统（sim_runtime）
├── sensors/               # Camera / LiDAR / Radar / IMU / GNSS / Ultrasonic / GT（sim_sensors）
├── interfaces/            # 共享内存、UDS/TCP、HIL、ROS 2 CDR、CUDA 互操作与 C ABI（sim_io, gs_sim_c_api）
├── tools/                 # map_converter, asset_compiler, sync_assets.py, Blender M3 与校验工具
├── examples/              # OpenSCENARIO (.xosc) 与运行配置示例
├── tests/                 # 16 个 C++ GTest 套件 + 3 个 Python unittest 套件
├── assets.lock.json       # 外部资产仓库版本与 SHA-256 锁文件
├── CMakeLists.txt         # 顶层 CMake 构建入口
├── IMPLEMENTATION_STATUS.md
└── AGENTS.md
```

---

## 环境依赖（Ubuntu 24.04 LTS）

建议使用 **Ubuntu 24.04 (x86_64)**、**GCC 13+**、**CMake >= 3.20**、**Ninja** 与 **Python 3.12**：

```bash
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  cmake ninja-build g++ pkg-config \
  libvulkan-dev vulkan-tools mesa-vulkan-drivers \
  glslang-tools spirv-tools \
  libglm-dev libyaml-cpp-dev nlohmann-json3-dev libgtest-dev \
  libstb-dev libmeshoptimizer-dev libvulkan-memory-allocator-dev \
  blender ffmpeg python3-pil python3-numpy
```

> **说明**：
> - 无物理 GPU 的 Linux 服务器/容器环境会自动使用 `mesa-vulkan-drivers` 提供的 **Lavapipe (`llvmpipe`)** Vulkan 1.3 软件驱动，完整支持 `VK_KHR_acceleration_structure` 与 `VK_KHR_ray_query`。
> - 若仅构建无 GPU 的纯规控/CI 节点（`-DGS_BUILD_GPU=OFF`），无需安装 Vulkan/Mesa/Blender 相关包。

---

## 快速开始

### 1. 同步外部资产库

`asset_library/` 已被 `.gitignore` 忽略。请使用锁文件从独立资产仓库 `GraySnail/gs-sim-assets` 拉取并校验全部 21 组资产（100 个文件，约 147 MB）：

```bash
# 拉取 assets.lock.json 锁定版本并做全量 SHA-256 校验
python3 tools/asset_manager/sync_assets.py

# 仅离线校验本地 asset_library/ 完整性
python3 tools/asset_manager/sync_assets.py --verify-only

# 如本地已有资产仓库克隆，可跳过远端拉取
python3 tools/asset_manager/sync_assets.py --repo-override /path/to/gs-sim-assets
```

### 2. 编译项目

默认配置为**内部库静态链接（`BUILD_SHARED_LIBS=OFF`）+ 独立共享 C ABI 动态库 `libgs_sim_c_api.so.1.0.0`**，兼顾运行期零依赖部署与外部客户端二进制 ABI 隔离：

```bash
# 标准构建（含 Vulkan GPU 渲染、离线 C++ 工具与全部测试）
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
# 1) 运行全部 16 个 C++ GTest / 集成测试（包含 strict C++14 客户端测试）
ctest --test-dir build --output-on-failure

# 2) 运行全部 28 个 Python 工具链 / L2 地图流水线 / Blender M3 测试
GS_TOOLS_BIN_DIR=build/tools python3 -m unittest -v \
  tests/test_toolchain.py \
  tests/test_l2_pipeline.py \
  tests/test_blender_m3.py
```

---

## 运行示例

### 1. 照片级 Vulkan 相机渲染（Photoreal Path Tracing）

```bash
# 晴天预设，8 SPP 路径追踪，导出前后相机帧（PPM）与性能指标
./build/app/gs_sim_server \
  --config docs/examples/run.yaml \
  --backend vulkan \
  --quality photoreal \
  --preset day \
  --rt-spp 8 \
  --steps 2 \
  --dump-frames /tmp/gs_render_day \
  --metrics-out /tmp/gs_render_day/metrics.json
```

支持的 `--preset` 预设：`day`（晴天）、`wet`（阴天湿滑路面）、`sunset`（黄昏）、`night`（夜间）。快速光栅化模式使用 `--quality fast`。

### 2. 零 GPU 确定性仿真与 1 km × 1 km 压力基准

```bash
# 严格零 Vulkan/CUDA 依赖的无头二进制
./build/app/gs_sim_nogpu --config docs/examples/run.yaml --steps 20

# 运行内置 1 km x 1 km 压力基准测试
./build/app/gs_sim_server --benchmark-stress
```

### 3. 跨进程 Server-Client 与 HIL 实时流

```bash
# 终端 1：启动 AF_UNIX UDS 服务端（默认支持 POSIX 共享内存零拷贝）
./build/app/gs_sim_server --serve-uds /tmp/gs_sim.sock --max-sessions 2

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

### 5. 离线地图转换与 Blender 无头渲染工具链

```bash
# OpenDRIVE -> 道路网格 / 地图包
./build/tools/map_converter --help
./build/tools/asset_compiler --help

# L2 地图流水线编排、校验与 Blender 4.0 无头视觉审查
python3 tools/map_generator/orchestrator.py --help
python3 tools/map_validator/validator.py --help
python3 tools/blender/generate_map.py --help
```

---

## 设计文档索引

| 文档 | 内容 |
| --- | --- |
| [`docs/sim-engine-design.md`](docs/sim-engine-design.md) | 总体架构与核心技术选型 |
| [`docs/project-structure.md`](docs/project-structure.md) | 目录划分、模块边界与依赖约束 |
| [`docs/simulation-runtime.md`](docs/simulation-runtime.md) | 多频确定性调度、11 阶段执行序与回放 |
| [`docs/rendering-architecture.md`](docs/rendering-architecture.md) | Vulkan 1.3 无头渲染、光追、DDGI 与后处理 |
| [`docs/sensor-system.md`](docs/sensor-system.md) | Camera / LiDAR / Radar / IMU / GNSS / Ultrasonic 模型 |
| [`docs/physical-material.md`](docs/physical-material.md) | 5 域统一物理材质体系 |
| [`docs/server-client.md`](docs/server-client.md) | 跨进程协议、共享内存零拷贝与版本化 C ABI |
| [`docs/hil-architecture.md`](docs/hil-architecture.md) | 实时硬件在环（HIL）流水线与时延预算 |
| [`docs/asset-library.md`](docs/asset-library.md) / [`docs/asset-specification.md`](docs/asset-specification.md) | 通用资产规范、预算表与资产管理 |
| [`docs/codex-blender-map-pipeline.md`](docs/codex-blender-map-pipeline.md) | L2/M3 自动化地图生成与 Blender 无头审核流水线 |
| [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md) | 全量设计项实现状态与验收记录 |
