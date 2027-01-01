# GS-Sim — Linux / Vulkan 1.3 自动驾驶仿真引擎

GS-Sim 是一个面向自动驾驶研发、闭环感知/规控验证与硬件在环（HIL）测试的高性能 **Linux + C++17 + Vulkan 1.3** 仿真引擎，提供确定性多频调度运行时、无头（Headless）照片级光线追踪/光栅化混合渲染器、5 域统一物理材质体系、Jolt Physics + 14 自由度标定车辆动力学、GPU 加速 LiDAR/Radar 仿真、MCAP/Lichtblick 可视化桥接以及厂商无关的 AI Agent 离线地图与资产工具链。

- 详细模块设计文档：[`docs/`](docs/)（主方案见 [`docs/sim-engine-design.md`](docs/sim-engine-design.md)）
- 功能实现与验收清单：[`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md)
- AI 编程协作与架构约束指南：[`AGENTS.md`](AGENTS.md)

---

## 核心特性

- **确定性多频运行时与完整检查点（`sim_core`, `sim_runtime`）**
  - 基于 128 位防溢出精确有理数时钟 `RationalTime`（无浮点累积误差）、`timerfd`/`eventfd` 可中断单调时钟与 11 阶段同时间戳确定性执行序 `ExecutionPhase`。
  - 支持 `SYNCHRONOUS`、`REAL_TIME`（先节拍等待后执行）、`FAST` 三种步进模式，提供单遍共享位姿缓存、零拷贝 `SharedPayloadBuffer` 载荷移交、有界样本留存（`--max-retained-samples` / `--no-mock-camera-payloads` / `--qa-pixel-stats`）、完整确定性 `WorldCheckpoint`（含 14-DOF/FMU/控制/场景/交通 AI/调度器具名一次性回调与 FNV-1a 64 位状态摘要）以及有界 `ReplayLog` 逐帧校验。
- **世界模型、Jolt Physics 唯一后端、分级车辆动力学与自主交通流 AI（`sim_world`, `sim_collision`）**
  - 右手坐标系（ENU / ISO 8855）、OpenDRIVE 道路拓扑查询（含 `<paramPoly3>`、`-s`、交叉口 `contactPoint`）、实时信号灯视觉相位同步与 OpenSCENARIO `.xosc` 解析器 / `EsminiCompatibleAdapter`。
  - **Jolt Physics v5.2.0** 作为唯一物理与 BVH 射线查询后端（`IPhysicsBackend`），配备确定性 O(N log N) Sweep-and-Prune 宽相与无 GPU 异步 `CollisionChunkStreamer`（同时为 `gs_sim_server` 与 `gs_sim_nogpu` 流送地图静态碰撞网格），直连 `SimEngineApp` Stage `03 -> 04` `proposed_states` 提交。
  - **主车（Ego）vs NPC 分级动力学与 OpenDRIVE 交通流 AI**：主车支持经实车标定的 **14-DOF 车辆动力学**（无界世界高程 Z、3D `Rotation3d` 变换、Pacejka `.tir` 与 Jolt BVH 接地查询）及安全加固 **FMI 2.0 `.fmu` 联合仿真**（含 `CommitSolvedState`、地形查询与原生检查点序列化），配套 ISO 3888-2/4138/7401 `calibrate_vehicle.py` 标定工具（含真实 C++ 14-DOF 交叉验证）；NPC 交通流由 **`TrafficManager` + `OpenDriveTrafficMotionModel`**（弯曲车道 Frenet + IDM 跟驰 + MOBIL 换道 + 信号灯/路口遵守）与 O(N) 空间哈希 `NpcLodManager`（`40/20/10 Hz` 分层）驱动。
- **无头 Vulkan 1.3 照片级渲染与单路径多模式 `.gstex` BC5/BC7 纹理管线（`sim_gpu`）**
  - 无需 X11/Wayland 桌面环境，支持 `--gpu-index`/`--gpu-uuid` 多 GPU 选卡，兼容 NVIDIA RTX 硬件光追与 Mesa Lavapipe（`llvmpipe`）软件 Vulkan 1.3，离线编译全部 **13 个 SPIR-V 着色器**。
  - 2 帧在途流水线（`kMaxFramesInFlight = 2`）、逐相机渲染目标隔离、缓存描述符（稳态零写入）、按提交序号延迟回收（热路径零 `vkDeviceWaitIdle`）、BAR 安全 `VMA_MEMORY_USAGE_AUTO_PREFER_HOST` 暂存与 LRU 时域状态上限管理。
  - 双质量管线：`fast` 实时多视角光栅化管线 + `photoreal` 多反弹路径追踪管线（`GL_EXT_ray_query` + Analytic Light SSBO & **ReSTIR DI** 含逆反射标志 + 低差异 R2/Cranley-Patterson 采样 + 动态物体滚动快门 `GpuInstanceMotion` + 3 级环形 DDGI 动态 glTF 自发光/隧道遮蔽 + SHaRC 墓碑回收多相机辐射缓存 + 漫反射/镜面分离 SVGF 与 YCoCg 3×3 方差钳制/虚拟反射深度重投影/自适应 `sigma_z` À-Trous + GPU 计算 AE 归约 + Sim2Real GPU ISP 与任意宽度紧排 `NV12`/`YUV420`/`RGB24`/`RGBA32` 编码）。
  - **统一单路径 `.gstex` 多模式 BC5/BC7 原生块压缩纹理**：纯 CPU 多模式 BC7（Mode 1/3/5/6/7 编码 + 完整 Mode 0–7 解码 + AVX2 加速）与 BC5 法线编解码 + 4:1 原生 GPU 压缩上传与引用计数 Bindless 槽位回收。
  - 支持 `day` / `wet` / `sunset` / `night` 天气与光照预设（`--preset` / `--env-preset`）、2K 纯天空 HDRI 与 2K PBR 材质贴图。
- **GPU 加速多传感器与 5 域统一物理材质（`sim_sensors`, `sim_assets`）**
  - 完整相机投影模型套件（`Pinhole`、`BrownConrady`、`OpenCvFisheye`、`KannalaBrandt`、`FThetaCameraModel`、`MeiUnifiedCameraModel`、`VendorLutCameraModel` + `CreateCameraModel`）。
  - **统一共享 TLAS GPU 硬件光追 LiDAR / 毫米波 Radar**（`DEVICE_LOCAL` 工作缓冲 + GPU 原子流压缩回读）：LiDAR 支持 TLAS 对齐去畸变、动态 NPC 逐束畸变、雨雾 Mie 体散射杂波、湿路掠射镜面丢点、逆反射饱和测距偏移与光晕、Alpha-Masked 植被穿透及 `.pcd` v0.7 导出（`--dump-lidar`）；mmWave Radar 支持 3 弹射二面角/车底多径与双站可见性、Rayleigh/Weibull 斑点噪声、CFAR、MIMO 旁瓣、雨杂波、多普勒混叠、车轮/行人微多普勒展宽、立体角射线密度归一化与分辨率推导聚类。另有 6-DOF IMU、GNSS、Ultrasonic 及 3D GT 包围盒。
  - 光学、激光雷达、毫米波雷达、超声波、摩擦/动力学 5 域统一物理材质与 `libmeshoptimizer` Meshlet / LOD / `primitive_mappings.json` 编译管线。
- **锁分离并发 IPC、HIL、零 ROS 可视化桥接与生态互操作（`sim_io`, `sim_viz`, `gs_sim_c_api`, `gs_sim_viz_bridge`）**
  - 锁分离并发多客户端 `gs_sim_server`（`step_exec_mu`/`state_mu` 解耦 + 条件变量观察者泵），支持 `AF_UNIX` UDS（含 `SCM_RIGHTS` FD 传递）+ 零拷贝 POSIX `ShmRingChannel::Peek`/`Release`（每客户端有界池、背压与周期/崩溃/TTL 回收）、TCP 协议（`--tcp <host:port>`）与 `Checkpoint`/`RestoreCheckpoint` RPC。
  - HIL 流水线配备跨步持久化 `HilEdfSender`、Slab 池化 `HilFrameAssembler`、帧组完成即刻 `DeliveryAck` 与本机 `--prefer-shm` 模式。
  - **`sim_viz` / `gs_sim_viz_bridge`**：严格零 ROS / 零 GPU 依赖的可视化与录包桥接服务，支持纯 C++ 标准 **LZ4 Frame** 分块压缩 **MCAP v1.0**（`--mcap-compression`）、多相机/多传感器 **Foxglove WebSocket**（纯 CPU JPEG `foxglove.CompressedImage` `--image-format`/`--jpeg-quality`、BT.709 `NV12`/`YUV420`→RGB、3D GT 框、`CameraCalibration` 与标定 TF 四元数）与内置 Web 控制面板；默认绑定 `127.0.0.1`（`--bind`），支持 HTTP 与 WS 一致的 `--auth-token` 鉴权、`--mcap-dir` 目录隔离与 `--observer-only`。
  - 独立版本化共享 C ABI 动态库 `libgs_sim_c_api.so.1.0.0`（零 `_Z*` 符号泄漏，支持 C11 / C++14 / Python `ctypes`），完整暴露远程 UDS/TCP + SHM 接入与检查点 API（`gs_sim_client_connect_endpoint`、`gs_sim_client_poll_samples`、`gs_sim_client_checkpoint`、`gs_sim_client_restore_checkpoint`）。
  - 支持 ROS 2 / DDS CDR 分片 UDP 桥接与 Vulkan `OPAQUE_FD` + 时间线信号量 → UDS `SCM_RIGHTS` → CUDA（主上下文、`CUstream`、2D Mipmapped Array，运行时 `dlopen("libcuda.so.1")`）零拷贝互操作。
- **资产代码分离与厂商无关 AI Agent 离线地图工具链（`tools/`）**
  - 二进制 PBR / HDRI / GLB 资产托管在独立私有仓库 [`GraySnail/gs-sim-assets`](https://github.com/GraySnail/gs-sim-assets)，通过 [`assets.lock.json`](assets.lock.json) 与 [`tools/asset_manager/sync_assets.py`](tools/asset_manager/sync_assets.py) 按版本与 SHA-256 锁定同步（21 组资产 / 100 文件）。
  - 提供 C++ `map_converter`（双标线/斑马线/停止线/转向箭头/缝合路口坡裙/程序化 3D 路侧设施）与 `asset_compiler`（`--asset-library` 真实 1K/2K PBR `.gstex` 烘焙与 SHA-256 缓存），以及 Python L2 地图编排器、直接解析 `.gstex` 自相关的校验器、Blender 4.0 无头渲染（M3）、厂商无关 AI Agent 精修护栏（[`tools/agent_refiner/`](tools/agent_refiner/)）、ISO 车辆参数标定脚本与 CARLA A/B 基准测试框架。

---

## 仓库目录结构

```text
gs-sim/
├── app/                   # CLI 入口（gs_sim_server, gs_sim_nogpu, gs_sim_client, gs_sim_hil_receiver, gs_sim_viz_bridge）
├── docs/                  # 系统架构、子模块设计方案与示例配置
├── engine/
│   ├── core/              # 基础类型、RationalTime、事件总线、配置与指标（sim_core）
│   ├── assets/            # 资产元数据、纯 CPU .gstex BC5/BC7 纹理、流式加载与 5 域物理材质（sim_assets）
│   ├── materials/         # PBR 与多物理域材质定义
│   ├── streaming/         # 资产分块流式管理
│   ├── rhi/vulkan/        # Vulkan 1.3 RHI、光追加速结构、VMA 分配器（sim_gpu）
│   ├── renderer/          # Fast 光栅化、Photoreal 路径追踪、SHaRC/SVGF/DDGI、BLAS 流送与 GPU LiDAR/Radar
│   ├── scene/             # 场景图、相机/天气预设与程序化高精几何
│   └── shaders/           # 13 个 GLSL 着色器（编译期经 glslangValidator 编译为 SPIR-V）
├── simulation/
│   ├── collision/         # Jolt Physics v5.2.0 唯一物理后端、静态网格 BVH 与 Hermite CCD（sim_collision）
│   ├── world/             # 世界状态、道路、14-DOF/.tir/FMU 主车动力学、NPC 分级动力学、场景、天气与快照（sim_world）
│   └── runtime/           # 调度器、步进运行时、生命周期控制器与回放系统（sim_runtime）
├── sensors/               # Camera / LiDAR / Radar / IMU / GNSS / Ultrasonic / GT（sim_sensors）
├── interfaces/
│   ├── viz/               # 零 ROS / 零 GPU MCAP v1.0、Foxglove WS 与 Web 控制面板（sim_viz）
│   ├── c_api/             # 独立共享版本化 C ABI（gs_sim_c_api）
│   └── ...                # 共享内存、UDS/TCP、HIL、ROS 2 CDR、CUDA 互操作（sim_io）
├── tools/                 # map_converter, asset_compiler, sync_assets.py, agent_refiner, Blender M3, 车辆标定与校验工具
├── scripts/               # 本地硬件一键验收脚本（verify_rtx_gpu.sh）
├── examples/              # OpenSCENARIO (.xosc) 与运行配置示例
├── tests/                 # C++ GTest 套件（21 组）+ Python unittest 套件
├── assets.lock.json       # 外部资产仓库版本与 SHA-256 锁文件
├── CMakeLists.txt         # 顶层 CMake 构建入口（对 GS-Sim 目标启用 -Wall -Wextra）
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

# 仅离线校验本地 asset_library/ 完整性（含冗余文件检查）
python3 tools/asset_manager/sync_assets.py --verify-only

# 如需显式指定 SSH 地址或本地资产仓库克隆路径
python3 tools/asset_manager/sync_assets.py --repo-override git@github.com:GraySnail/gs-sim-assets.git
```

### 2. 编译项目

默认配置为**内部库静态链接（`BUILD_SHARED_LIBS=OFF`）+ 独立共享 C ABI 动态库 `libgs_sim_c_api.so.1.0.0`**，并由根 [`CMakeLists.txt`](CMakeLists.txt) 对全部 GS-Sim 目标统一启用 `-Wall -Wextra`（不污染第三方 JoltPhysics）：

```bash
# 标准构建（含 Vulkan GPU 渲染、Jolt Physics、离线 C++ 工具与全部 21 组 CTest）
cmake -B build -G Ninja
cmake --build build -j"$(nproc)"

# 严格无 GPU 构建（15 组无 GPU CTest）
cmake -B build_nogpu -G Ninja -DGS_BUILD_GPU=OFF
cmake --build build_nogpu -j"$(nproc)"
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
# 1) 运行全部 C++ GTest / 集成测试（21/21 含 Vulkan 光追；无 GPU 构建为 15/15）
ctest --test-dir build --output-on-failure

# 2) 运行全部 Python 工具链 / L2 地图流水线 / Blender M3 测试与 ISO 车辆标定自检
GS_TOOLS_BIN_DIR=build/tools python3 -m unittest -v \
  tests/test_toolchain.py \
  tests/test_l2_pipeline.py \
  tests/test_blender_m3.py
python3 tools/vehicle_calibration/calibrate_vehicle.py --self-test
```

### 4. 本地 Ubuntu 24.04 + NVIDIA RTX 3060 (12 GB) 一键硬件验收

在本地配备 NVIDIA RTX 显卡的 Ubuntu 24.04 主机上，可直接执行：

```bash
# 默认全量验收（含 1080p day/wet/sunset/night + 2 SPP 实时基准 + Config C 11 路多相机基准 + 长稳泄漏门禁 + 实时 IPC MCAP 验证）
./scripts/verify_rtx_gpu.sh

# 指定 GPU、启用 200 步 RAM/VRAM 泄漏斜率门禁与金标图 SSIM/PSNR 视觉回归门禁
./scripts/verify_rtx_gpu.sh --gpu-index 0 --soak-steps 200 --golden-dir /path/to/golden_pngs

# 仅运行 Config C（7x1080p 针孔 + 4x1280x1080 鱼眼）11 路多相机 GPU 渲染基准
./scripts/verify_rtx_gpu.sh --suite config_c
```

脚本会自动检测真实 NVIDIA Vulkan ICD（避免静默回退到 `llvmpipe`，如需在纯软件环境试跑可追加 `--allow-software`）、同步锁定资产、Release 编译、运行全量 CTest（覆盖硬件光追、SHaRC 多相机、原生 `.gstex` BC5/BC7、GPU LiDAR/Radar、Jolt + 14-DOF/FMU 及 CUDA `OPAQUE_FD` 互操作）、执行 1080p `day`/`wet`/`sunset`/`night` 照片级渲染（含 `--dump-frames`、`--dump-lidar` 与可选 `--golden-dir` SSIM/PSNR 回归检查）、Config C 11 路多相机 GPU 渲染基准、`--soak-steps` 连续步进 RSS/VRAM 泄漏斜率门禁、1 km × 1 km CPU 多视裁剪压测及实时 IPC 压缩 MCAP v1.0 录包校验，并将汇总报告写入 `/tmp/gs_sim_rtx3060_report/summary.json`。

---

## 运行示例

### 1. 照片级 Vulkan 相机与 GPU LiDAR/Radar 渲染

```bash
# 晴天预设，8 SPP 路径追踪，显式绑定 GPU 并导出前后相机帧、LiDAR 点云（.pcd）与性能指标
./build/app/gs_sim_server \
  --config docs/examples/run.yaml \
  --backend vulkan \
  --gpu-index 0 \
  --quality photoreal \
  --env-preset day \
  --rt-spp 8 \
  --steps 2 \
  --asset-library asset_library \
  --max-retained-samples 64 \
  --qa-pixel-stats \
  --dump-frames /tmp/gs_render_day \
  --dump-lidar /tmp/gs_render_day/lidar \
  --metrics-out /tmp/gs_render_day/metrics.json
```

常用渲染与长稳运行选项：
- `--env-preset`（别名 `--preset`）：`day`（晴天）、`wet`（阴天湿滑路面）、`sunset`（黄昏）、`night`（夜间），可配合 `--wetness <0..1>` 覆盖路面湿滑度；快速光栅化模式使用 `--quality fast`。
- `--gpu-index <N>` / `--gpu-uuid <UUID>`：在多卡宿主机上显式指定 Vulkan 物理设备。
- `--max-retained-samples <N>` / `--no-mock-camera-payloads` / `--qa-pixel-stats`：控制运行时样本历史环留存上限、在无 GPU 压力测试下禁用模拟大帧占位载荷以及按需开启像素统计。
- `--enable-external-memory-export` / `--skip-camera-host-readback` / `--enable-uds-external-fd`：开启 Vulkan `OPAQUE_FD` 专用显存导出、跳过 PCIe 主机暂存回读，并经 UDS `SCM_RIGHTS`（`WireMessageType::kExternalMemoryFd`）零拷贝传递至本机 CUDA/感知客户端。
- `--asset-library <dir>`：指定本地同步的外部资产库根目录。

### 2. 零 GPU 确定性仿真与 1 km × 1 km CPU 多视裁剪压力基准

```bash
# 严格零 Vulkan/CUDA 依赖的无头二进制（Jolt Physics + 异步碰撞流送 + 14-DOF/.tir/FMU）
./build/app/gs_sim_nogpu --config docs/examples/run.yaml --steps 20 --no-mock-camera-payloads

# 运行内置 1 km x 1 km 场景运动 + 11 相机 CPU 多视裁剪基准（不含 GPU 像素着色）
./build/app/gs_sim_server --benchmark-stress
```

### 3. 跨进程 Server-Client、HIL 与 Lichtblick / MCAP 可视化桥接

```bash
# 终端 1：启动并发多客户端 AF_UNIX UDS 服务端（默认支持 POSIX 共享内存零拷贝；
# 若使用 TCP，--serve-tcp <port> 默认仅监听安全回环 127.0.0.1）
./build/app/gs_sim_server --serve-uds /tmp/gs_sim.sock --max-sessions 0 --max-retained-samples 64

# 终端 2：同步闭环客户端步进并注入制动/转向控制（亦支持 --tcp <host:port>）
./build/app/gs_sim_client \
  --uds /tmp/gs_sim.sock \
  --config docs/examples/run.yaml \
  --steps 5 \
  --brake 0.4 --steer 0.05

# 终端 3：HIL 实时接收端验证（本机可通过 --prefer-shm 走零拷贝 SHM 通道）
./build/app/gs_sim_hil_receiver \
  --uds /tmp/gs_sim.sock \
  --config docs/examples/run.yaml \
  --steps 5 --realtime --prefer-shm

# 终端 4：零 ROS 可视化桥接（被动观察 + JPEG 压缩流 + LZ4 分块 MCAP + HTTP/WS 统一鉴权）
./build/app/gs_sim_viz_bridge \
  --uds /tmp/gs_sim.sock \
  --observer-only \
  --bind 127.0.0.1 \
  --ws-port 8765 \
  --http-port 8080 \
  --auth-token "replace-with-local-secret" \
  --image-format jpeg \
  --jpeg-quality 85 \
  --mcap-compression lz4 \
  --mcap-dir /tmp/gs_sim_mcap \
  --mcap-out /tmp/gs_sim_mcap/live.mcap
```

> **安全默认配置**：
> - `gs_sim_server --serve-tcp <port>` 与 `gs_sim_viz_bridge --bind <addr>` 默认均仅绑定本机回环 `127.0.0.1`，避免意外暴露至外部网络。
> - `gs_sim_viz_bridge` 支持 `--auth-token <token>`（同时保护 Web 控制面板 `/api/*` 与 Foxglove WebSocket 连接）、`--mcap-dir <dir>`（强制录包路径限制在白名单目录内并拒绝 `..` 路径穿越与符号链接）、`--image-format <jpeg|raw>` / `--jpeg-quality <1..100>`、`--mcap-compression <lz4|none>` 及 `--observer-only`（以被动 `ClientRole::kObserver` 挂载，不抢占主控端步进权限）。

### 4. 使用 C ABI 动态库（C11 / C++14 / Python）

头文件位于 [`interfaces/c_api/gs_sim_c_api.h`](interfaces/c_api/gs_sim_c_api.h)，编译产物位于 `build/interfaces/libgs_sim_c_api.so.1.0.0`（支持进程内及远程 UDS/TCP + SHM 接入与检查点 API：`gs_sim_client_connect_endpoint`、`gs_sim_client_poll_samples`、`gs_sim_client_checkpoint`、`gs_sim_client_restore_checkpoint`）：

```bash
# 验证仅导出 gs_sim_* 稳定 C 符号（零 C++ ABI 泄漏）
nm -D --defined-only build/interfaces/libgs_sim_c_api.so
```

```python
import ctypes
lib = ctypes.CDLL("./build/interfaces/libgs_sim_c_api.so.1")
print(lib.gs_sim_get_abi_version())
```

### 5. 离线地图、厂商无关 AI Agent 精修与车辆标定工具链

```bash
# OpenDRIVE -> 道路网格 / 地图包（含真实 1K/2K asset_library PBR .gstex BC5/BC7 烘焙与 meshoptimizer LOD/meshlets）
./build/tools/map_converter --help
./build/tools/asset_compiler --package-map <in_dir> --output <map_out> --asset-library asset_library --max-texture-dim 2048

# L2 地图流水线编排、直接解析 .gstex 校验、Blender 4.0 无头渲染与厂商无关 AI Agent 精修护栏
python3 tools/map_generator/orchestrator.py --help
python3 tools/map_validator/validator.py --help
python3 tools/blender/generate_map.py --help
python3 tools/agent_refiner/refiner.py emit-schema

# 14-DOF 车辆与 .tir 轮胎参数标定（ISO 3888-2 / 4138 / 7401 + C++ 14-DOF 交叉验证）
python3 tools/vehicle_calibration/calibrate_vehicle.py --self-test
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
