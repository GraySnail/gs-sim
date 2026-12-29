# 工程目录与依赖边界

[返回总体设计](sim-engine-design.md) · v1.0

[工程目录与库依赖](#工程目录与库依赖) · [ECS 实体与组件](#ecs-实体与组件) · [实现模块与接口约束](#实现模块与接口约束) · [组件选型](#组件选型) · [方案取舍与兼容边界](#方案取舍与兼容边界)

以下为当前 **Linux + C++17 + 无头 Vulkan 1.3** 工程模块与 CMake 目标布局（与仓库 `CMakeLists.txt` 严格一致）。以无 GPU 回放为硬性依赖边界，所有非 GPU 目标及工具链均在零 Vulkan、零 CUDA 链接、零 X11/Wayland 条件下独立编译与运行测试。

## 工程目录与库依赖

~~~text
gs-sim/
├── CMakeLists.txt
├── assets.lock.json                外部资产仓库 (GraySnail/gs-sim-assets@v1.0.0) 版本锁定
├── engine/
│   ├── core/                       sim_core: RationalTime、坐标/数学、公共值类型与只读接口
│   ├── assets/                     sim_assets: 配置加载、网格、纹理、bc_codec.{hpp,cpp} (.gstex BC5/BC7)
│   ├── materials/                  五域物理材质数据库 (MaterialDatabase)
│   ├── streaming/                  5 级分块流送状态机 (ChunkStreamer)
│   ├── rhi/vulkan/                 sim_gpu: 无头 Vulkan 1.3 RHI、VMA 3.0.1、VRAM 预算、OPAQUE_FD 导出
│   ├── scene/ shaders/             GPU Scene、离线编译 SPIR-V (GLSL 450 & Vulkan 1.3)
│   └── renderer/                   Tier 1 光栅+光追 / Tier 2 照片级 PT+SHaRC+SVGF+DDGI / GPU LiDAR & Radar
│       ├── graph/ visibility/ raster/ raytracing/ lighting/
├── simulation/
│   ├── clock/ scheduler/ replay/ runtime/   sim_runtime: 11 阶段确定性调度、回放与生命周期
│   ├── collision/ physics/                  sim_collision: 宽/窄阶段、CCD、Jolt Physics v5.2.0 (PRIVATE)
│   ├── world/ road/ vehicle/ control/       sim_world: ECS、OpenDRIVE、14-DOF/.tir/FMI2、NPC LOD
│   └── scenario/ snapshot/ sampling/ weather/
├── sensors/
│   ├── camera/ (models/ distortion/ isp/)
│   └── lidar/ radar/ ultrasonic/ imu/ gnss/
├── interfaces/
│   ├── shared_memory/ network/ server/ client/ hil/ ros/ cuda/   sim_io (CUDA 仅 dlopen)
│   ├── c_api/                                                   gs_sim_c_api (libgs_sim_c_api.so.1.0.0)
│   └── viz/                                                     sim_viz: 分块 MCAP v1.0、Foxglove WS、Web 控制台
├── app/                            sim_app_nogpu_lib / sim_app_lib / gs_sim_{server,nogpu,client,hil_receiver,viz_bridge}
├── tools/
│   ├── asset_manager/ map_converter/ map_generator/ blender/
│   ├── agent_refiner/ map_validator/ asset_compiler/ benchmark/
│   └── vehicle_calibration/        ISO 3888-2 / 4138 / 7401 实车标定与参数拟合工具
├── asset_library/                  gitignored；按 assets.lock.json 从 gs-sim-assets 同步
├── maps/                           每张地图一个独立自包含目录
└── configs/ examples/ scripts/ tests/ docs/ third_party/
~~~

同一行并列的目录是同级目录。`engine/scene` 维护 GPU 场景，`simulation/world` 维护权威状态。`engine/materials` 保存五域跨传感器物理材质，`engine/assets/bc_codec.{hpp,cpp}` 实现单路径 `.gstex` BC5/BC7 块压缩纹理编解码与 SHA-256 校验。

[公共素材库](asset-library.md#目录与持有关系)（外部独立仓库 `GraySnail/gs-sim-assets`）和 `maps/` 均可放在其他本地位置。资产管理器扫描各项 `asset.json` 并建立索引，按 `assets.lock.json` 校验完整性。新地图按需复制素材或编译产物，已有[独立地图目录](asset-specification.md#独立地图目录)无需挂载公共库。素材下载器、来源凭据和原始素材归档不进入运行时依赖。

按[独立开发计划](map-toolchain-development-plan.md)开发的 `tools/` 离线工具不依赖仿真 Server、运行时调度器、传感器或 Vulkan 后端。仿真引擎也不反向依赖 Blender 4.0.2 的 Python 环境。

`tools/map_converter` 依据[OpenDRIVE 生成基础环境网格](asset-specification.md#从-opendrive-生成基础环境-mesh)，输出道路索引、几何和源映射。[AI Agent 与 Blender 自动制图](ai-agent-blender-map-pipeline.md)在转换与编译之间产生可复建的自动编辑层。`asset_compiler` 统一编译地图生成资产与美术资产（meshoptimizer 优化、LOD 与 `.gstex` BC5/BC7 纹理打包）。`tools/vehicle_calibration/` 提供主车 14-DOF 与 `.tir` 的 ISO 标定拟合回归。Blender Python 与 AI Agent CLI 只用于离线生产，C++17 运行时读取版本匹配的包，不依赖离线工具。

**CMake 构建目标与实际依赖表（严格对齐仓库各 `CMakeLists.txt`）：**

| 构建目标 | 类型 | 实际 CMake 依赖 | 职责与 GPU/窗口边界 |
|---|---|---|---|
| `sim_core` | 内部库 | C++17 标准库 | 公共值类型、`RationalTime`、坐标/数学、只读接口、日志与 RNG（**ZERO GPU/窗口**） |
| `sim_assets` | 内部库 | `sim_core`、`yaml-cpp`、`nlohmann_json`、`Threads` | 配置加载与未知键拒绝、`.gstex` BC5/BC7 编解码（`bc_codec`）、五域材质库、5 级 `ChunkStreamer`（**ZERO GPU**） |
| `sim_collision` | 内部库 | `PUBLIC sim_core`；`PRIVATE Jolt`（v5.2.0） | [碰撞检测、CCD 与 Jolt 刚体后端](physics-system.md)，Jolt 严格私有封装不外泄（**ZERO GPU**） |
| `sim_world` | 内部库 | `PUBLIC sim_core sim_assets sim_collision`；`PRIVATE yaml-cpp dl` | [控制与执行器](vehicle-control.md)、主车 14-DOF/.tir/FMI 2.0、NPC LOD、OpenDRIVE、OpenSCENARIO、采样与快照（**ZERO GPU**） |
| `sim_runtime` | 内部库 | `PUBLIC sim_core sim_assets Threads` | 11 阶段确定性调度器、多速率时钟、跨步采集、回放检查点与生命周期（**ZERO GPU**） |
| `sim_sensors` | 内部库 | `PUBLIC sim_core` | 相机投影/LUT/像素格式、LiDAR（含 `.pcd` v0.7）/Radar/USS/IMU/GNSS/真值模型（**ZERO GPU**） |
| `sim_io` | 内部库 | `PUBLIC sim_core Threads rt`；`PRIVATE dl` | [会话及通信](server-client.md)、POSIX SHM 租约池、[HIL 组帧与 EDF](hil-architecture.md)、ROS 2 CDR、动态 `dlopen` CUDA `OPAQUE_FD`（**ZERO 链接期 GPU**） |
| `gs_sim_c_api` | **始终 `SHARED`** | `PRIVATE sim_io sim_core Threads rt dl` | `libgs_sim_c_api.so.1.0.0`，`-fvisibility=hidden` + `gs_sim_c_api.map`，严格 C11/C++14 与 `struct_size` 校验（**ZERO GPU、零 `_Z*` 符号**） |
| `sim_viz` | 内部库 | `PUBLIC sim_io sim_core nlohmann_json Threads` | 零 ROS 2 纯 C++17 可视化库（`interfaces/viz/`）：分块 **MCAP v1.0** 录制、**Foxglove WebSocket**（对接 Lichtblick）、回环安全 **Web Control Console**（**ZERO GPU/ROS 2**） |
| `sim_gpu` | 内部库（可选） | `PUBLIC sim_core sim_assets sim_sensors Vulkan::Vulkan` | 无头 Vulkan 1.3 RHI、VMA 3.0.1、Tier 1/Tier 2 渲染器（SHaRC/SVGF/DDGI/5 级流送）、GPU LiDAR/Radar 共用管线（**仅无头 Vulkan 1.3，零 X11/Wayland**） |
| `sim_app_nogpu_lib` / `gs_sim_nogpu` | 内部库 / CLI | `sim_runtime sim_world sim_collision sim_sensors sim_io sim_assets sim_core Threads rt` | 严格无 GPU 仿真引擎二进制（**ZERO GPU/窗口**） |
| `sim_app_lib` / `gs_sim_server` | 内部库 / CLI | 同上 +（`GS_BUILD_GPU=ON` 时）`sim_gpu`（`GS_ENABLE_VULKAN=1`） | 完整仿真服务端（支持无头 Vulkan 1.3 与并发多客户端 `SimIpcServer`） |
| `gs_sim_client` / `gs_sim_hil_receiver` | CLI | `sim_io sim_core Threads rt` | 独立跨进程 UDS/TCP 客户端与 HIL 接收端（**ZERO GPU**） |
| `gs_sim_viz_bridge` | CLI | `sim_viz sim_io sim_core Threads rt` | 独立零 ROS/零 GPU 可视化桥接与录制进程：支持 `--observer-only`（以 `kObserver` 挂载不抢占推进权）、`--bind`（默认 `127.0.0.1`）、`--auth-token`（Web API 鉴权）、`--mcap-dir`（防路径穿越/符号链接的录制目录隔离）与 `--demo-mode` |
| `map_converter` / `asset_compiler` | 离线工具 CLI | `map_converter`: `sim_core nlohmann_json`；`asset_compiler`: `sim_assets sim_core nlohmann_json meshoptimizer` | 离线 OpenDRIVE 转换与网格/LOD/`.gstex` 编译工具（**ZERO GPU**） |

采用 [CMake](https://cmake.org/) + [Ninja](https://ninja-build.org/) 与 [GCC](https://gcc.gnu.org/)/[Clang](https://clang.llvm.org/)，根 `CMakeLists.txt` 统一设置 `CMAKE_CXX_STANDARD=17`、`CMAKE_CXX_STANDARD_REQUIRED=ON`、`CMAKE_CXX_EXTENSIONS=OFF`、`CMAKE_POSITION_INDEPENDENT_CODE=ON`，默认 `BUILD_SHARED_LIBS=OFF`（同时支持 `-DBUILD_SHARED_LIBS=ON` 与 `-DGS_BUILD_GPU=OFF` 构建）。`test_cpp14_client` 以 `-std=c++14` 动态链接 `libgs_sim_c_api.so` 验证 C++14 兼容性。着色器由 `glslangValidator -V` 离线编译为 SPIR-V。

以无头 **Vulkan 1.3** 为基线，启动时分别检查加速结构、`GL_EXT_ray_query`、外部内存与时间线信号量能力，支持 NVIDIA RTX 硬件与 Mesa Lavapipe 回归。缺少必需特性时报告具体原因，禁止静默降低已验收配置的画质。

**依赖与 ABI 验收。** 对 `gs_sim_nogpu`、`gs_sim_client`、`gs_sim_hil_receiver`、`gs_sim_viz_bridge`、`map_converter`、`asset_compiler`、`libgs_sim_c_api.so` 执行 `ldd` 审计确认零 Vulkan/CUDA/X11/Wayland 依赖；对 `libgs_sim_c_api.so` 执行 `nm -D --defined-only` 确认仅导出 `gs_sim_*` 符号且零 `_Z*` 符号。

## 公共类型与接口归属

`sim_core` 对应 `engine/core/`。其中 `time/` 定义时间与时钟接口，`math/` 定义坐标和几何值，`types/` 保存跨模块值类型和不透明句柄，`interfaces/` 声明只读查询与输入输出接口，`diagnostics/` 和 `platform/` 分别负责性能监控诊断与 Linux 单调时钟平台适配。仿真时钟推进和事件调度实现在 `sim_runtime`。顶层 `interfaces/` 负责外部通信、C ABI、HIL、动态 CUDA 互操作与 `sim_viz` 可视化。

| 公共契约 | 实现及写入方 | 消费边界 |
|---|---|---|
| SimTime、ExecutionPhase、对象 ID 与代次 | `sim_runtime` 排序和提交，`sim_world` 管理对象代次 | 各模块引用[同刻阶段表](simulation-runtime.md#同刻执行阶段)，禁止自建顺序 |
| MotionSegment、CollisionEvent、`ProposedEntityState` | `sim_world` 提供运动段，`sim_collision`（Jolt）返回候选事件与 `proposed_states`，`sim_world` 唯一提交 | 碰撞库不引用世界存储或调度器 |
| WorldSnapshot 只读视图（含 `LocalChunkOrigin()`）、采样与求交接口 | `sim_world` 持有快照和状态历史，`sim_gpu` 或测试后端实现求交 | `sim_sensors` 只调用接口，`sim_gpu` 只读视图 |
| MaterialHandle、`GsTexImage` | `sim_assets` 管理资源、`.gstex` 与版本，`sim_world` 管理瞬时表面状态 | 碰撞、渲染与传感器按相同版本查询 |
| VehicleCommand、命令状态 | `sim_io` 接收，`sim_runtime` 排队，`sim_world` 按分域代次仲裁和锁存 | 网络线程不直接写模型 |
| SensorSample 头、流标识、BufferLease | `sim_sensors` 生成观测，`sim_io` 登记交付租约与崩溃/TTL 回收，`sim_viz` 只读桥接录制与展示 | 头部只引用只读负载或租约，SDK 与可视化桥不持有业务对象指针 |

具体存储、求解算法、设备句柄和协议编码留在实现模块。`sim_app` 注入具体实现，禁止通过公共头文件反向包含业务模块。C ABI 单独做版本化转换与 `struct_size` 校验。

## ECS 实体与组件

使用自研轻量确定性 ECS（`simulation/world/ecs_world.{hpp,cpp}`），以稳定对象 ID 加代次索引实体，外部日志和标签只引用稳定 ID。频繁更新的变换、速度和包围盒按字段批量存放，稀疏配置通过句柄引用。

| 组件组 | 写入方 | 读取方 |
|---|---|---|
| Transform、Dynamics、MotionHistory | 运动模型经调度器提交 | 场景查询和快照构建器 |
| Controller、Collision | 控制及物理系统 | 动作管理、求解和触发器 |
| Mesh、Material、Semantic | 资产绑定及场景事件 | GPU 实例上传、标签和测距 |
| SensorMount | 标定加载与重配置事件 | 传感器采样 |

以一辆 NPC 为例，生成时绑定资产、运动模型与语义 ID。控制器提交目标，积分到期后按稳定顺序提交变换并追加历史。快照读取变换，GPU 只接收变更实例。销毁时先记录逻辑事件，再延迟回收仍被引用的资源。并行增删组件通过命令缓冲在阶段边界提交。禁止以线程完成顺序或组件内存地址决定碰撞、随机种子或动作先后。

验证用同一输入分别运行单线程和多线程，比较事件日志、状态与标签；反复销毁并复用实体槽位，确认历史快照不串号。

以带相机的自车和没有传感器的 NPC 验证可选组件。查询 Transform 与 Mesh 的交集用于绘制，查询 Dynamics 与 Controller 的交集用于推进。卸载 Mesh 后物理与轨迹记录仍可继续。相机挂点变更只影响标定及观测历史。

## 实现模块与接口约束

| 模块 | 职责与边界 |
|---|---|
| Core / Platform | Linux、内存、日志、线程池、时钟、[配置与监控](operations.md) |
| Simulation | 11 阶段调度、世界快照、Jolt Physics v5.2.0、主车 14-DOF/.tir/FMI 2.0 与 NPC 分级交通 |
| Road / Scene | OpenDRIVE 道路拓扑、空间索引、[5 级分块流送](rendering-architecture.md#空间索引与地图流送)、[统一 ENU 变换](coordinate-system.md)、可见性 |
| Assets | 导入 glTF/GLB，校验单位、材质、语义和 LOD，离线生成 meshoptimizer 网格与 `.gstex` BC5/BC7 纹理 |
| Vulkan RHI | 无头 Vulkan 1.3 设备能力检查、队列、VMA 3.0.1 显存预算、描述符、时间线同步和外部内存导出 |
| Renderer | 两层渲染架构（Tier 1 光栅+选择性光追 / Tier 2 路径追踪+SHaRC+SVGF+DDGI）与 GPU LiDAR/Radar 共用管线 |
| Sensors | 相机、LiDAR、超声波（USS）、毫米波雷达、IMU、GNSS、底盘传感器及真值，按配置启用，模型见[传感器设计](sensor-system.md) |
| Interfaces & Viz | 内部 C++17，对外 `libgs_sim_c_api.so`（C11/C++14）、动态 `dlopen` CUDA、POSIX SHM、UDS/TCP、HIL、ROS 2 CDR 与零 ROS `sim_viz`（MCAP v1.0 / Foxglove WS / Web 控制台） |
| Tools / Tests | 资产同步校验、OpenDRIVE 转换、Blender 4.0.2 + AI Agent 自动制图、`asset_compiler`、`vehicle_calibration` 实车标定与 CARLA A/B 基准 |

## 组件选型

采用自研核心架构 + 成熟底层组件路线：自研世界快照、确定性 11 阶段调度、多相机可见性、Tier 1/Tier 2 无头 Vulkan 1.3 渲染、GPU LiDAR/Radar、传感器投影与真值、五域物理材质映射、HIL 管线与零 ROS 可视化桥（`sim_viz`）。

渲染、光照和 GPU 内存选型见[渲染后端与算法](rendering-architecture.md#后端与算法选型)，模型工具见[离线编译](asset-specification.md#资产离线编译)，物理后端已锁定 **Jolt Physics v5.2.0**（见[物理系统](physics-system.md)），场景执行与标准见[场景项目](scenario-system.md#项目与标准)。

核心已锁定第三方依赖及其许可均经核查：Jolt Physics v5.2.0（MIT）、VMA 3.0.1（MIT）、meshoptimizer（MIT）、yaml-cpp（MIT）、nlohmann/json（MIT）、GoogleTest（BSD-3-Clause）、stb_image（Public Domain / MIT，通过 `STB_IMAGE_STATIC` 严格隔离于单编译单元）。

## 方案取舍与兼容边界

| 路线 | 当前处置 | 复核依据 |
|---|---|---|
| 直接运行 CARLA UE5 | 画质、场景和吞吐 A/B 对照组 | 使用相同输出契约测量接收端帧率和延迟（`tools/benchmark/`） |
| 深度修改 UE5 | 保留备选 | 自研画质长期无法满足要求时，重新评估集成成本、许可和多相机调度能力 |
| 所有模块从零实现 | 不作为整体路线 | 仅对现有组件不能满足的性能或确定性需求定制实现 |
| 自研专用架构、复用成熟组件 | 已落地执行 | 保持仿真、传感器、渲染及接口自主可控，全部通过[依赖与 ABI 验收](#工程目录与库依赖) |

内部统一采用 C++17，对外通过 `libgs_sim_c_api.so.1.0.0` 提供严格 C11 / C++14 二进制兼容。关键工程技术栈现状如下：

| 工程方向 | 已锁定实现 | 验证重点 |
|---|---|---|
| 平台与构建 | Ubuntu 24.04、GCC/Clang、CMake 3.20+、Ninja（完全无窗口构建） | 独立于桌面窗口启动，分别验证静/动态库构建、`GS_BUILD_GPU=OFF` 与 C++14 客户端 |
| 数学、配置与压缩 | 自研单精度 ENU 数学 + double 地理转换、`yaml-cpp`、`nlohmann/json`、`bc_codec`（`.gstex` BC5/BC7）、`stb_image`（静态隔离） | 坐标约定、严格未知键校验、`RecomputeConfigHash` 与 4:1 BC5/BC7 纹理压缩 |
| 物理与车辆动力学 | **Jolt Physics v5.2.0**（`PRIVATE` 封装）、主车 14-DOF（`.tir`）+ FMI 2.0 `.fmu`、NPC 分级 LOD | 跨平台确定性、阶段 03→04 权威回写、ISO 3888-2/4138/7401 标定回归 |
| GPU 作业 | GLSL → SPIR-V（`glslangValidator`）、无头 Vulkan 1.3 + `GL_EXT_ray_query`、VMA 3.0.1、Tier 1/Tier 2 渲染、GPU LiDAR/Radar | NVIDIA RTX 硬件（`scripts/verify_rtx_gpu.sh`）与 Mesa Lavapipe 回归一致性 |
| 通信与可视化 | POSIX SHM 租约池、UDS/TCP `SimIpcServer`、动态 `dlopen` CUDA `OPAQUE_FD`、HIL EDF、`sim_viz`（MCAP v1.0 / Foxglove WS / Web 控制台） | 并发多客户端、无 64 KiB 截断、SHM 崩溃/TTL 回收、零 ROS/零 GPU 独立可视化 |
| 性能分析 | Vulkan GPU 时间戳、`VramBudgetTracker`、Nsight Systems / Nsight Graphics | 串起仿真采样、CPU 提交、GPU 完成、PCIe DMA、网络传输和实收时间线 |
