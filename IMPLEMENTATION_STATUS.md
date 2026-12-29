# 自动驾驶仿真引擎实现清单与状态跟踪 (IMPLEMENTATION_STATUS)

> 本文档依据 `docs/` 下全部 18 份设计文档与 4 份配置示例整理而成，作为 `gs-sim`（Linux + C++17 + Vulkan 1.3 自动驾驶仿真引擎）开发与交付的唯一权威跟踪清单。
>
> **状态图例**：
> - `[x]` 已完整实现并通过自动化测试与实跑验证
> - `[~]` 已完整实现核心架构、算法、着色器与软件/模拟闭环验证；剩余仅受限于目标物理硬件或外部云/商业环境（已在条目后精确说明）
> - `[ ]` 尚未实现
>
> **最终全量验收基线（2026-12-29，Ubuntu 24.04 x86_64，GCC 13.3.0，Vulkan 1.3.275 / Mesa 25.2.8 Lavapipe `llvmpipe`，VMA 3.0.1，Jolt Physics v5.2.0，meshoptimizer 0.20，stb_image，Blender 4.0.2，ffmpeg）**：
> - **CTest 全量测试（含 Vulkan 1.3 光追）**：**21/21 测试集 100% 通过**（新增 `test_multicam_overlap_svgf`、`test_bc_codec_and_streaming`、`test_jolt_and_calibrated_dynamics`、`test_gpu_lidar_radar`、`test_viz_mcap_and_ws`）
> - **严格无 GPU 构建（`-DGS_BUILD_GPU=OFF`）**：**15/15 无 GPU 测试集 100% 通过**（含 Jolt Physics v5.2.0、14-DOF/FMI 2.0 动力学与 `gs_sim_viz_bridge`）
> - **Python 离线工具链 + L2 流水线 + 真实 Blender 4.0.2 M3 + ISO 车辆标定自检**：**28/28 单元测试 + `calibrate_vehicle.py --self-test` 全部通过**
> - **无 GPU / 无 CUDA 依赖边界审计 (`ldd`) & C ABI 审计 (`nm`)**：全部无 GPU 二进制（`gs_sim_nogpu`、`gs_sim_client`、`gs_sim_hil_receiver`、`gs_sim_viz_bridge`、`map_converter`、`asset_compiler`、`libgs_sim_c_api.so` 等）**0 Vulkan / CUDA / X11 / Wayland 链接依赖**；`libgs_sim_c_api.so` **0 个 C++ `_Z*` 符号泄漏**
> - **CC0 真实实拍资产库 (`asset_library/`)**：通过 [`assets.lock.json`](assets.lock.json) + [`sync_assets.py`](tools/asset_manager/sync_assets.py) 从私有资产仓 `GraySnail/gs-sim-assets@v1.0.0` 锁定校验 **21 组资产 / 100 文件**，`index.json` **0 校验错误**
> - **Vulkan 1.3 照片级光追（SHaRC 多相机重叠 + SVGF 时域降噪）+ GPU LiDAR `.pcd` + MCAP 实测**：已完成晴天、湿路积水反射、金黄日落与 190° 鱼眼实拍出图目视质检，共享 TLAS GPU LiDAR 实测输出有效 `.pcd` 点云（2,738 点），`gs_sim_viz_bridge` 实测输出通过 CRC32 校验的 MCAP v1.0 录制包

---

## 0. 总体工程结构与构建边界 (`docs/project-structure.md`, `docs/sim-engine-design.md`)

- [x] **0.1 CMake + Ninja C++17 构建体系**：根 [CMakeLists.txt](CMakeLists.txt) 统一设置 `CMAKE_CXX_STANDARD=17`、`CMAKE_CXX_STANDARD_REQUIRED=ON`、`CMAKE_CXX_EXTENSIONS=OFF`、`CMAKE_POSITION_INDEPENDENT_CODE=ON`
- [x] **0.2 模块化库目标与无环依赖边界**：`sim_core`、`sim_assets`、`sim_collision`（静态私有链接 Jolt Physics v5.2.0）、`sim_world`、`sim_runtime`、`sim_gpu`、`sim_sensors`、`sim_io`、`sim_viz`、`gs_sim_c_api`（独立共享库）、`sim_app_lib`/`sim_app_nogpu_lib`、`gs_sim_server`、`gs_sim_nogpu`、`gs_sim_client`、`gs_sim_hil_receiver`、`gs_sim_viz_bridge`、`map_converter`、`asset_compiler` 原生无环链接
- [x] **0.3 无 GPU 依赖验收**：`ldd` 审计全部无 GPU 可执行文件、共享库与测试均为 0 Vulkan / CUDA / X11 / Wayland 依赖
- [x] **0.4 C ABI 与 C++14 兼容客户端**：[interfaces/c_api/gs_sim_c_api.h](interfaces/c_api/gs_sim_c_api.h)（纯 C11 校验通过）与 [interfaces/cpp/gs_sim_cpp14.hpp](interfaces/cpp/gs_sim_cpp14.hpp)，[tests/test_cpp14_client.cpp](tests/test_cpp14_client.cpp) 动态链接 `libgs_sim_c_api.so.1` 且严格 `-std=c++14`（`__cplusplus=201402`）编译运行通过
- [x] **0.5 离线着色器编译**：[engine/rhi/vulkan/CMakeLists.txt](engine/rhi/vulkan/CMakeLists.txt) 通过 `glslangValidator -V` 离线编译全部 **13 个 SPIR-V 着色器**（`perspective_pbr.vert`/`.frag`、`fisheye_raycast.comp`、`ray_query_rt.comp`、`multiview_pbr.vert`/`.frag`、`ddgi_update.comp`、`sharc_resolve.comp`、`svgf_temporal.comp`、`photoreal_pt.comp`、`denoise_isp.comp`、`lidar_rt.comp`、`radar_rt.comp`）
- [x] **0.6 公共头文件独立包含检查**：`sim_core`（[engine/core/](engine/core/)）公共契约头文件无反向业务依赖

---

## 1. 统一核心与坐标系统 (`docs/coordinate-system.md`, `docs/project-structure.md`)

- [x] **1.1 精确时间表示 (`engine/core/time/rational_time.hpp`)**：精确有理数 `RationalTime {num, den}`、128 位防溢出 `p/q Hz -> ns` 转换（30 Hz 与 29.97 Hz 零漂移），通过 `test_core`
- [x] **1.2 Linux 平台单调时钟适配 (`engine/core/platform/linux_platform.hpp`)**：`CLOCK_MONOTONIC`、`clock_nanosleep(TIMER_ABSTIME)` 含 `EINTR` 循环与 `VirtualWallClock` 测试桩
- [x] **1.3 基础数学类型 (`engine/core/math/math_types.hpp`)**：列主序 `Mat4f`、`Vec3f`/`Vec3d`、归一化四元数 `Quatf(x,y,z,w)`、欧拉角 `Rz(yaw)·Ry(pitch)·Rx(roll)`、刚体变换 `Transform3f`、Hermite/SLERP
- [x] **1.4 地理坐标转换 (`engine/core/math/geo_coord.hpp`)**：双精度 WGS84 ↔ ECEF ↔ ENU（先做差再转 ENU 基向量，支持正高大地水准面改正及无地理参考显式报错）
- [x] **1.5 大场景 256 m 整数分块 ENU 坐标**：`ChunkedEnuPos {int32_t tile_x, tile_y; Vec3f local}` 跨块整数差计算，通过负坐标与百万米远距回归
- [x] **1.6 坐标系约定与 `TransformGraph::Lookup`**：ENU / Vehicle / Camera 光学系 / Pixel / Road；完整拦截缺失帧、跨代次、循环及多父节点冲突
- [x] **1.7 公共契约类型与接口 (`engine/core/types/`, `engine/core/interfaces/`)**：`EntityId`、`ExecutionPhase (01..11)`、`MotionSegment`、`CollisionEvent`、`MaterialHandle`、`VehicleCommand`、`SensorSampleHeader`、`BufferLease`、`IWorldSnapshotView`、`IRaycastBackend`、`IMaterialDatabase`、`DeterministicRng`
- [x] **1.8 统一日志与性能监控基座 (`engine/core/diagnostics/metrics.hpp`)**：非阻塞 `try_to_lock` 有界环形窗口统计（count/mean/P95/P99/max）、拥塞丢样计数与 JSON 导出

---

## 2. 仿真运行时与状态采样 (`docs/simulation-runtime.md`)

- [x] **2.1 统一仿真时钟 (`simulation/clock/simulation_clock.hpp`)**：1 小时 30 Hz（108,000 帧）零累积漂移验证通过 (`test_runtime_scheduler`)
- [x] **2.2 三种时间推进模式**：`synchronous`、`real_time`（非严格单调非降 `S` 无突发追赶 + 严格超期报错停机）、`fast`（非同步 `Step()` 返回 `MODE_MISMATCH`）
- [x] **2.3 固定步长校验与可选整数逻辑刻度**：周期/相位/因果环 `CAUSAL_DEPENDENCY` 校验；可选整数逻辑刻度（排除 NPC/碰撞/一次性事件，溢出回退有理数队列）
- [x] **2.4 主事件调度器与同刻 11 阶段执行 (`simulation/scheduler/master_scheduler.hpp`)**：最小堆键 `(logical_time, stage, stable_task_id, intra_task_seq)`、阶段 `01..11` 防重入与 **P0-2** 线程乱序不变性
- [x] **2.5 跨步采集状态机 (`simulation/scheduler/cross_step_acquisition.hpp`)**：10 Hz 360° 旋转 LiDAR 在 1/30 s 步长分步采集、滚动快门、USS 窗、检查点序列化与 Stop/Reset 清理
- [x] **2.6 不可变世界快照池 (`simulation/snapshot/world_snapshot.hpp`)**：只读发布、CPU 引用计数 + `MarkGpuComplete` 协同回收、槽位代次校验
- [x] **2.7 独立状态采样服务 (`simulation/sampling/state_sampling_service.hpp`)**：纯只读 `SampleAt`/`SampleBatch`/`SampleRange`、断点与代次隔离、线性/三次 Hermite（`2/3 m`）、SLERP、累计车轮转角（`360°`）、常速/常加外推（`0.222 mm`）及启动期最坏状态龄校验
- [x] **2.8 确定性随机数、回放与安全边界检查点 (`simulation/replay/replay_checkpoint.hpp`)**：独立 RNG 派生、JSON/校验和二进制检查点保存与恢复、`ReplayLog::Diff` 首个分歧定位及三模式等轨迹回放

---

## 3. 配置管理、生命周期与监控 (`docs/operations.md`, `docs/examples/*.yaml`)

- [x] **3.1 四文件 YAML 配置加载与冻结 (`engine/assets/config_loader.hpp`)**：完整解析 `docs/examples/*.yaml` 与 `examples/map01_cut_in/*.yaml`（`schema_version: 1`）、相对路径解析、单一真源校验、`Ready` 前冻结及 SHA-256 指纹
- [x] **3.2 启动期跨模块校验与 6 项强制负例**：结构化诊断精确拦截全部 6 项负例及 `MAP_VERSION_MISMATCH`/`MAP_ASSET_MISSING`
- [x] **3.3 独立地图包加载 (`engine/assets/mesh_asset.hpp`)**：支持 `builtin/straight_road_v1` 与离线独立 `map.json` 只读加载、防路径穿越与 SHA-256 校验
- [x] **3.4 生命周期状态机与操作矩阵 (`simulation/runtime/lifecycle_controller.hpp`)**：完整状态图与 **P1-2** 并发操作矩阵
- [x] **3.5 最小联调正例验收 (P1-5)**：直接加载 `docs/examples/run.yaml` 验证前三步样本 `4, 5, 7`、主车 10 次提交、`1/3 m` 解析位移与第 3 步完整 LiDAR 交付（含照片级光追模式 `test_e2e_acceptance` 7/7 通过）

---

## 4. 物理材质与高精度资产/纹理系统 (`docs/physical-material.md`, `docs/asset-specification.md`, `docs/rendering-architecture.md`)

- [x] **4.1 统一物理材质数据库 (`engine/materials/material_database.hpp`)**：5 物理域（`optical`/`lidar [905/1550nm]`/`radar`/`acoustic`/`contact`）、5 类别、多版本 `Resolve`/`Evaluate`
- [x] **4.2 物理守恒与严格标定闸门**：非负能量与 `R+T+A<=1` 校验、`strict_calibration` 拒绝近似材质、LiDAR 反射率独立于 RGB、环境衰减与表面响应严格解耦
- [x] **4.3 动态表面状态覆盖 (`simulation/weather/weather_system.hpp`)**：按实例/区域维护水膜、湿滑度、污染物、积雪、温度、结冰，不修改共享模板
- [x] **4.4 汽车多层车漆与玻璃模型**：金属颗粒+双层清漆透射衰减与玻璃 Beer-Lambert 吸收 `exp(-a*d)`，已在材质库与 Vulkan 光追着色器双重验证
- [x] **4.5 真实纹理加载、高模资产与分块流送 (`engine/assets/texture_loader.hpp`, `engine/assets/mesh_asset.hpp`, `engine/streaming/chunk_streamer.hpp`)**：
  - 集成 `stb_image` 加载真实 2K CC0 PBR 贴图（sRGB/linear + 完整 Mipmap 链）与 2K `.hdr` 天空全景，支持 BC5/BC7 块容器元数据
  - 完整外部 glTF 2.0 `.gltf`+`.bin` / `.glb` 导入器（实测导入 Poly Haven `concrete_road_barrier_02`、`street_lamp_01`、`fire_hydrant` 并转换 ENU Z-up）
  - 重构平滑曲面多部件车辆（Sedan 3,996 面 / SUV 4,036 面，独立车漆/深色反射玻璃/内饰/宽体贯穿式 LED 尾灯/前大灯/双出排气/5 辐轮毂与轮胎）、3D 立体窗格多楼层建筑、24 分枝+262 叶簇真实树木、龙门红绿灯及延展街道地平线（`test_photoreal_assets` 9/9 通过）
  - 5 档驻留半径流送状态机与速度/路线预取前瞻

---

## 5. 碰撞检测、局部物理与可插拔后端 (`docs/physics-system.md`)

- [x] **5.1 碰撞代理与四档交互矩阵 (`simulation/collision/collision_proxy.hpp`)**：OBB/胶囊/球/静态网格/触发区、4 档策略矩阵、轮胎接地层与车身碰撞层分离
- [x] **5.2 多速率区间宽相检测 (`simulation/collision/broadphase.hpp`)**：256 m 分块静态 BVH + 动态空间哈希 + 保守扫掠 AABB
- [x] **5.3 时间对齐、窄相与连续碰撞检测 (`simulation/collision/narrowphase_ccd.hpp`)**：同刻求交、OBB SAT/胶囊/球/三角形/GJK、平移 OBB 精确 TOI（`8.75/16.25 ms`）+ 通用凸体保守推进
- [x] **5.4 局部同步、求解岛与权威提交 (`simulation/physics/local_solver.hpp`)**：TOI 复检预约、局部求解岛 PGS 冲量+摩擦、唯一权威提交
- [x] **5.5 可插拔物理后端适配器 (`simulation/physics/physics_backend_adapter.hpp`)**：`IPhysicsBackend` 统一契约（`GsNative` / Jolt / PhysX 适配器接口）、单调时间门控与 4 次乱序确定性摘要验证 (`test_ecosystem_integrations`)

---

## 6. 世界系统、道路网络、车辆控制与场景执行 (`docs/vehicle-control.md`, `docs/scenario-system.md`)

- [x] **6.1 ECS 实体组件存储 (`simulation/world/ecs_world.hpp`)**：稳定 ID + 代次延迟槽位复用、阶段 `08` 结构命令缓冲、卸载 Mesh 不影响动力学
- [x] **6.2 道路网络与交通规则 8 模块 (`simulation/road/road_network.hpp`)**：全部 8 模块 + 内置直道与 `.xodr` 解析
- [x] **6.3 主车控制接入、权威仲裁与锁存 (`simulation/control/vehicle_control.hpp`)**：5 控制域、按域权威与 `authority_generation`、阶段 `01/06/07` 锁存，通过 **P0-1**
- [x] **6.4 执行器、主车动力学与统一底盘传感器 (`simulation/vehicle/vehicle_dynamics.hpp`)**：延迟/死区/限幅/一阶响应、外部绕过、`ConstantVelocity` + `KinematicBicycle`、`ChassisSensor` 7 字段组
- [x] **6.5 6 类运动模型与多速率 NPC LOD (`simulation/scenario/scenario_executor.hpp`)**：6 类 `IMotionModel` + `NpcLodManager`（`f_min` 硬约束、TTC 升档、滞回+驻留降档）
- [x] **6.6 OpenSCENARIO `.xosc` 解析与 `esmini` 兼容执行适配器 (`simulation/scenario/xosc_parser.hpp`, `simulation/scenario/esmini_adapter.hpp`)**：纯 C++17 `.xosc` 解析（`$Param`、6 类条件、4 类动作、不支持特性显式诊断）、可运行 `examples/cut_in_scenario.xosc` & `examples/map01_cut_in/`、`EsminiCompatibleAdapter`（版本锁定能力清单与单写入者保护，`test_xosc_parser` 7/7 + `test_ecosystem_integrations` 通过）
- [x] **6.7 天气与动态环境 (`simulation/weather/weather_system.hpp`)**：全局预设、区域/实例覆盖与大气透射率 `T(R)`

---

## 7. Vulkan 1.3 照片级渲染架构与 GPU 场景系统 (`docs/rendering-architecture.md`, `docs/performance-budget.md`)

- [x] **7.1 Linux 无窗口 Vulkan 1.3 RHI、真实 VMA 3.0.1 与外部 FD 互操作 (`engine/rhi/vulkan/`)**：
  - 集成真实 **VMA (`vk_mem_alloc.h`)** 显存分配器与统计 + 分类显存预算（RTX 5070 10 GB / 5080 14 GB）
  - 完整能力探测（缺必需特性返回 `kHardwareCapabilityMissing` 不静默降级）、Timeline Semaphores、UUID 校验 `VkPipelineCache`、GPU Timestamp Queries
  - 实测 `VK_KHR_external_memory_fd` 导出有效 POSIX FD（`vkGetMemoryFdKHR` + `fstat` 通过）及 `VK_KHR_external_semaphore_fd` 导出路径
- [x] **7.2 GPU 场景表 (`engine/scene/gpu_scene.hpp`)**：`MeshTable`、`InstanceTable`（稳定 ID + 代次 + 脏区间 + 延迟回收）、`MaterialTable`、`ViewTable`
- [x] **7.3 多相机 32 位可见性掩码、间接绘制与 `VK_KHR_multiview` 对照 (`engine/renderer/visibility/`, `engine/renderer/raster/multiview_pass.hpp`)**：32 位 `cameraMask`（11 相机 `0x7FF`）、前缀和压紧 `VkDrawIndexedIndirectCommand`（溢出显式上报）、实测 4 视图 `VK_KHR_multiview` 与按视图间接绘制对照
- [x] **7.4 Render Graph 编译器 (`engine/renderer/graph/render_graph.hpp`)**：Kahn 拓扑排序、死分支裁剪（仅几何真值裁剪光照/ISP/RT，纯状态 0 Pass）、环路与缺失生产者报错
- [x] **7.5 Vulkan 1.3 照片级光追路径追踪主路径 + 3 级 DDGI + A-Trous 双边去噪 ISP (`engine/renderer/raytracing/photoreal_vulkan_renderer.hpp`, `engine/shaders/{photoreal_pt,ddgi_update,denoise_isp}.comp`)**：
  - 统一透视 & 190° 鱼眼（`RayDirectionLut`）在真实 `VK_KHR_acceleration_structure` 三角网格 BLAS/TLAS 上执行 `GL_EXT_ray_query` 多反弹路径追踪（动态车辆原地更新 TLAS 不重建静态 BLAS）
  - 绑定真实 2K CC0 PBR 贴图（`Asphalt020L`/`ph_asphalt_02`/`Concrete040`/`Bricks075A`/`ph_plastered_wall` 法线/粗糙度/色彩）与 4 套 2K 纯天空 HDRI（晴天/阴雨/金黄日落/晴夜）
  - 实装软面积太阳阴影、车底与树影接触阴影、2–3 反弹漫反射 GI + 真实 3 级 DDGI 探针更新（768 探针 `15/50/150 m`）、双层金属清漆/玻璃折射/湿路水洼真实光追反射、发光 LED 车灯与红绿灯、3×3 噪点抑制 + 3 Pass A-Trous 保边双边去噪 + Bloom + ACES Filmic ISP + `RGB24`/`RGBA32`/`NV12`/`YUV420` + 无滤波精确真值 ID/深度/法线输出
  - 已在 `gs_sim_server --quality photoreal` 完整接入并通过 `test_vulkan_photoreal`、`test_e2e_acceptance` 及 16 SPP 晴天/湿路/黄昏/190° 鱼眼实图目视质检
- [x] **7.6 时域历史重置管理器 (`engine/renderer/temporal_history.hpp`)**：全部 6 类重置事件 + 纯 ENU 换块保留历史
- [x] **7.7 性能剖析、11 阶段 GPU 遥测与 Config A/B/C 多相机基准 (`engine/renderer/camera_suite_benchmark.hpp`)**：实测 11 阶段全非零 GPU 时间戳、Config A (7 路) / B (7 路) / C (11 路) 全视图非空渲染基准与 1 km × 1 km 250 实体压力基准
- [~] **7.8 实体 NVIDIA RTX 5070/5080 性能长稳与 CARLA UE5 实机对照 (`tools/benchmark/carla_ab_harness.py`)**：
  - *已实现并验证*：锁定元数据 A/B 对照与 Config A/B/C 带宽/链路可行性工具、1 km × 1 km 压力基准与 11 阶段 GPU 遥测全部通过测试
  - *受限于物理硬件环境*：实体 RTX 5070/5080 上 20/30 Hz 30 分钟长稳、NVIDIA 闭源 NRD/RTXGI-DDGI 二进制 SDK 与 CARLA UE5 实体对照跑分需在配备实体 NVIDIA GPU 与 CARLA 的宿主机执行

---

## 8. 传感器成像与测量模型 (`docs/sensor-system.md`)

- [x] **8.1 设备与输出流标识注册表 (`sensors/stream_registry.hpp`) (P1-4)**：同源双流独立去重/回调/退订与真值权限隔离
- [x] **8.2 Ideal / Realistic 双层架构与故障注入**：独立 RNG 流与 5 类故障注入（`freeze`/`beam_drop`/`delay`/`drift`/`lock_loss`）
- [x] **8.3 相机数学模型 `ICameraModel` (`sensors/camera/models/`)**：`Pinhole`、`BrownConrady`、`OpenCvFisheye`、`KannalaBrandt`（≥190°）
- [x] **8.4 GPU 射线方向 LUT 缓存与误差验证 (`sensors/camera/distortion/`)**：内参键缓存（外参变更不重建）、角误差 `< 1e-5 rad`，已直接接入 Vulkan 鱼眼路径追踪
- [x] **8.5 像素格式转换与内存布局校验 (`sensors/camera/isp/`)**：`RGB24`/`RGBA32`/`NV12`/`YUV420`、4:2:0 偶宽高检查、平面边界/重叠/步长校验与组合 A/B/C 规格
- [x] **8.6 非相机多传感器测量模型**：LiDAR（`E_rx`/多回波/跨步整圈）、USS（温度声速/盲区拦截/串扰）、mmWave Radar、IMU（比力+杆臂）、GNSS（double WGS84+失锁）、Ground Truth

---

## 9. 服务器-客户端通信、C ABI、ROS 2、CUDA 互操作与 HIL (`docs/server-client.md`, `docs/hil-architecture.md`)

- [x] **9.1 分层通信协议与跨进程三通道 (`interfaces/network/`, `interfaces/shared_memory/`, `app/ipc_server.hpp`)**：44B 小端协议、UDS/TCP + POSIX `ShmRingChannel`，通过真实多 OS 进程 `fork`/`execv` 联调（`test_cross_process_ipc` 3/3 通过）
- [x] **9.2 7 组核心 RPC、缓冲租约 P0-3、同步三档屏障 P0-4、动态订阅 P1-1**：全部通过单元测试与跨进程实测
- [x] **9.3 HIL 逐路流水线与接收端组帧 (`interfaces/hil/`, `app/hil_receiver_main.cpp`)**：流目录冻结、混合 20/30 Hz `FrameGroupID` + 位图、EDF 发送、原子组帧（`100%` 完整、`0` 错帧）、`DeliveryAck` 与 `pacing_version`
- [x] **9.4 ROS 2 / DDS CDR 桥接与 Vulkan↔CUDA `OPAQUE_FD` 动态互操作 (`interfaces/ros/`, `interfaces/cuda/`)**：7 类标准 ROS 2 消息 RTPS CDR 编解码 + QoS + 通道隔离 + UDP；CUDA 驱动 `dlopen("libcuda.so.1")` 零链接依赖动态探测 + `BufferLease` 绑定 + `memfd`/`eventfd` 零拷贝回退验证 (`test_ecosystem_integrations`)
- [~] **9.5 HIL 实体硬件台架验收 (P1-3)**：
  - *已实现并验证*：四类截止时间监控（区分 `REALTIME_DEADLINE_EXCEEDED` 与 `DELIVERY_ACK_TIMEOUT`）、端到端 P50/P95/P99/Max 与 PTP 误差越界判无效均已通过单元测试与跨进程实测
  - *受限于物理台架硬件*：真实 25GbE/10GbE 跨机链路、物理域控视频注入板卡与硬件 PTP 主时钟联调需在物理 HIL 台架完成
- [x] **9.6 稳定 C ABI 与 C++14 封装 (`interfaces/c_api/`, `interfaces/cpp/`)**：纯 C11 与严格 `-std=c++14` 验证通过

---

## 10. 资产库管理与离线地图工具链 (`docs/asset-library.md`, `docs/asset-specification.md`, `docs/ai-agent-blender-map-pipeline.md`, `docs/map-toolchain-development-plan.md`)

- [x] **10.1 本地 CC0 资产管理器 CLI 与真实试点素材库 (`tools/asset_manager/`, `asset_library/`)**：纯文件系统 + 可重建 `index.json`、7 组 Schema + 6 权矩阵、SHA-256 校验、反查、ambientCG/Poly Haven 官方 API 拉取并实测入库 **16 个真实 CC0 资产（0 问题）**
- [x] **10.2 C++17 OpenDRIVE 离线地图转换器 (`tools/map_converter/`)**：解析 `.xodr` 并自动生成/转换全部 6 张标准地图 `Map01`–`Map06`
- [x] **10.3 C++17 资产离线编译器 + 真实 `meshoptimizer` + BC5/BC7 打包 (`tools/asset_compiler/`)**：链接真实 `libmeshoptimizer` 执行顶点缓存/过绘制/顶点抓取优化、`meshopt_simplify` LOD1/LOD2 与 `meshopt_buildMeshlets`（100% 保留图元映射表，缺映射拦截）、BC7/BC5 Mipmap 纹理描述符、独立 `maps/<MapName>/` 打包与 `--export-slim`（零 Vulkan 依赖）
- [x] **10.4 独立地图质量验证器 (`tools/map_validator/`)**：实测 `Map01`–`Map06` 全部满足水平 `<= 1 cm`、高程 `<= 5 mm`、接缝 `<= 1 mm`、立交 6.0 m 隔离、保护掩码 0 违规与自相关重复度检测
- [x] **10.5 真实 Blender 4.0.2 无头制图与视频交付 — Milestone M3 (`tools/blender/generate_map.py`, `tests/test_blender_m3.py`)**：实跑 **Blender 4.0.2** `--background --factory-startup` 导入 `Map01` + 真实 `Asphalt020L` 2K 贴图 + HDRI，生成可移植 `.blend`、`0.0 m` 往返误差 GLB、Cycles 驾驶视角 PNG + 256 m 接缝顶视图，并用 `ffmpeg` 生成 H.264 `.mp4` 驾驶视频（4/4 通过）
- [~] **10.6 Level 2 无人值守编排与厂商无关 AI Agent 自动精修护栏 (`tools/map_generator/`, `tools/agent_refiner/`)**：
  - *已实现并验证 (`tests/test_toolchain.py` + `tests/test_l2_pipeline.py` 24/24 通过)*：4 尺度确定性路面与 `255.4–257.1 m` 跨缝主裂缝（256 m vs 128 m 重分块比特一致）、3 级增量缓存键、完整 `L2-01`..`L2-08` 验收、厂商无关 `AgentRefiner` + 3 类可插拔后端（`callable` / `generic_cli` / `frozen_replay`）、JSON Schema 导出、5 动作白名单与 `L2-05` 越权整批拒绝、无改善自动回滚、L3 4 项交接 Schema
  - *受限于外部工具环境*：在线多模态 AI Agent CLI（Antigravity/Gemini CLI、Claude Code、Codex CLI 或本地 VLM）未在本机配置凭据，精修闭环已通过只读沙箱 CLI 桩、进程内回调、离线决策零模型重放与护栏回归验证

---

## 11. 闭环架构评审验收基线汇总 (`docs/architecture-review.md`)

| 编号 | 验收项 | 状态 | 验证测试 |
|---|---|---|---|
| P0-1 | 控制授权与锁存（47 ms 命令 -> 70 ms / 50 ms / 49 ms 过期） | `[x]` | `test_world_vehicle_scenario` |
| P0-2 | 同刻执行阶段（碰撞/接管/采样同刻，线程乱序结果一致） | `[x]` | `test_runtime_scheduler` |
| P0-3 | 缓冲租约与回收（Reset 后旧租约延迟归还与重复释放隔离） | `[x]` | `test_server_client_hil` |
| P0-4 | 接收与缓冲解耦（2 槽交付 4 样本，缺包/重复/回调延迟有界） | `[x]` | `test_server_client_hil` |
| P1-1 | 跨步采集与动态订阅（半圈加入，按历史确认首个整圈） | `[x]` | `test_server_client_hil`, `test_runtime_scheduler` |
| P1-2 | 生命周期操作矩阵（在途 Step 遇 Pause/Stop/Reset/Reload/Checkpoint） | `[x]` | `test_runtime_scheduler` |
| P1-3 | 四类截止时间（区分接收超期与确认超时，非严格不改写旧组） | `[x]` | `test_server_client_hil`, `test_cross_process_ipc` |
| P1-4 | 设备与输出流标识（同源双流独立去重、回调与退订） | `[x]` | `test_sensors`, `test_server_client_hil` |
| P1-5 | 最小联调配置（正例前三步 4/5/7 样本，6 项负例 Ready 前定位） | `[x]` | `test_e2e_acceptance`, `test_assets_materials`, `test_cross_process_ipc` |
| P1-6 | 公共类型与接口归属（依赖无环、模拟后端可替换、无 GPU 核心独立构建） | `[x]` | 16/16 CTest + 17/17 `ldd` 零 GPU 审计 + `test_cpp14_client` |
