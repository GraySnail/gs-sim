# 自动驾驶仿真引擎实现清单与状态跟踪 (IMPLEMENTATION_STATUS)

> 本文档依据 `docs/` 下全部 19 份设计文档与 4 份配置示例整理而成，作为 `gs-sim`（Linux + C++17 + Vulkan 1.3 自动驾驶仿真引擎）开发与交付的唯一权威跟踪清单。
>
> **状态图例**：
> - `[x]` 已完整实现并通过自动化测试与实跑验证
> - `[~]` 已完整实现核心架构、算法、着色器与软件/模拟闭环验证；剩余仅受限于目标物理硬件或外部云/商业环境（已在条目后精确说明）
> - `[ ]` 尚未实现
>
> **最终全量验收基线（2026-12-29，Ubuntu 24.04 x86_64，GCC 13.3.0，Vulkan 1.3.275 / Mesa 25.2.8 Lavapipe `llvmpipe`，VMA 3.0.1，Jolt Physics v5.2.0，meshoptimizer 0.20，stb_image，Blender 4.0.2，ffmpeg）**：
> - **CTest 全量测试（含 Vulkan 1.3 光追）**：**21/21 测试集 100% 通过**（新增 `test_multicam_overlap_svgf`、`test_bc_codec_and_streaming`、`test_jolt_and_calibrated_dynamics`、`test_gpu_lidar_radar`、`test_viz_mcap_and_ws`）
> - **严格无 GPU 构建（`-DGS_BUILD_GPU=OFF`）**：**15/15 无 GPU 测试集 100% 通过**（含 Jolt Physics v5.2.0、14-DOF/FMI 2.0 动力学与 `gs_sim_viz_bridge`）
> - **Python 离线工具链 + L2 流水线 + 真实 Blender 4.0.2 M3 + ISO 车辆标定自检**：**37/37 单元测试（`test_toolchain.py` 22 + `test_l2_pipeline.py` 11 + `test_blender_m3.py` 4）+ `calibrate_vehicle.py --self-test` 全部通过**
> - **无 GPU / 无 CUDA 依赖边界审计 (`ldd`) & C ABI 审计 (`nm`)**：全部无 GPU 二进制（`gs_sim_nogpu`、`gs_sim_client`、`gs_sim_hil_receiver`、`gs_sim_viz_bridge`、`map_converter`、`asset_compiler`、`libgs_sim_c_api.so` 等）**0 Vulkan / CUDA / X11 / Wayland 链接依赖**；`libgs_sim_c_api.so` **0 个 C++ `_Z*` 符号泄漏**
> - **CC0 真实实拍资产库 (`asset_library/`)**：通过 [`assets.lock.json`](assets.lock.json) + [`sync_assets.py`](tools/asset_manager/sync_assets.py) 从私有资产仓 `GraySnail/gs-sim-assets@v1.0.0` 锁定校验 **21 组资产 / 100 文件**，`index.json` **0 校验错误**
> - **Vulkan 1.3 照片级光追（SHaRC 多相机重叠 + SVGF 时域降噪）+ GPU LiDAR `.pcd` + MCAP 实测**：已完成晴天、湿路积水反射、金黄日落与 190° 鱼眼实拍出图目视质检，共享 TLAS GPU LiDAR 实测输出有效 `.pcd` 点云（2,738 点），`gs_sim_viz_bridge` 实测输出通过 CRC32 校验的 MCAP v1.0 录制包

---

## 0. 总体工程结构与构建边界 (`docs/project-structure.md`, `docs/sim-engine-design.md`)

- [x] **0.1 CMake + Ninja C++17 构建体系与工程级告警开关**：根 [CMakeLists.txt](CMakeLists.txt) 统一设置 `CMAKE_CXX_STANDARD=17`、`CMAKE_CXX_STANDARD_REQUIRED=ON`、`CMAKE_CXX_EXTENSIONS=OFF`、`CMAKE_POSITION_INDEPENDENT_CODE=ON`，并向全部 GS-Sim 自研目标启用 `-Wall -Wextra`（严格隔离第三方 `FetchContent` JoltPhysics），同时验证 `-DBUILD_SHARED_LIBS=OFF/ON` 与 `-DGS_BUILD_GPU=OFF` 干净构建
- [x] **0.2 模块化库目标与无环依赖边界**：`sim_core`、`sim_assets`、`sim_collision`（静态私有链接 Jolt Physics v5.2.0）、`sim_world`、`sim_runtime`、`sim_gpu`、`sim_sensors`、`sim_io`、`sim_viz`（零 ROS / 零 GPU 可视化库）、`gs_sim_c_api`（独立共享库，`gs_sim_c_api.cpp` 已从 `sim_io` 去重并仅编入 `gs_sim_c_api`）、`sim_app_lib`/`sim_app_nogpu_lib`、`gs_sim_server`、`gs_sim_nogpu`、`gs_sim_client`、`gs_sim_hil_receiver`、`gs_sim_viz_bridge`、`map_converter`、`asset_compiler` 原生无环链接
- [x] **0.3 无 GPU 依赖验收**：`ldd` 审计全部无 GPU 可执行文件、共享库（含 `sim_viz` / `gs_sim_viz_bridge` / `libgs_sim_c_api.so`）与测试均为 0 Vulkan / CUDA / X11 / Wayland 依赖
- [x] **0.4 C ABI 与 C++14 兼容客户端**：[interfaces/c_api/gs_sim_c_api.h](interfaces/c_api/gs_sim_c_api.h)（纯 C11 校验通过）与 [interfaces/cpp/gs_sim_cpp14.hpp](interfaces/cpp/gs_sim_cpp14.hpp)，[tests/test_cpp14_client.cpp](tests/test_cpp14_client.cpp) 动态链接 `libgs_sim_c_api.so.1` 且严格 `-std=c++14`（`__cplusplus=201402`）编译运行通过
- [x] **0.5 离线着色器编译与第三方头文件隔离**：[engine/rhi/vulkan/CMakeLists.txt](engine/rhi/vulkan/CMakeLists.txt) 通过 `glslangValidator -V` 离线编译全部 **13 个 SPIR-V 着色器**（`perspective_pbr.vert`/`.frag`、`fisheye_raycast.comp`、`ray_query_rt.comp`、`multiview_pbr.vert`/`.frag`、`ddgi_update.comp`、`sharc_resolve.comp`、`svgf_temporal.comp`、`photoreal_pt.comp`、`denoise_isp.comp`、`lidar_rt.comp`、`radar_rt.comp`）；在 `engine/assets/texture_loader.cpp` 与 `engine/renderer/raytracing/photoreal_vulkan_renderer.cpp` 双侧隔离 `#define STB_IMAGE_STATIC`，杜绝跨翻译单元及共享库边界的 `stb_image` 符号冲突
- [x] **0.6 公共头文件独立包含检查**：`sim_core`（[engine/core/](engine/core/)）公共契约头文件无反向业务依赖

---

## 1. 统一核心与坐标系统 (`docs/coordinate-system.md`, `docs/project-structure.md`)

- [x] **1.1 精确时间表示 (`engine/core/time/rational_time.hpp`)**：精确有理数 `RationalTime {num, den}`、全路径 128 位防溢出算术与 `p/q Hz -> ns` 转换（30 Hz 与 29.97 Hz 零漂移），通过 `test_core`
- [x] **1.2 Linux 平台单调时钟适配 (`engine/core/platform/linux_platform.hpp`)**：`LinuxMonotonicWallClock` 基于 `CLOCK_MONOTONIC` + `timerfd`/`eventfd` 实现可中断休眠（收到 Stop/Shutdown 立即唤醒无阻塞）与 `VirtualWallClock` 测试桩
- [x] **1.3 基础数学类型 (`engine/core/math/math_types.hpp`)**：列主序 `Mat4f`、`Vec3f`/`Vec3d`、归一化四元数 `Quatf(x,y,z,w)`、欧拉角 `Rz(yaw)·Ry(pitch)·Rx(roll)`、刚体变换 `Transform3f`、Hermite/SLERP
- [x] **1.4 地理坐标转换 (`engine/core/math/geo_coord.hpp`)**：双精度 WGS84 ↔ ECEF ↔ ENU（先做差再转 ENU 基向量，支持正高大地水准面改正及无地理参考显式报错）
- [x] **1.5 大场景 256 m 整数分块 ENU 坐标**：`ChunkedEnuPos {int32_t tile_x, tile_y; Vec3f local}` 跨块整数差计算，通过负坐标与百万米远距回归
- [x] **1.6 坐标系约定与 `TransformGraph::Lookup`**：ENU / Vehicle / Camera 光学系 / Pixel / Road；完整拦截缺失帧、跨代次、循环及多父节点冲突
- [x] **1.7 公共契约类型与接口 (`engine/core/types/`, `engine/core/interfaces/`)**：`EntityId`、`ExecutionPhase (01..11)`、`MotionSegment`、`CollisionEvent`、`MaterialHandle`、`VehicleCommand`、`SensorSampleHeader`、`BufferLease`、`IWorldSnapshotView`、`IRaycastBackend`、`IMaterialDatabase`、`DeterministicRng`
- [x] **1.8 统一日志与性能监控基座 (`engine/core/diagnostics/metrics.hpp`)**：`MetricsRegistry` 非阻塞 `try_to_lock` O(1) 有界环形窗口统计（count/mean/P95/P99/max）、拥塞丢样计数与 JSON 导出

---

## 2. 仿真运行时与状态采样 (`docs/simulation-runtime.md`)

- [x] **2.1 统一仿真时钟 (`simulation/clock/simulation_clock.hpp`)**：1 小时 30 Hz（108,000 帧）零累积漂移验证通过 (`test_runtime_scheduler`)
- [x] **2.2 三种时间推进模式**：`synchronous`、`real_time`（先节拍等待后执行 pace-before-execute、非严格单调非降 `S` 无突发追赶 + 严格超期报错停机）、`fast`（非同步 `Step()` 返回 `MODE_MISMATCH`）
- [x] **2.3 固定步长校验与可选整数逻辑刻度**：周期/相位与多步传递因果环 `CAUSAL_DEPENDENCY` 检测；可选整数逻辑刻度（排除 NPC/碰撞/一次性事件，溢出回退有理数队列）
- [x] **2.4 主事件调度器与同刻 11 阶段执行 (`simulation/scheduler/master_scheduler.hpp`)**：最小堆键 `(logical_time, stage, stable_task_id, intra_task_seq)`、`WaitingTable` 跨步等待管理、阶段 `01..11` 防重入与 **P0-2** 线程乱序不变性
- [x] **2.5 跨步采集状态机 (`simulation/scheduler/cross_step_acquisition.hpp`)**：10 Hz 360° 旋转 LiDAR 在 1/30 s 步长分步采集、滚动快门、USS 窗、检查点序列化与 Stop/Reset 清理
- [x] **2.6 不可变世界快照池 (`simulation/snapshot/world_snapshot.hpp`)**：只读发布、CPU 引用计数 + `MarkGpuComplete` 协同回收、槽位代次校验与 `WorldSnapshotPool` 泄漏/重置清理修复（`RetireAllForReset`）
- [x] **2.7 独立状态采样服务 (`simulation/sampling/state_sampling_service.hpp`)**：纯只读 `SampleAt`/`SampleBatch`/`SampleRange`、断点与代次隔离、线性/三次 Hermite（`2/3 m`）、SLERP、累计车轮转角（`360°`）、常速/常加外推（`0.222 mm`）及启动期最坏状态龄校验
- [x] **2.8 确定性随机数、回放与安全边界检查点 (`simulation/replay/replay_checkpoint.hpp`)**：独立 RNG 派生、JSON/校验和二进制检查点保存与恢复、`ReplayLog::Diff` 首个分歧定位及三模式等轨迹回放

---

## 3. 配置管理、生命周期与监控 (`docs/operations.md`, `docs/examples/*.yaml`)

- [x] **3.1 四文件 YAML 配置加载与冻结 (`engine/assets/config_loader.hpp`)**：完整解析 `docs/examples/*.yaml` 与 `examples/map01_cut_in/*.yaml`（`schema_version: 1`）、相对路径解析、单一真源校验、严格未知 YAML 键拦截（顶层与嵌套白名单 `CheckAllowedKeys`）、`Ready` 前冻结及 SHA-256 指纹
- [x] **3.2 启动期跨模块校验与 6 项强制负例**：结构化诊断精确拦截全部 6 项负例及 `MAP_VERSION_MISMATCH`/`MAP_ASSET_MISSING`
- [x] **3.3 独立地图包加载 (`engine/assets/mesh_asset.hpp`)**：支持 `builtin/straight_road_v1` 与离线独立 `map.json` 只读加载、防路径穿越与 SHA-256 校验
- [x] **3.4 生命周期状态机与操作矩阵 (`simulation/runtime/lifecycle_controller.hpp`)**：完整状态图、死锁与 TOCTOU 竞态修复及 **P1-2** 并发操作矩阵
- [x] **3.5 最小联调正例验收 (P1-5)**：直接加载 `docs/examples/run.yaml` 验证前三步样本 `4, 5, 7`、主车 10 次提交、`1/3 m` 解析位移与第 3 步完整 LiDAR 交付（含照片级光追模式 `test_e2e_acceptance` 12/12 通过）

---

## 4. 物理材质与高精度资产/纹理系统 (`docs/physical-material.md`, `docs/asset-specification.md`, `docs/rendering-architecture.md`)

- [x] **4.1 统一物理材质数据库 (`engine/materials/material_database.hpp`)**：5 物理域（`optical`/`lidar [905/1550nm]`/`radar`/`acoustic`/`contact`）、5 类别、多版本 `Resolve`/`Evaluate`，并通过规范映射 `PhotorealSlotToBuiltinMaterialId` 统一光学/光追/LiDAR/Radar 材质槽位真源
- [x] **4.2 物理守恒与严格标定闸门**：非负能量与 `R+T+A<=1` 校验、`strict_calibration` 拒绝近似材质、LiDAR 反射率独立于 RGB、环境衰减与表面响应严格解耦
- [x] **4.3 动态表面状态覆盖 (`simulation/weather/weather_system.hpp`)**：按实例/区域维护水膜、湿滑度、污染物、积雪、温度、结冰，不修改共享模板
- [x] **4.4 汽车多层车漆与玻璃模型**：金属颗粒+双层清漆透射衰减与玻璃 Beer-Lambert 吸收 `exp(-a*d)`，已在材质库与 Vulkan 光追着色器双重验证
- [x] **4.5 单路径 `.gstex` BC5/BC7 纹理、完整 glTF 2.0 PBR 资产与分块 BLAS 流送 (`engine/assets/bc_codec.cpp`, `engine/assets/texture_loader.cpp`, `engine/assets/mesh_asset.cpp`, `engine/streaming/chunk_streamer.cpp`, `engine/renderer/raytracing/map_streaming_bridge.cpp`)**：
  - 纯 CPU 单路径 BC5（法线）/ BC7（sRGB 反照率 & 线性 ORM/粗糙度）`.gstex` 编解码器（含磁盘缓存与去重）+ Vulkan 4:1 原生块压缩显存上传（`test_bc_codec_and_streaming` 通过）
  - 集成隔离版 `stb_image` 加载真实 2K CC0 PBR 贴图（完整 Mipmap 链）与 4 套 2K `.hdr` 天空全景
  - 完整外部 glTF 2.0 `.gltf`+`.bin` / `.glb` 导入器：解析 `COLOR_0` 顶点权重、`materials[]`/`textures[]`/`images[]`（外部相对 URI / base64 / 内嵌 GLB `bufferView`）、`alphaMode`（`OPAQUE`/`MASK`/`BLEND`）、`KHR_materials_transmission` / `KHR_materials_ior`，实测导入 Poly Haven `concrete_road_barrier_02`、`street_lamp_01`、`fire_hydrant` 并转换 ENU Z-up
  - 平滑曲面多部件车辆（Sedan 3,996 面 / SUV 4,036 面，独立车漆/深色反射玻璃/内饰/宽体贯穿式 LED 尾灯/前大灯/双出排气/5 辐轮毂与轮胎）、3D 立体窗格多楼层建筑、24 分枝+262 叶簇真实树木、龙门红绿灯及含 `COLOR_0` 路面变化权重的延展街道（`test_photoreal_assets` 9/9 通过）
  - 5 档驻留半径流送状态机与速度/路线预取前瞻，已通过 `MapStreamingSceneBridge` 接入 `SimEngineApp` 执行分块静态 BLAS 与每资产 PBR 材质动态流送与卸载

---

## 5. 碰撞检测、局部物理与 Jolt Physics 唯一后端 (`docs/physics-system.md`)

- [x] **5.1 碰撞代理与四档交互矩阵 (`simulation/collision/collision_proxy.hpp`)**：OBB/胶囊/球/静态网格/触发区、4 档策略矩阵、轮胎接地层与车身碰撞层分离
- [x] **5.2 多速率区间宽相与静态网格 BVH (`simulation/collision/broadphase.hpp`)**：256 m 分块静态网格 BVH + 动态空间哈希 + 保守扫掠 AABB
- [x] **5.3 时间对齐、窄相与精确 Hermite CCD (`simulation/collision/narrowphase_ccd.hpp`)**：同刻求交、OBB SAT/胶囊/球/三角形/GJK、平移 OBB 精确 TOI（`8.75/16.25 ms`）+ 通用凸体精确闭合速度上界 Hermite CCD 保守推进
- [x] **5.4 局部同步、求解岛与 Stage 03→04 权威提交 (`simulation/physics/local_solver.hpp`, `app/sim_engine_app.cpp`)**：TOI 复检预约、局部求解岛 PGS 冲量+摩擦、`OneWayResponse` 与静置接触修复、Stage `03 -> 04` `proposed_states` 唯一权威提交
- [x] **5.5 Jolt Physics v5.2.0 唯一物理后端接入 (`simulation/physics/jolt_physics_backend.cpp`, `simulation/physics/physics_backend_adapter.hpp`)**：Jolt Physics v5.2.0（`CROSS_PLATFORM_DETERMINISTIC=ON`，静态私有链接于 `sim_collision`）通过 `IPhysicsBackend` 完整接入 `SimEngineApp`，支持单调时间门控、刚体接触、地形射线查询与 4 次乱序确定性摘要验证（`test_jolt_and_calibrated_dynamics` + `test_ecosystem_integrations` 通过）

---

## 6. 世界系统、道路网络、分级车辆动力学与场景执行 (`docs/vehicle-control.md`, `docs/scenario-system.md`)

- [x] **6.1 ECS 实体组件存储 (`simulation/world/ecs_world.hpp`)**：稳定 ID + 代次延迟槽位复用、阶段 `08` 结构命令缓冲、卸载 Mesh 不影响动力学
- [x] **6.2 道路网络与交通规则 8 模块 (`simulation/road/road_network.hpp`)**：全部 8 模块 + 内置直道与 OpenDRIVE `.xodr` 解析（支持 `<paramPoly3>` 曲线、负向 `-s` 方向与交叉口 `contactPoint` 拓扑拼接）
- [x] **6.3 主车控制接入、权威仲裁与锁存 (`simulation/control/vehicle_control.hpp`)**：5 控制域、按域独立 `authority_generation` 仲裁、阶段 `01/06/07` 锁存，通过 **P0-1**
- [x] **6.4 执行器、主车标定 14-DOF / FMI 2.0 动力学与统一底盘传感器 (`simulation/vehicle/`)**：
  - 执行器延迟/死区/限幅/一阶响应与外部绕过、`ConstantVelocity` + `KinematicBicycle`、`ChassisSensor` 7 字段组与 `ChassisCapabilityManifest` 如实能力宣告
  - **主车标定 14-DOF 车辆动力学 (`four_wheel_dynamics.cpp`, `tir_parser.cpp`)**：Pacejka `.tir` 单位与外倾角（camber）修正、半隐式车轮自旋积分、几何载荷转移，并在 `SimEngineApp` 中接入真实地形/地面高度查询
  - **安全加固 FMI 2.0 `.fmu` 联合仿真 (`fmi2_vehicle_model.cpp`)**：移除全部 `std::system` 调用、Zip Slip / 路径穿越加固解压与完整 `fmi2Status` 错误处理（`test_jolt_and_calibrated_dynamics` 通过）
  - **ISO 车辆动力学标定流水线 (`tools/vehicle_calibration/calibrate_vehicle.py`)**：支持 ISO 3888-2（双移线）、ISO 4138（稳态回转）、ISO 7401（阶跃转向）标定与 `--self-test` 全量验证
- [x] **6.5 6 类运动模型与多速率 NPC LOD (`simulation/scenario/scenario_executor.hpp`)**：6 类 `IMotionModel` + `NpcLodManager`（`f_min` 硬约束、TTC 升档、滞回+驻留降档，确保交通流 NPC 不挤占主车 14-DOF/HIL 预算）
- [x] **6.6 OpenSCENARIO `.xosc` 解析与 `esmini` 兼容执行适配器 (`simulation/scenario/xosc_parser.hpp`, `simulation/scenario/esmini_adapter.hpp`)**：纯 C++17 `.xosc` 解析（`$Param`、6 类条件、4 类动作、触发时刻精确求值与级联冻结、不支持特性显式诊断）、可运行 `examples/cut_in_scenario.xosc` & `examples/map01_cut_in/`、`EsminiCompatibleAdapter`（版本锁定能力清单与单写入者保护，`test_xosc_parser` 9/9 + `test_ecosystem_integrations` 通过）
- [x] **6.7 天气与动态环境 (`simulation/weather/weather_system.hpp`)**：全局预设、区域/实例覆盖与大气透射率 `T(R)`

---

## 7. Vulkan 1.3 照片级渲染架构与 GPU 场景系统 (`docs/rendering-architecture.md`, `docs/performance-budget.md`)

- [x] **7.1 Linux 无窗口 Vulkan 1.3 RHI、真实 VMA 3.0.1 与外部 FD 互操作 (`engine/rhi/vulkan/`)**：
  - 集成真实 **VMA (`vk_mem_alloc.h`)** 显存分配器与统计 + 分类显存预算（RTX 5070 10 GB / 5080 14 GB）+ `DEVICE_LOCAL` GPU 场景缓冲驻留
  - 完整能力探测（缺必需特性返回 `kHardwareCapabilityMissing` 不静默降级）、Timeline Semaphores、UUID 校验 `VkPipelineCache`、真实 GPU Timestamp Queries
  - 实测 `VK_KHR_external_memory_fd` 导出有效 POSIX FD（`vkGetMemoryFdKHR` + `fstat` 通过）及 `VK_KHR_external_semaphore_fd` 导出路径
- [x] **7.2 GPU 场景表 (`engine/scene/gpu_scene.hpp`)**：`MeshTable`、`InstanceTable`（稳定 ID + 代次 + 脏区间 + 延迟回收）、`MaterialTable`、`ViewTable`
- [x] **7.3 多相机 32 位可见性掩码、间接绘制与 `VK_KHR_multiview` 对照 (`engine/renderer/visibility/`, `engine/renderer/raster/multiview_pass.hpp`)**：32 位 `cameraMask`（11 相机 `0x7FF`）、前缀和压紧 `VkDrawIndexedIndirectCommand`（溢出显式上报）、实测 4 视图 `VK_KHR_multiview` 与按视图间接绘制对照
- [x] **7.4 Render Graph 编译器 (`engine/renderer/graph/render_graph.hpp`)**：Kahn 拓扑排序、死分支裁剪（仅几何真值裁剪光照/ISP/RT，纯状态 0 Pass）、环路与缺失生产者报错
- [x] **7.5 Vulkan 1.3 照片级光追主路径 + Bindless PBR + SHaRC + Albedo Demodulation SVGF + 3 级 DDGI + ACES ISP (`engine/renderer/raytracing/photoreal_vulkan_renderer.cpp`, `engine/shaders/{photoreal_pt,ddgi_update,sharc_resolve,svgf_temporal,denoise_isp}.comp`)**：
  - 统一透视 & 190° 鱼眼（`RayDirectionLut`）在真实 `VK_KHR_acceleration_structure` 三角网格 BLAS/TLAS 上执行 `GL_EXT_ray_query` 多反弹路径追踪（动态车辆原地更新 TLAS 不重建静态 BLAS），支持卷帘快门（rolling shutter）与步进式自动曝光（strided AE）
  - **Vulkan 1.2 Descriptor Indexing Bindless 材质底座**：256 槽 `bindless_tex[]`（`GL_EXT_nonuniform_qualifier` + `PARTIALLY_BOUND`）+ 动态 `PbrMaterialBuffer`，打破 8 槽贴图上限，每个 `.glb`/`.gltf` 资产自动通过单路径 `.gstex` BC5/BC7 管道绑定自身扫描 PBR 贴图；非不透明 BLAS 支持 `GL_EXT_ray_query` Alpha-Test (`MASK`) 镂空裁切遍历
  - **SHaRC 多相机共享辐射缓存 (`sharc_resolve.comp`)**：64 位原子打包 + Tombstone 墓碑槽位 + 仅存漫反射辐射（diffuse-only）+ 老化去重，显著提升重叠视场多相机效率（`test_multicam_overlap_svgf` 通过）
  - **每相机独立 SVGF + Albedo Demodulation + LDS 分块滤波 + GPU 直出紧排 ISP (`svgf_temporal.comp`, `denoise_isp.comp`)**：基于期望上一帧深度的遮挡剔除 + 每相机独立运动矢量 + 反照率解调/最终 A-Trous 复调；A-Trous 首遍（12×12 LDS Tile）与可分离 Bloom H/V 采用 Workgroup Shared Memory 分块缓存；ACES Filmic ISP 直接在 GPU 端编码紧排 `RGBA32`/`RGB24`/`NV12`/`YUV420` 输出至持久化宿主缓存暂存池（NV12 PCIe 回读降幅 62.5%，与 CPU 参考编码误差 ≤ 1 LSB），保留无滤波精确真值 ID/深度/法线输出
  - **单次提交多相机合批 + 零稳态分配 + Free-List GPU 几何 Arena (`photoreal_vulkan_renderer.cpp`, `vulkan_context.cpp`)**：`RenderCameraSuite` 复用命令缓冲与 Fence 将多达 16 路相机的 SHaRC/PT/SVGF/降噪/ISP/回读合批为单次 `vkQueueSubmit`（0 稳态暂存分配），静态/Bindless 描述符按 `scene_desc_epoch_` 脏追踪实现稳态 0 重写；`MapStreamingSceneBridge` 与 TLAS 更新采用合并 Free-List GPU 几何 Arena + 增量散射拷贝 + 延迟销毁队列，流送换块与重建过程 0 全量几何重载、0 `vkDeviceWaitIdle` 卡顿
  - **复杂光学与大气 + 3 级 DDGI 探针 (`ddgi_update.comp`)**：Snell 定律玻璃折射与 Beer-Lambert 吸收、植被背光 SSS、Rayleigh + Mie 大气透视、短距 Contact AO、环形滚动 DDGI + Chebyshev 可见性权重 + 主车 Z 轴跟踪（768 探针 `15/50/150 m`），已在 `gs_sim_server --quality photoreal` 完整接入并通过 `test_vulkan_photoreal`、`test_multicam_overlap_svgf`、`test_bc_codec_and_streaming`、`test_e2e_acceptance` 及实图目视质检
- [x] **7.6 时域历史重置管理器 (`engine/renderer/temporal_history.hpp`)**：全部 6 类重置事件 + 纯 ENU 换块保留历史
- [x] **7.7 性能剖析、真实 Vulkan GPU 时间戳与 Config A/B/C 多相机基准 (`engine/renderer/camera_suite_benchmark.hpp`)**：照片级渲染器配备 256 槽硬件时间戳查询池，单次合批下仍为每路相机独立写入 **8 个真实 Vulkan 时间戳**（`vkCmdWriteTimestamp` 逐 Pass 实测，严禁伪造合成拆分，未执行阶段如实归零）；Config A (7 路) / B (7 路) / C (11 路) 全视图非空渲染基准与 1 km × 1 km 250 实体 CPU 多视裁剪压力基准全部通过
- [~] **7.8 实体 NVIDIA RTX 5070/5080 性能长稳与 CARLA UE5 实机对照 (`tools/benchmark/carla_ab_harness.py`, `scripts/verify_rtx_gpu.sh`)**：
  - *已实现并验证*：锁定元数据 A/B 对照、Config A/B/C 带宽/链路可行性工具、`verify_rtx_gpu.sh` 一键实机验收脚本（含 1080p 预设渲染与 Config C 11 路多相机基准）、1 km × 1 km 压力基准与真实 GPU 时间戳遥测全部通过
  - *受限于物理硬件环境*：实体 RTX 5070/5080 上 20/30 Hz 30 分钟长稳、NVIDIA 闭源 NRD/RTXGI-DDGI 二进制 SDK 与 CARLA UE5 实体对照跑分需在配备实体 NVIDIA GPU 与 CARLA 的宿主机执行

---

## 8. 传感器成像与测量模型 (`docs/sensor-system.md`)

- [x] **8.1 设备与输出流标识注册表 (`sensors/stream_registry.hpp`) (P1-4)**：同源双流独立去重/回调/退订与真值权限隔离
- [x] **8.2 Ideal / Realistic 双层架构与故障注入**：独立 RNG 流与 5 类故障注入（`freeze`/`beam_drop`/`delay`/`drift`/`lock_loss`）
- [x] **8.3 相机数学模型 `ICameraModel` (`sensors/camera/models/`)**：`Pinhole`、`BrownConrady`、`OpenCvFisheye`、`KannalaBrandt`（≥190°）
- [x] **8.4 GPU 射线方向 LUT 缓存与误差验证 (`sensors/camera/distortion/`)**：内参键缓存（外参变更不重建）、角误差 `< 1e-5 rad`，已直接接入 Vulkan 鱼眼路径追踪
- [x] **8.5 像素格式转换与内存布局校验 (`sensors/camera/isp/`)**：`RGB24`/`RGBA32`/`NV12`/`YUV420`、4:2:0 偶宽高检查、平面边界/重叠/步长校验与组合 A/B/C 规格
- [x] **8.6 统一 GPU 光追 LiDAR/Radar 与多传感器测量模型 (`engine/renderer/raytracing/gpu_ranging_sensor.cpp`, `engine/shaders/{lidar_rt,radar_rt}.comp`, `sensors/`)**：
  - **统一共享 TLAS GPU 光追 LiDAR & 毫米波 Radar (`test_gpu_lidar_radar`)**：修正多径距离 `d1 + d2`、圆周角聚类（circular clustering）、角速度微多普勒（angular-velocity micro-Doppler）、ITU-R P.838/P.840 雨雾衰减、规范 `kPhotorealSlot` 材质反射率/RCS 查找、基于 SNR 的测量噪声与 `.pcd` NaN 过滤（`--dump-lidar`）
  - **CPU 非相机传感器与真实二进制 IPC 序列化**：修复 CPU LiDAR / Radar / USS / IMU / GNSS / Ground Truth 测量模型边界，并在 `app/sim_engine_app.cpp` 中使用紧凑真实二进制载荷序列化（零 dummy `0x5A`/全零占位缓冲）

---

## 9. 服务器-客户端通信、C ABI、ROS 2、CUDA 互操作、HIL 与零 ROS 可视化 (`docs/server-client.md`, `docs/hil-architecture.md`)

- [x] **9.1 分层通信协议与跨进程并发多客户端三通道 (`interfaces/network/`, `interfaces/shared_memory/`, `app/ipc_server.cpp`)**：44B 小端协议、并发多客户端 `gs_sim_server`、支持超过 64 KiB 的无截断 Camera / LiDAR / Radar 载荷传输、UDS + POSIX `ShmRingChannel`（含进程崩溃/TTL 过期租约回收）与非回环 `--tcp <host:port>` 客户端接入，通过真实多 OS 进程 `fork`/`execv` 联调（`test_cross_process_ipc` 通过）
- [x] **9.2 7 组核心 RPC、缓冲租约 P0-3、同步三档屏障 P0-4、动态订阅 P1-1**：全部通过单元测试与跨进程实测
- [x] **9.3 HIL 逐路流水线与接收端组帧 (`interfaces/hil/`, `app/hil_receiver_main.cpp`)**：流目录冻结、混合 20/30 Hz `FrameGroupID` + 位图、`HilFrameAssembler` 死锁修复与消除 7.68 GB 位图掩码异常分配、`HilEdfSender` 过期帧主动丢弃（expired shedding）、原子组帧（`100%` 完整、`0` 错帧）、`DeliveryAck` 与 `pacing_version`
- [x] **9.4 ROS 2 / DDS CDR 桥接与 Vulkan↔CUDA `OPAQUE_FD` 动态互操作 (`interfaces/ros/`, `interfaces/cuda/`)**：7 类标准 ROS 2 消息 RTPS CDR 编解码 + QoS + 通道隔离 + 分片 UDP（chunked UDP）；CUDA 驱动 `dlopen("libcuda.so.1")` 零链接依赖动态探测 + `cuCtxSetCurrent` 上下文激活 + `BufferLease` 绑定 + `memfd`/`eventfd` 零拷贝回退验证 (`test_ecosystem_integrations`)
- [~] **9.5 HIL 实体硬件台架验收 (P1-3)**：
  - *已实现并验证*：四类截止时间监控（区分 `REALTIME_DEADLINE_EXCEEDED` 与 `DELIVERY_ACK_TIMEOUT`）、端到端 P50/P95/P99/Max 与 PTP 误差越界判无效均已通过单元测试与跨进程实测
  - *受限于物理台架硬件*：真实 25GbE/10GbE 跨机链路、物理域控视频注入板卡与硬件 PTP 主时钟联调需在物理 HIL 台架完成
- [x] **9.6 稳定前向兼容 C ABI 与 C++14 封装 (`interfaces/c_api/`, `interfaces/cpp/`)**：`libgs_sim_c_api.so.1.0.0` 独立版本化共享库（`gs_sim_c_api.cpp` 唯一编译归属，零 `_Z*` 符号泄漏）、纯 C11 与严格 `-std=c++14` 验证通过
- [x] **9.7 零 ROS / 零 GPU 可视化协议栈 (`sim_viz`, `interfaces/viz/`, `app/viz_bridge_main.cpp`, `test_viz_mcap_and_ws`)**：
  - 纯 C++17 分块 MCAP v1.0 录制器（含 CRC32 校验与统计索引）
  - 原生 Foxglove WebSocket 服务（直接对接 Lichtblick / Foxglove Studio 实时多相机、LiDAR 点云、车辆位姿与 3D 场景可视化）
  - 默认回环加固的内置 Web 控制面板（`--bind 127.0.0.1`、`--auth-token` Bearer/`X-GS-Sim-Token` 鉴权、`--mcap-dir` 目录边界与符号链接/路径穿越防护）与 `gs_sim_viz_bridge --observer-only`（被动 `ClientRole::kObserver` 不抢占步进控制权）

---

## 10. 资产库管理与离线地图工具链 (`docs/asset-library.md`, `docs/asset-specification.md`, `docs/ai-agent-blender-map-pipeline.md`, `docs/map-toolchain-development-plan.md`)

- [x] **10.1 本地 CC0 资产管理器 CLI 与锁定资产库 (`tools/asset_manager/`, `assets.lock.json`, `asset_library/`)**：纯文件系统 + 可重建 `index.json`（含 `deduplicated_assets` 去重统计与缓存一致性校验）、7 组 Schema + 6 权矩阵、SHA-256 校验与反查；`sync_assets.py` 支持网络/子进程超时控制与冗余文件（extra-file）检测，通过 `GraySnail/gs-sim-assets@v1.0.0` 锁定校验 **21 组资产 / 100 文件（0 问题）**
- [x] **10.2 C++17 OpenDRIVE 离线地图转换器 (`tools/map_converter/`)**：解析 `.xodr` 并自动生成/转换全部 6 张标准地图 `Map01`–`Map06`，支持基于 `elevationLevel` 的立交桥/高架分层分类；升级为非白盒 PBR 道路网格生成器——输出 10 类真实 PBR 道路/细节材质（含 `mat_asphalt_patch`、`mat_crack_tar`、`mat_manhole_iron`、`mat_storm_drain`）、基于 OpenDRIVE `(s, t_rel)` 的 4 通道 `COLOR_0` 顶点路面变化权重（沥青老化/轮辙油渍/积水微洼/路缘污垢）与确定性几何贴附细节（修补块/沥青灌缝/铸铁井盖/雨水箅子），经 `asset_compiler` 与 `MapStreamingSceneBridge` 无损直通至光追着色器
- [x] **10.3 C++17 资产离线编译器 + 真实 `meshoptimizer` + `.gstex` BC5/BC7 打包 (`tools/asset_compiler/`)**：链接真实 `libmeshoptimizer` 执行顶点缓存/过绘制/顶点抓取优化、`meshopt_simplify` LOD1/LOD2 与 `meshopt_buildMeshlets`、伴生 `primitive_mappings.json` 往返无损保留图元映射表（缺映射拦截）、`.gstex` BC7/BC5 Mipmap 纹理编译、独立 `maps/<MapName>/` 打包与 `--export-slim`（零 Vulkan 依赖）
- [x] **10.4 独立地图质量验证器 (`tools/map_validator/validator.py`)**：实测 `Map01`–`Map06` 全部满足水平 `<= 1 cm`、高程 `<= 5 mm`、接缝 `<= 1 mm`、立交 6.0 m 隔离、保护掩码 0 违规、`_lod2.glb` 校验与回退告警及自相关重复度检测
- [x] **10.5 真实 Blender 4.0.2 无头制图与视频交付 — Milestone M3 (`tools/blender/generate_map.py`, `tests/test_blender_m3.py`)**：实跑 **Blender 4.0.2** `--background --factory-startup` 导入 `Map01` + 真实 `Asphalt020L` 2K 贴图 + HDRI，生成可移植 `.blend`、`0.0 m` 往返误差 GLB、Cycles 驾驶视角 PNG + 256 m 接缝顶视图，并用 `ffmpeg` 生成 H.264 `.mp4` 驾驶视频（4/4 通过）
- [~] **10.6 Level 2 无人值守编排与厂商无关 AI Agent 自动精修护栏 (`tools/map_generator/`, `tools/agent_refiner/`)**：
  - *已实现并验证 (`tests/test_toolchain.py` + `tests/test_l2_pipeline.py` 33/33 通过)*：4 尺度确定性路面与 `255.4–257.1 m` 跨缝主裂缝（256 m vs 128 m 重分块比特一致）、3 级增量缓存键、完整 `L2-01`..`L2-08` 验收、厂商无关 `AgentRefiner` + 3 类可插拔后端（`callable` / `generic_cli` / `frozen_replay`）、JSON Schema 导出、5 动作白名单与 `L2-05` 重放校验/越权整批拒绝/变更增量传播（delta propagation）、无改善自动回滚、L3 4 项交接 Schema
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
| P1-6 | 公共类型与接口归属（依赖无环、模拟后端可替换、无 GPU 核心独立构建） | `[x]` | 21/21 CTest（15/15 无 GPU CTest）+ `ldd` 零 GPU 审计 + `nm` C ABI 审计 + `test_cpp14_client` |
