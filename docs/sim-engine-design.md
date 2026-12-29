# 自动驾驶仿真引擎总体设计

版本 v1.0 · 开发基线 · 适用对象为仿真、渲染、算法集成及 3D 美术团队

本项目在 Linux 上用 C++17 和无头 **Vulkan 1.3** 自研自动驾驶仿真与多传感器渲染能力，服务于硬件在环（HIL）和软件在环（SIL）。最大目标组合为 **7 路透视 + 4 路鱼眼**。交付边界涵盖多传感器观测、可选真值、接口元数据，以及通过独立零 ROS/零 GPU 可视化桥（`sim_viz` / `gs_sim_viz_bridge`）提供的 **分块 MCAP v1.0 遥测录制、Foxglove WebSocket 实时监控（对接 Lichtblick）与回环安全 Web 控制控制台**；大规模训练数据集编目、云端存储与自动化评分管理仍留给外部系统。

本文中“要求”表示已明确的需求，“建议”和“预算”表示可按硬件实测继续收敛的工程目标。各章节中的推进频率、动力学频率、底盘及其他传感器频率均为设计或验证算例，运行时以[实际生效配置](operations.md#配置层级与文件组织)为准。最新模块实现进度与回归清单同步维护于仓库根目录 `IMPLEMENTATION_STATUS.md`。

**核心决策**　原生支持 OpenSCENARIO XML 1.2 / 1.3 并保留 esmini 兼容适配，场景逻辑、控制器、运动模型和传感器分别调度；物理后端已锁定 **Jolt Physics v5.2.0**；主车采用高保真 **14-DOF（`.tir`）或 FMI 2.0 `.fmu`** 动力学，NPC 维持分级 LOD 动力学。传感器只读采样世界状态。在初始状态、外部输入、随机种子及场景规则相同的前提下，增减传感器或改变其频率、分辨率、采样策略，不得改变原有动力学积分序列、场景事件或结束原因。测试评价完全由外部系统负责。

## 专项设计导航

总体设计保留系统边界、决策依据和验收目标。下列 16 份专项设计展开已锁定接口、计算方法、数据布局和验证用例。

| 专项文档 | 适用工作 |
|---|---|
| [仿真运行时与状态采样](simulation-runtime.md) | 三种时间推进策略、时钟、快照与历史采样 |
| [统一坐标计算](coordinate-system.md) | World 与 ENU 同一坐标系（≤ 10 km 切平面）、地理转换和 256 m 分块单精度 |
| [渲染架构与 GPU 资源管理](rendering-architecture.md) | 两层 Vulkan 1.3 架构（Tier 1 混合光栅+光追 / Tier 2 路径追踪+SHaRC+SVGF+DDGI）、单路径 `.gstex` BC5/BC7 与 5 级 BLAS 流送 |
| [传感器成像与测量模型](sensor-system.md) | 理想与真实测量、像素格式、相机标定、统一 GPU 光追 LiDAR/Radar 与回波 |
| [物理材质与环境响应](physical-material.md) | 五域物理材质、光学分层、材料参数和环境影响 |
| [仿真资产库选型、授权与自动入库](asset-library.md) | 外部仓库 `gs-sim-assets@v1.0.0`（21 assets / 100 files）、许可、自动同步、预处理、验收和版本锁定 |
| [3D 资产制作与离线编译](asset-specification.md) | [OpenDRIVE 建网、编辑与发布](asset-specification.md#地图制作与发布)、`primitive_mappings.json` 往返、`.gstex` BC5/BC7 离线编译与资源入库 |
| [AI Agent 与 Blender 自动制图](ai-agent-blender-map-pipeline.md) | Blender 4.0.2 + 供应商无关 AI Agent 精修的 Level 2 无人值守生产及 Level 3 实景扩展 |
| [场景执行与多速率 NPC](scenario-system.md) | [道路网络与交通规则](scenario-system.md#道路网络与交通规则)、OpenSCENARIO 1.2/1.3 触发器、NPC 档位、控制权 |
| [主车控制、执行器与底盘传感器](vehicle-control.md) | 主车 14-DOF/.tir/FMI 2.0 动力学、ISO 标定、分域控制权与统一底盘状态 |
| [仿真服务器与客户端通信](server-client.md) | 并发多客户端 `SimIpcServer`、固定步屏障、SHM 崩溃/TTL 回收、`libgs_sim_c_api.so` 与外部评价边界 |
| [碰撞检测与局部物理求解](physics-system.md) | Jolt Physics v5.2.0 连续检测、阶段 03→04 权威回写与碰撞事件 |
| [HIL 多相机传输与接收](hil-architecture.md) | 2 帧在途流水线、`HilEdfSender` 过期卸载、NV12/YUV420 链路预算与四类截止时间 |
| [性能预算与测量方法](performance-budget.md) | RTX 5070/5080/3060 二进制 MiB/GiB 显存表、GPU 帧耗、数据吞吐与台架验收 |
| [工程目录与依赖边界](project-structure.md) | CMake 目标依赖、`sim_viz`/`gs_sim_viz_bridge`、零 GPU/零 C++ 符号泄漏审计 |
| [配置管理、性能监控与生命周期](operations.md) | 配置合并与严格未知键校验、`RecomputeConfigHash`、无窗口监控、启动与回收 |

## 独立工具链开发计划

[资产库管理与地图自动生成工具链开发计划](map-toolchain-development-plan.md)独立于下文的仿真引擎原型阶段。离线工具链在 Blender 4.0.2 中完成无人值守制图、画面检查、`primitive_mappings.json` 往返保真和目录迁移验证，再由 `asset_compiler` 编译为目标引擎运行包。

## 运行模式与验收目标

[时间推进策略](simulation-runtime.md#三种时间推进模式)独立于使用场景。仅同步模式接受客户端 Step，每次推进预设的固定步长。一次 Step 可覆盖多个内部事件，外部步长无需与传感器周期对齐。实时与 Fast 的 Tick 均由服务器驱动。[实时模式](simulation-runtime.md#实时节拍与过载)默认非严格，提前完成则等待，过载时保留每一帧并放慢，恢复后不追赶历史时间。Fast 完成到期工作后立即推进。三者共用调度器和多速率事件序列。

| 维度 | HIL 硬件在环 | SIL 软件在环 |
|---|---|---|
| 推进选择 | 正式台架验收显式启用 `real_time` 和 `strict: true`，违约报错并停止 | 按接入需要选同步、实时或 Fast |
| 速度 | Config C：RTX 5070 12 GB 持续 20 Hz 正式基线；RTX 5080 16 GB / 双卡 30 Hz | 允许低于实时，记录实时因子 |
| 画质 | Tier 1 实时混合光栅+选择性光追，在满足时序前提下对齐 UE5 对照场景 | Tier 1 或 Tier 2 照片级路径追踪（SHaRC + SVGF + 3 级 DDGI） |
| 渲染建议 | 光栅化与硬件光追结合，固定质量档 | 可提高 SPP、滚动快门、步进 AE 与多反弹精度 |
| 输出 | 同步图像（推荐 NV12/YUV420 或 GMSL2+GPUDirect）、测量值、时间戳及有效性 | 传感器观测、标定、可选真值及 `gs_sim_viz_bridge` MCAP v1.0 / Lichtblick 实时可视化 |

- **平台要求** 为 Linux（Ubuntu 24.04）、Intel i7/i9 和 NVIDIA 独显。以桌面 **RTX 5070 12 GB** 为首要生产基线（Config C 20 Hz，运行显存目标 10 GiB），**RTX 5080 16 GB** 为增强平台（Config C 30 Hz，运行显存目标 14 GiB），**RTX 3060 12 GB** 作为本地开发与真实 RTX 硬件功能验证平台（`./scripts/verify_rtx_gpu.sh`）。内存建议分别为 32 GB 和 64 GB。实测记录具体 CPU 代际、驱动和系统版本。
- **兼容要求** 为工程内部统一使用 C++17，旧工程通过稳定版本化 C ABI（`libgs_sim_c_api.so.1.0.0`，支持 C11 / C++14 与 `struct_size` 向前兼容校验）接入。支持严格无窗口运行，支持将相机数据输出至另一台 PC 或真实域控制器。性能估算假设渲染 GPU 无需同时承载感知网络。
- **视觉要求** 包含车辆漆面反射、玻璃反射与透射、湿路和积水、太阳直射与阴影、3 级 DDGI + SHaRC 间接光照、真实镜头畸变。同一套 Vulkan 1.3 BLAS/TLAS 同时复用服务于鱼眼成像、GPU 激光雷达与 GPU 毫米波雷达射线求交。
- **平台验收目标** 为 Config C（7+4）在 RTX 5070 12 GB 上持续 20 Hz、在 RTX 5080 16 GB 或双卡上持续 30 Hz；Config A/B 在双平台达成 30 Hz。三种组合都要实测，不能用单相机帧率折算验收。

透视相机默认 1920 × 1080，鱼眼默认 1280 × 1080。相机彩色图像仅支持 [RGB24、RGBA32、NV12、YUV420](sensor-system.md#相机像素格式与交付)（跨机以太网 HIL 推荐 NV12/YUV420）。覆盖[三种相机组合](sensor-system.md#输出规格与负载)，分别为 A（3+4）、B（7+0）和 C（7+4）。HIL 采用 2 帧在途流水线与 `HilEdfSender` 逐路发送，接收端以相同采样时刻所有到期通道构成的完整帧组交付，禁止用重复帧或插帧充数。接收端延迟、抖动与超时策略由台架契约确定。

## 仿真平台总体架构

平台划分为六个核心子系统，并在输出边界外挂独立的只读可视化与录制桥接层（`sim_viz` / `gs_sim_viz_bridge`）。仿真运行时统一管理时间和执行顺序，世界系统维护对象的真实运动状态。渲染位于 GPU 场景和传感器之间。关闭渲染后，仍能执行场景、回放控制输入、验证车辆轨迹、录制 MCAP 遥测及输出状态真值。

**地图交付。** 首版以 [Level 2 自动制图](ai-agent-blender-map-pipeline.md)为目标。OpenDRIVE 源地图离线生成基础环境 Mesh，经 Blender 4.0.2 与供应商无关 AI Agent 精修自动完成路面变化、环境布置与精修。手工编辑层可省略，预留 Level 3 实测约束。外部公共素材库（`GraySnail/gs-sim-assets`）仅供离线选材。每张地图拥有自包含的[独立目录](asset-specification.md#独立地图目录)，仿真通过[地图入口](operations.md#地图包加载)只读加载本图已编译的网格与 `.gstex` BC5/BC7 资源。

~~~mermaid
flowchart LR
    RT["① 仿真运行时 · 时钟、调度、确定性、回放"]
    WS["② 世界系统 · Jolt、道路、14-DOF/NPC、天气"]
    AS["③ 统一资产系统 · 网格、.gstex BC5/BC7、五域材质"]
    GS["④ GPU 场景系统 · Vulkan 1.3 两层渲染与共享 BLAS/TLAS"]
    SS["⑤ 传感器系统 · 相机、GPU LiDAR/Radar、USS、IMU/GNSS、底盘"]
    OS["⑥ 输出系统 · SimIpcServer、SHM、C ABI、HIL EDF"]
    VIZ["独立可视化与录制桥 · sim_viz / gs_sim_viz_bridge (kObserver)"]
    RT -->|输入事件和推进授权| WS
    RT -->|采样计划| SS
    AS -->|碰撞体与接触属性| WS
    AS -->|网格与 .gstex 材质| GS
    AS -->|传感器响应曲线| SS
    WS -->|实例与快照| GS
    WS -->|独立状态采样与只读快照| SS
    GS -->|图像和光追命中结果| SS
    SS -->|观测与标注| OS
    OS -->|传感器与底盘反馈| ECU["外部算法或域控制器"]
    ECU -->|控制命令经接口校验入队| RT
    OS -->|只读事件与真值| EV["外部评价系统"]
    OS -->|非阻塞观察流| VIZ
    VIZ --> MCAP["MCAP v1.0 / Foxglove WS (Lichtblick) / Web 控制台"]
~~~

| 子系统 | 负责维护的数据 | 交付给下游的内容 | 不能越过的边界 |
|---|---|---|---|
| ① Simulation Runtime | 逻辑时钟、事件队列、随机种子、输入日志和检查点 | 到期任务、统一时间戳和回放序列 | 不以显示刷新率推进世界 |
| ② World System | 场景状态机、道路关系、分域控制权、Jolt 碰撞与响应、14-DOF/FMI 2.0/NPC 运动历史及动态环境 | 按时刻查询的状态、事件和不可变快照 | 单个对象只有一个权威状态提交方 |
| ③ Unified Asset System | 资源版本、几何代理、`.gstex` BC5/BC7、五域材质库、语义映射及 5 级流送 | 由稳定 ID 引用的物理和视觉资源 | 视觉换级不能改变碰撞面、标签或运动 |
| ④ GPU Scene System | 实例缓冲、共享 BLAS/TLAS、DDGI/SHaRC、逐相机 SVGF、渲染图及 VMA 显存预算 | 指定视图的可见表面、辐射值、LiDAR/Radar 命中及完成信号 | GPU 任务完成顺序不能决定逻辑事件顺序 |
| ⑤ Sensor System | 标定、采样表、独立噪声流、曝光/滚动快门、时域历史及测量模型 | 带采样时间、有效性和标定版本的观测与真值 | 不能通过采样修改权威运动状态 |
| ⑥ Output System & Viz Bridge | 并发会话、帧组、SHM 租约（含崩溃/TTL 回收）、编码、传输、确认及旁路 MCAP/Foxglove WS | 向域控制器、SIL 客户端与旁路可视化工具交付只读观测 | 外部控制命令只经调度器按时间生效；观察端不阻塞主推进 |

**一次闭环的例子**　运行时在 33.333… ms 发出采样请求。世界系统按采样规则解析主车与 NPC 状态，资产系统提供同版本的几何和 `.gstex` 材质。GPU 场景系统共享一次场景更新，传感器系统生成到期相机组及其标签（以及共用 BLAS/TLAS 的 LiDAR/Radar）。输出系统通过 `HilEdfSender` 逐路就绪即发送（并旁路非阻塞广播给 `gs_sim_viz_bridge`），域控制器侧按帧组 ID 和采样时间校验、组帧后交付。返回的制动指令携带接收和生效时间进入运行时，由世界系统在约定边界执行。此时仍在使用旧快照的 GPU 作业可以继续完成。

## 关键架构决策

- **专用架构与组件复用。** 自研多视图、两层无头 Vulkan 1.3 渲染、成像与时间调度，锁定 **Jolt Physics v5.2.0**、**VMA 3.0.1** 与 **meshoptimizer** 等成熟底层组件。画质和性能采用[同场景对照](performance-budget.md#与-carla-ue5-的对照方法)。具体库与许可见[组件选型](project-structure.md#组件选型)。
- **四个基础模块。** [统一时钟](simulation-runtime.md#统一仿真时钟)、[事件调度器](simulation-runtime.md#多频率确定性事件调度器)、[不可变快照](simulation-runtime.md#不可变世界快照)和[物理材质库](physical-material.md#统一物理材质数据库)均在无 GPU 环境下独立验证通过。
- **多速率执行与动力学分层。** [场景运行时](scenario-system.md)负责动作与控制权，[独立采样服务](simulation-runtime.md#独立状态采样系统)按目标时刻读取历史。主车运行 14-DOF/.tir 或 FMI 2.0 高保真模型，NPC 按 `NpcLodManager` 分级推进且不参与内部刻度计算。碰撞时仅耦合对象按需同步。增减传感器不会改变外部 Step 或动力学频率。
- **坐标与精度。** [世界坐标统一为 ENU](coordinate-system.md)（推荐单切平面半径 ≤ 10 km，快照携带 256 m `LocalChunkOrigin()`）。常规 CPU 与 GPU 空间计算用 float32，WGS84、ECEF 及地理原点转换用 double。时间和标识保留精确表示。
- **独立订阅与旁路可视化。** 各设备的频率和专有参数集中在[传感器配置](examples/sensors.yaml)。SDK 按设备逐样本推送。同步 [Step 完成屏障](server-client.md#同步完成屏障)默认等服务器完成、同步参与端收齐数据且必要回调均正常返回。可视化与录制桥以 `ClientRole::kObserver` 挂载，支持 MCAP v1.0、Foxglove WS（Lichtblick）与 Web 控制台，不干扰主推进与确定性。
- **闭环分工。** 主车按分域控制权接收命令，底盘传感器按 `ChassisCapabilityManifest` 如实报告实际状态（禁止零值冒充）。服务器只发布观测、事件、真值和诊断信息，[外部评价端](server-client.md#外部评价边界)负责阈值、指标、测试结论与报告。
- **可追溯输出。** 场景快照、资源版本、`RecomputeConfigHash` 配置指纹、采样策略与设备标定一起记录。闭环观测影响控制输入时，使用固定输入回放区分算法反馈与调度误差。

## 原型验证顺序

| 阶段 | 验证内容 | 交付证据 |
|---|---|---|
| 0 无 GPU 基础验证 | 配置校验、坐标、三种推进模式、四个基础模块、独立状态采样及主队列联调、Jolt 碰撞检测与 14-DOF/FMI 2.0 动力学 | 虚拟时钟轨迹、过载恢复、三档完成屏障、内插挂起与恢复、在途快照回收、材质隔离、ISO 标定和局部碰撞回归 |
| 1 基础渲染 | Linux 无窗口、C++17、离线地图包、`.gstex` BC5/BC7、标准车辆和单路透视 | 无制作工具环境加载、基础层与编辑层对照、GPU 分段时间 |
| 2 多相机 | 7 路透视、同步快照、共享剔除、LOD | 帧组时间、可见数量、显存峰值 |
| 3 鱼眼 | 4 路鱼眼光追路径，对比 A/B/C 三种组合 | 标定重投影误差、接缝对比、成本 |
| 4 光追、测距与资产 | 同一城市回放逐项启用 Tier 1 选择性光追、Tier 2 PT + SHaRC + SVGF + 3 级 DDGI、GPU LiDAR/Radar 与 5 级流送 | 效果开关前后耗时、画质对照与 RTX 硬件回归报告 |
| 5 HIL | 远端 PC 或域控制器逐路实收与组帧、2 帧在途流水线、PTP 同步、控制回传 | 端到端分位数、最大延迟、缺帧与超期记录 |
| 6 SIL、可视化与回放 | 传感器分层、像素格式、重置与场景切换、`gs_sim_viz_bridge` MCAP/Lichtblick 录制与回放 | 标定与标签对齐报告、跨模式事件回归及资源回收记录 |

## 集成前待确认项

[闭环架构评审](architecture-review.md#开发基线验收索引)列出 v1.0 的接口约定与持续回归索引。面向具体实车台架交付前，需与客户或台架团队逐项锁定以下外部约束：

| 待确认 | 对设计的影响 |
|---|---|
| 外部 PC 或域控制器型号、物理接口和输入格式 | 网卡（10GbE/25GbE）或 GMSL2 注入硬件、输出适配、ISP 分工 |
| HIL 目标频率（RTX 5070 20 Hz 或 RTX 5080/双卡 30 Hz）、时延与抖动上限 | 台架验收门槛、2 帧在途队列和超时策略 |
| 实车标定文件（相机内参/外参、车辆 `.tir`/`.yaml`/`.fmu`）、曝光和触发方式 | 最终分辨率、畸变、动力学保真度及时间模型 |
| 标签类别、透明表面规则及数据格式 | 真值通道、传输带宽和接收验收 |
| CARLA UE5 基准版本和代表性场景 | 画质、性能和回归 A/B 基线 |
