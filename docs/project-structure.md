# 工程目录与依赖边界

[返回总体设计](sim-engine-design.md) · v1.0

[工程目录与库依赖](#工程目录与库依赖) · [ECS 实体与组件](#ecs-实体与组件) · [实现模块与接口约束](#实现模块与接口约束) · [组件选型](#组件选型) · [方案取舍与兼容边界](#方案取舍与兼容边界)

以下为建议的 C++17 模块与目标布局。目录树描述未来工程结构，本次只整理设计文档。以无 GPU 回放为依赖边界，世界和调度模块应能在没有 Vulkan 驱动及图形窗口时单独运行测试。

## 工程目录与库依赖

~~~text
sim_engine/
├── CMakeLists.txt
├── engine/
│   ├── core/
│   ├── assets/ materials/ streaming/
│   ├── rhi/vulkan/
│   ├── scene/ shaders/
│   └── renderer/
│       ├── graph/ visibility/ raster/ raytracing/
│       └── lighting/ shadows/ materials/ postprocess/
├── simulation/
│   ├── clock/ scheduler/ replay/
│   ├── scenario/ road/ traffic/ pedestrian/
│   ├── vehicle/ control/ physics/ collision/ weather/
│   └── world/ snapshot/ sampling/
├── sensors/
│   ├── camera/
│   │   └── models/ calibration/ distortion/ isp/
│   └── lidar/ radar/ ultrasonic/ imu/ gnss/ chassis/
├── interfaces/
│   └── cpp/ c_api/ cuda/ shared_memory/ network/ hil/ server/ client/ ros/
├── tools/
│   ├── asset_manager/ map_converter/ map_generator/ blender/
│   └── agent_refiner/ map_validator/ asset_compiler/ benchmark/
├── asset_library/                  可选的本地公共素材库
├── maps/                           每张地图一个独立目录
└── configs/ examples/ tests/ docs/ third_party/
~~~

同一行并列的目录是同级目录。engine/scene 维护 GPU 场景，simulation/world 维护权威状态。engine/materials 保存跨传感器参数，renderer/materials 只实现视觉着色。

[公共素材库](asset-library.md#目录与持有关系)和 maps/ 均可放在其他本地位置。资产管理器扫描各项 asset.json 并建立内存索引，可选 index.json 缓存。新地图按需复制素材或编译产物，已有[独立地图目录](asset-specification.md#独立地图目录)无需挂载公共库。素材下载器、来源凭据和原始素材归档不进入运行时依赖。

按[独立开发计划](map-toolchain-development-plan.md)优先开发 tools/ 下的离线工具。仅启用制图目标时，无需构建仿真 Server、运行时调度器、传感器或 Vulkan 后端。仿真引擎也不反向依赖 Blender 的 Python 环境。

`tools/map_converter` 依据[OpenDRIVE 生成基础环境网格](asset-specification.md#从-opendrive-生成基础环境-mesh)，输出道路索引、几何和源映射。[AI Agent 与 Blender 自动制图](ai-agent-blender-map-pipeline.md)在转换与编译之间产生可复建的自动编辑层。asset_compiler 统一编译地图生成资产与美术资产。Blender Python 与 AI Agent CLI 只用于离线生产，C++17 运行时读取版本匹配的包，不依赖离线工具。

| 候选构建目标 | 允许依赖 | 边界 |
|---|---|---|
| sim_core | 标准库与平台适配 | 公共值类型、只读接口、时钟抽象、ID、日志和任务原语 |
| sim_assets | sim_core | 离线包及物理材质读取，不依赖渲染 |
| sim_collision | sim_core、sim_assets | [碰撞检测与局部求解](physics-system.md)，返回接触事件和候选结果 |
| sim_world | sim_core、sim_assets、sim_collision | [控制与执行器](vehicle-control.md)、运动模型、接触提交、状态历史、只读采样与快照 |
| sim_runtime | sim_core、sim_world | 调度、回放、输入生效；通过适配器接入场景执行器 |
| sim_gpu | sim_core、sim_assets、Vulkan 后端 | 编译渲染图、上传、求交、返回完成信号 |
| sim_sensors | sim_core、sim_assets | 数学模型独立于具体 GPU 实现，测试时可注入模拟后端 |
| sim_io | sim_core | [会话及通信](server-client.md)、[HIL 组帧](hil-architecture.md)、缓冲租约和 C ABI |
| sim_app | 上述目标及选定适配器 | 管理[生命周期](operations.md#生命周期管理)、连接回调、选择设备和配置，避免底层库反向依赖应用 |

采用 [CMake](https://cmake.org/) 和 [GCC](https://gcc.gnu.org/)/[Clang](https://clang.llvm.org/)，核心目标设置 CMAKE_CXX_STANDARD=17、CMAKE_CXX_STANDARD_REQUIRED=ON、CMAKE_CXX_EXTENSIONS=OFF。CI 检查实际编译选项，另用 C++14 编译旧客户端示例并运行跨库测试。C ABI 使用固定宽度字段、结构体大小和版本号、不透明句柄与配套释放函数，禁止跨库传递 STL 对象或异常。着色器离线编译为 SPIR-V。

以 Vulkan 1.3 为建议基线，启动时分别检查加速结构、Ray Query、Ray Tracing Pipeline、外部内存与信号量能力。记录实际启用路径。缺少必需特性时报告具体原因，禁止静默降低已验收配置的画质。

**依赖验收。** CI 分别构建无 GPU 回放、Linux Vulkan 集成、C++14 客户端和台架长稳测试。无 GPU 目标的链接依赖不应包含 Vulkan、CUDA 或窗口库。应用层提供具体适配器，调度器不链接渲染实现。

## 公共类型与接口归属

`sim_core` 对应 `engine/core/`。其中 `time/` 定义时间与时钟接口，`math/` 定义坐标和几何值，`types/` 保存跨模块值类型和不透明句柄，`interfaces/` 声明只读查询与输入输出接口。通用分配器、并发原语、诊断和平台适配分别位于 `memory/`、`concurrency/`、`diagnostics/` 和 `platform/`。仿真时钟推进和事件调度实现在 sim_runtime。顶层 interfaces/ 负责外部适配。

| 公共契约 | 实现及写入方 | 消费边界 |
|---|---|---|
| SimTime、ExecutionPhase、对象 ID 与代次 | sim_runtime 排序和提交，sim_world 管理对象代次 | 各模块引用[同刻阶段表](simulation-runtime.md#同刻执行阶段)，禁止自建顺序 |
| MotionSegment、CollisionEvent | sim_world 提供运动段，sim_collision 返回候选事件，sim_world 唯一提交 | 碰撞库不引用世界存储或调度器 |
| WorldSnapshot 只读视图、采样与求交接口 | sim_world 持有快照和状态历史，sim_gpu 或测试后端实现求交 | sim_sensors 只调用接口，sim_gpu 只读视图 |
| MaterialHandle | sim_assets 管理资源及版本，sim_world 管理瞬时表面状态 | 碰撞、渲染与传感器按相同版本查询 |
| VehicleCommand、命令状态 | sim_io 接收，sim_runtime 排队，sim_world 仲裁和锁存 | 网络线程不直接写模型 |
| SensorSample 头、流标识、BufferLease | sim_sensors 生成观测，sim_io 登记交付租约，实际池所有者负责安全复用 | 头部只引用只读负载或租约，SDK 不持有业务对象指针 |

具体存储、求解算法、设备句柄和协议编码留在实现模块。sim_app 注入具体实现，禁止通过公共头文件反向包含业务模块。C ABI 单独做版本化转换。验收时独立包含每个公共头，检查构建依赖无环，用模拟求交和内存传输替换 GPU 和网络实现，再验证 C++14 客户端只经对外接口访问。

## ECS 实体与组件

ECS 是优先验证的组织方案，尚未锁定第三方实现。使用稳定对象 ID 加代次索引实体，组件存储可压紧，外部日志和标签只引用稳定 ID。频繁更新的变换、速度和包围盒按字段批量存放，稀疏配置通过句柄引用。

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
| Simulation | 固定步长、世界快照、车辆动力学和交通参与者，允许接入已有仿真工程 |
| Road / Scene | OpenDRIVE 道路拓扑、空间索引、[空间分块加载](rendering-architecture.md#空间索引与地图流送)、[统一 ENU 变换](coordinate-system.md)、可见性 |
| Assets | 导入 glTF/GLB，校验单位、材质、语义和 LOD，离线生成运行时缓存 |
| Vulkan RHI | 设备能力检查、队列、显存、描述符、同步、无窗口渲染和外部内存 |
| Renderer | GPU 场景、光栅化、光追、PBR、阴影、天气、渲染资源生命周期 |
| Sensors | 相机、LiDAR、超声波（USS）、毫米波雷达、IMU、GNSS、底盘传感器及真值，按配置启用，模型见[传感器设计](sensor-system.md) |
| Interfaces | 内部 C++17，对外 C ABI 与 C++14 兼容封装、CUDA、本机共享内存、远端 PC 和域控制器适配 |
| Tools / Tests | 资产检查、地图转换、回放、标定验证、性能基准及图像对比 |

## 组件选型

已选定混合开发路线。自研世界快照、确定性调度、多相机可见性、传感器投影与真值、物理材质映射和 HIL 输出。GPU 后端通过窄接口暴露资源、批量绘制、求交、同步及外部内存。各模块的候选依赖及引入条件见对应专项文档。

渲染、光照和 GPU 内存候选库见[渲染后端与算法](rendering-architecture.md#后端与算法选型)，模型工具见[离线编译](asset-specification.md#资产离线编译)，场景执行与物理模型见[场景项目](scenario-system.md#项目与标准)。

引入前锁定提交号、依赖树和许可证文本，验证 Linux + C++17 + Vulkan 实际编译与运行。NVRHI、Donut、VMA、cgltf、meshoptimizer 主仓库采用 MIT。NVIDIA 各 SDK 逐项核查源码修改、着色器和二进制再分发条款，保留第三方声明。[Epic 引擎许可](https://www.unrealengine.com/eula/unreal)单独适用。C++17 解决了部分语言门槛，仍须验证驱动、编译器及传递依赖。

## 方案取舍与兼容边界

| 路线 | 当前处置 | 复核依据 |
|---|---|---|
| 直接运行 CARLA UE5 | 画质、场景和吞吐对照组 | 使用相同输出契约测量接收端帧率和延迟 |
| 深度修改 UE5 | 保留备选 | 自研画质长期无法满足要求时，重新评估集成成本、许可和多相机调度能力 |
| 所有模块从零实现 | 不作为整体路线 | 仅对现有组件不能满足的性能或确定性需求定制实现 |
| 自研专用架构、复用成熟组件 | 已选方案四 | 保持仿真、传感器及接口自主可控，逐项通过[依赖验收](#工程目录与库依赖) |

内部统一采用 C++17。先前的全工程 C++14 方案已被替代，对外仍可提供 C++14 客户端。项目内不默认引入更高语言标准。下列技术是选型清单，具体库、版本与集成范围尚未锁定。

| 工程方向 | 讨论过的候选 | 验证重点 |
|---|---|---|
| 平台与构建 | Ubuntu、GCC/Clang、CMake、[Ninja](https://ninja-build.org/)，交互预览可用 [GLFW](https://www.glfw.org/) | 独立于桌面窗口启动，分别编译核心和旧客户端 |
| 数学、配置与日志 | [GLM](https://github.com/g-truc/glm) / [Eigen](https://eigen.tuxfamily.org/)、JSON / YAML、[spdlog](https://github.com/gabime/spdlog)、[stb_image](https://github.com/nothings/stb) | 坐标约定、序列化精度、线程开销、依赖锁定及贴图格式支持 |
| 仿真与交通 | [场景执行与动力学候选](scenario-system.md#项目与标准) | 明确控制权和步长，固定输入回放。对照框架仅用于研究 |
| GPU 作业 | [Slang](https://github.com/shader-slang/slang) / HLSL 或 GLSL → SPIR-V，Render Graph、Bindless、Multi Draw Indirect、Meshlet、实例化和遮挡剔除 | 对比按视图间接绘制和 Multiview 的 CPU 提交时间、GPU 时间、冗余绘制和显存 |
| 通信 | 本机 CUDA 或共享内存，跨机 [ROS 2](https://docs.ros.org/) / DDS、以太网、硬件相机注入 | 区分控制消息与图像数据通道，按接收端格式和时序选型 |
| 性能分析 | [Nsight Systems](https://developer.nvidia.com/nsight-systems)、[Nsight Graphics](https://developer.nvidia.com/nsight-graphics)、[Tracy](https://github.com/wolfpld/tracy) | 串起仿真采样、CPU 提交、GPU 完成、传输和实收时间线 |
