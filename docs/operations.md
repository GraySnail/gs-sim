# 配置管理、性能监控与生命周期

[返回总体设计](sim-engine-design.md) · v1.0 · [工程目录](project-structure.md) · [时间推进](simulation-runtime.md#三种时间推进模式)

## 配置层级与文件组织

传感器实例使用独立文件。运行配置选择车辆方案，车辆方案引用传感器配置。所有引用相对于声明它的文件解析。道路、场景、标定和资产包保留原有格式。

| 建议文件 | 顶层节点 | 拥有的参数 |
|---|---|---|
| [engine.yaml](examples/engine.yaml) | engine | 调度算法、内部刻度策略、`physics_backend`（默认 `"jolt"`）、`sensor_backend`、`map_streaming_enabled`、`hil_{compute,delivery,ack,control}_deadline_ms`、完整 `state_sampling` 层级（`default_mode`、`interpolation.{position,orientation}`、`extrapolation.{model,max_horizon_ms}`、`groups.<name>.{mode,max_horizon_ms,max_horizon_ms_by_role}`、`on_unavailable`）、碰撞及监控开关 |
| [rig.yaml](examples/rig.yaml) | rig | 主车模型（`ego.id`、`ego.model`、`ego.dynamics_hz`、`ego.calibration_yaml`、`ego.tir_file`、`ego.fmu_file`）、安装基准和 `sensor_config` 文件引用 |
| [sensors.yaml](examples/sensors.yaml) | sensors | 传感器 ID 到设备配置的映射，每个实例分别声明频率、相位、安装与标定引用、测量模式和设备特有参数（相机含 `projection`、宽高、`pixel_format` 及 `enable_rolling_shutter` / `row_readout_time_s` / `enable_auto_exposure` / `exposure_ev`；LiDAR 含 `rotation_hz`、`horizontal_fov_deg`、`output`） |
| [run.yaml](examples/run.yaml) | run | 选择工程和车辆配置、场景、`map_package`、`expected_map_version`、天气、种子、使用场景、推进模式、时间授权参数、严格标定开关和台架契约 |

**唯一来源。** 传感器的 `frequency_hz` 和 `phase_s` 只在所选 sensors.yaml 的实例中声明。相机还包含投影、分辨率、像素布局、滚动快门及自动曝光参数，底盘包含信号选择，LiDAR 的发布频率与机械转速分别配置。禁止在 engine、rig、run 的调度节点或命令行重复设置设备频率。需要改变传感器方案时更换引用并重新校验。NPC 更新策略归场景模型管理。

**配置优先级与严格未知键拒绝。** 在各自拥有的字段范围内，依次应用内置非时序默认值、工程基础值、所选配置档、实例值及允许覆盖的启动参数。禁止跨域覆盖。每个周期实例显式给出频率，不能从外部 Step、邻近设备或文档算例推导缺失值。加载器（`LoadEffectiveConfig`，`engine/assets/config_loader.{hpp,cpp}`）对顶层节点、嵌套字段以及按传感器类型划分的设备键执行**严格未知键拒绝（strict unknown-key rejection）**，任何拼写错误或未登记字段均在加载阶段报错并附带文件与完整字段路径；同时拦截重复 ID、引用环、文件缺失和单位冲突。

**时间配置。** 周期单位为秒，num 和 den 为正整数。同步模式指定外部固定步长。实时与 Fast 使用服务器推进参数。内部逻辑刻度可用作计算优化，和外部授权区间分别记录。

| run.time.mode | 参数示例 | 说明 |
|---|---|---|
| synchronous | `step_period: {num: 1, den: 30}` | 每次 Step 授权一个区间，默认等待全部同步参与端完成必要回调 |
| real_time | `tick_period: auto` 或显式分数 | 默认 `strict: false`，按绝对时间放行。过载时放慢，恢复后不追赶历史时间 |
| fast | `tick_period: auto` 或显式分数 | 完成当前服务器区间到期任务后立即推进 |

两类参数互斥。自动模式的 auto 可使用[内部逻辑刻度](simulation-runtime.md#固定步长与频率校验)并跳过空刻度，无周期源时按下一事件放行，无事件时等待。显式服务器区间同样允许跨越多个事件。任何模式都不要求推进区间整除各传感器周期。

## 地图包加载

文件地图的 `run.map_package` 指向[独立地图目录](asset-specification.md#独立地图目录)中的 `map.json`，该配置值相对 run.yaml 所在目录解析。地图迁移后只需调整外部引用。加载器从入口遍历图内运行依赖，拒绝越界引用、缺失文件、摘要不符和未经运行时验收的正式部署。候选包仅可供指定验证流程回读。无需扫描公共素材库、访问数据库、联网或启动 Blender。

`run.map_package` 指向[离线发布的地图包](asset-specification.md#地图制作与发布)入口清单或联调内置包，`run.scene` 独立指定场景。前者提供静态环境，后者提供参与者与事件。LoadingScene 核对包版本、依赖、ENU 原点、道路索引、信号绑定及场景引用。地图不匹配报 `MAP_VERSION_MISMATCH`，缺失必要文件报 `MAP_ASSET_MISSING`，禁止进入 Ready。运行中只可流送同一发布版本的资源。更换包使用 Reload，不得在线生成 Mesh 或混用两个版本。

## 最小联调配置

从 [run.yaml](examples/run.yaml) 解析上表中的四份文件，作为 v1.0 无 GPU、单机 SIL 的最小正例（可直接通过 `gs_sim_nogpu` / `gs_sim_server` 及 CTest 回归套件运行验证）。频率、步长与超时均为本例参数。

| 配置位置 | 必填项及约束 | 省略时的行为 |
|---|---|---|
| 四个文件 | `schema_version: 1`，且各有唯一对应顶层节点 | 缺失或未知版本拒绝。未知顶层或嵌套键均直接报错。文档版本与配置版本独立，显式迁移后重新验证 |
| run | engine_config、rig_config、scene、map_package、use_case、seed 和 time.mode | 无隐式场景、地图或随机种子。各模式参数见下节 |
| engine | `sensor_backend`（`mock`/`cpu`/`vulkan`）、`physics_backend`（默认 `jolt`）、调度表示 `rational`、`logical_tick`、碰撞与流送及监控开关、`state_sampling` 完整层级与 `on_unavailable`、`hil_*_deadline_ms`（严格 HIL 必填） | 采样无法满足时不自动改用另一策略；严格 HIL 缺失截止上限则拒绝启动 |
| rig | `ego.id`、`ego.model`、正的 `dynamics_hz`、`sensor_config`；匀速模型要求有限 `speed_mps`，14-DOF 标定模型可选 `calibration_yaml` / `tir_file`，FMI 2.0 模型指定 `fmu_file` | 不能推导动力学频率 |
| sensors | 每个设备有唯一键、`type`、正的 `frequency_hz`、`phase_s`、`measurement`。底盘指定 `fields`，外部感知设备指定 `calibration` | 相位显式给出，范围为 [0, 周期)。标定含安装外参及所需设备参数 |
| 各设备专属项 | 相机声明 `projection`、正整数宽高、`pixel_format`，可选 `enable_rolling_shutter`、`row_readout_time_s`、`enable_auto_exposure`、`exposure_ev`；整圈 LiDAR 声明 `rotation_hz`、`horizontal_fov_deg` 和 `output` | 整圈模式要求 360° 且每转交付一次。按设备类型校验专属键，未知字段或未知布局拒绝 |

**内置资源。** `builtin/straight_road_v1` 是静态直路测试包，`builtin/straight_road` 使用该包，不含其他动态参与者。`builtin/constant_velocity` 从 ENU 原点沿东向以 10 m/s 匀速前进，按配置提交状态并提供无副作用的解析运动段。前后相机与车顶 LiDAR 的 builtin 标定分别绑定相应投影、尺寸、安装和扫描参数。mock 只产生符合布局的确定性测试负载，保留流、序号和时间，不宣称真实成像或测距，正式 HIL 禁用。

**首帧与计数。** 解析运动段优先于内插选项。33.33… ms 时可直接求得东向位移 1/3 m，无需 40 ms 的积分结果。启动前订阅全部四个默认流，周期样本不计初态。前 100 ms 内三步应依次接收 4、5、7 个样本，主车提交 10 次，完整点云仅在第三步到期。逐项与[步完成清单](server-client.md#步完成清单)核对。

**负例。** 分别在正例副本上只改一项。诊断须包含错误码、文件、字段路径、冲突值及相关依赖，以下情况均不得进入 Ready。

| 改动 | 预期诊断 |
|---|---|
| run.time 同时给出 step_period 和 tick_period | TIME_MODE_CONFLICT |
| sensors.front.frequency_hz 改为 0 或删除 | INVALID_FREQUENCY |
| sensors.rear.width 改为 1279，保留 NV12 | INVALID_PIXEL_LAYOUT |
| 将主车替换为同频、仅提供离散端点的测试模型，仍要求内插 | CAUSAL_DEPENDENCY，第一步缺少 40 ms 状态 |
| run.rig_config 指向不存在的文件 | CONFIG_REFERENCE_MISSING |
| 任一文件声明未知 schema_version | UNSUPPORTED_SCHEMA_VERSION |

## 完成等级与实时开关

以下两段分别替换 [run.yaml](examples/run.yaml) 中的 `run.time`，每次只使用一段。传感器仍从独立的 [sensors.yaml](examples/sensors.yaml) 加载。

~~~yaml
mode: synchronous
step_period: {num: 1, den: 30}
completion: CallbackCompleted
step_timeout_ms: 5000
~~~

`completion` 只用于同步模式，可取 ServerCompleted、DataReceived、CallbackCompleted，省略时采用 CallbackCompleted。默认推进端参与，[其他参与端](server-client.md#同步完成屏障)在会话建立时显式登记。step_timeout_ms 是服务器自受理起的单调墙钟总期限，示例值仅用于联调。有效配置必须提供有限正值，SDK 本地等待超时不改变服务器期限，应按原请求查询实际进度。

~~~yaml
mode: real_time
tick_period: auto
strict: false
~~~

`strict` 只用于 real_time，缺省为 false。普通运行按[非严格节拍](simulation-runtime.md#默认非严格模式)保留每帧，过载时取消节拍等待，恢复后保持新的墙钟映射。正式 HIL 验收显式设为 true，启动前核对台架的[计算、交付、确认与控制时限](hil-architecture.md#四类截止时间)（`hil_compute_deadline_ms`、`hil_delivery_deadline_ms`、`hil_ack_deadline_ms`、`hil_control_deadline_ms`）、容差和测点。若缺少必需时限，拒绝以严格模式启动。严格模式违约时报告并停止新授权，不自动降级。Fast 不读取这两组专属参数。

## 配置校验与变更

1. 加载时验证结构、类型、版本并执行严格未知键拒绝。仅对有明确定义的旧版执行迁移，保留迁移报告。校验相机标定、坐标轴、高程基准、ID 唯一性、场景指定的 NPC 频率下限和外部模型能力。
2. 结合频率、相位、`state_sampling` 完整层级与按角色外推窗口、时间推进屏障、传感器组、像素布局、接收能力、显存及链路预算检查跨模块冲突。错误报告字段路径、来源和冲突值。相机仅接受[四种输出格式](sensor-system.md#相机像素格式与交付)。例如未定义的格式、NV12 或 YUV420 使用奇数宽高、40 Hz NPC 套用 8 ms 窗口且无法覆盖 30 Hz 采样都应提前拒绝。
3. **冻结与确定性哈希（`RecomputeConfigHash`）：** Ready 前冻结 `EffectiveConfig`，保存版本、配置来源、场景与标定引用、实际设备和启动覆盖。调用方在冻结前施加允许的运行时启动覆盖后，必须通过 **`RecomputeConfigHash(EffectiveConfig&)`** 基于全部生效字段确定性重算 `config_hash`，确保配置指纹与实际生效参数完全一致、便于重放审计与跨进程校验。运行时仅日志级别、统计订阅等诊断项可即时调整；天气和控制通过带时间的事件改变。频率、标定、输出布局、推进模式、完成等级和严格开关在停止或重载后重新校验。设备或后端变更需要重建相关上下文。
4. 回归验证只替换传感器配置不会修改外部步长或动力学周期，覆盖优先级与 `config_hash` 可追踪，未知键与非法配置无法进入 Ready，重放可恢复相同配置。

## 统一性能监控

各模块共用计数器、时间区间及 Trace 接口。无窗口运行提供只读指标快照和订阅接口。以运行批次、逻辑时刻、事件序号、帧组、传感器和任务 ID 串接 CPU、GPU、网络及接收端。不同设备的原始时间戳先校准再比较。

| 观察对象 | 指标 |
|---|---|
| 时钟与调度 | 逻辑时间、实时因子 Δ仿真时间 / Δ墙钟、原始墙钟落后量、累计偏移、外部等待、唤醒迟到、队列深度、事件数、挂起采样及外推跨度 |
| 世界与场景 | 活动对象数、积分和局部子步数、碰撞候选与 CCD、场景条件评估和采样耗时 |
| GPU 与资源 | 分阶段 GPU 时间、关键路径、可见三角形、显存高水位、分块缺失、管线缓存未命中、在途槽位 |
| 同步屏障 | 服务器完成、清单到达、收齐、最后回调完成、参与端确认及 Step 总耗时，另计缺失、重传、回调异常和超时 |
| 传感器与交付 | 各路生成率、完整帧组率、丢帧、过期、链路负载、时钟误差、整组可用延迟、确认往返时间、确认超时及控制生效延迟 |

分别报告世界实时因子、各路实际生成率和接收端按期交付率。实时因子的分母使用真实经过时间，禁止扣除过载偏移。按窗口输出样本数、平均值、P95、P99 和最大值。分开统计预热、同步等待、主动故障注入和引擎超时。计时使用整数时间戳。线程写入有界缓冲，后台聚合，GPU 查询延迟回收。监控拥塞丢弃诊断样本并单计丢失数，不阻塞物理或渲染。以相同输入对照开关监控后的开销与事件轨迹。

## 生命周期管理

~~~text
Created → Initialized → LoadingScene → Warmup → Ready → Running ⇄ Paused
Ready / Running / Paused → Stopping → Stopped → LoadingScene 或 Destroyed
任一活动状态 → Error → Recovery → Initialized 或 Stopped
~~~

- **初始化与加载。** 校验有效配置，建立线程池、设备和接口，加载道路、空间索引、资产、运动模型与传感器。预热管线、历史和输出缓冲，验证台架握手。预热使用隔离状态，首个正式时刻恢复初态和随机流。Ready 后 Start 才允许推进。
- **暂停与单步。** 按下表到达安全边界后暂停。仅同步模式下的授权客户端可在 Paused 时执行一次固定 Step 并返回暂停。实时和 Fast 只允许恢复自动推进。同步等待 Step 属于 Running。非严格实时恢复重新锚定未放行计划并更新节拍版本，严格验收及不支持暂停的台架拒绝暂停。
- **重置与重载。** Reset 复用兼容资源并恢复场景初态。Reload 更换配置或场景，重新加载并预热。两者都先停止新授权，经 Stopping、Stopped 进入 LoadingScene，切换运行批次并清除旧队列及不兼容历史。旧结果不得进入新批次。
- **回放与快进。** Replay 选择录制输入或[检查点](simulation-runtime.md#检查点与回放边界)。Fast Forward 用 Fast 策略推进至指定时间，保留全部到期事件。二者不新增时钟模式。
- **停止与故障。** Stopping 停发新任务，等待或取消可取消任务，按依赖逆序回收资源。超时或设备丢失进入 Error，隔离未释放缓冲并记录最后有效帧。Recovery 重建设备或返回安全停止态。Destroyed 后句柄失效。

### 生命周期操作矩阵

安全边界要求同步 Step 成功或自动模式完成当前服务器区间，并且没有未决的必要控制、回调、确认或资源写入。可序列化的跨步扫描允许保留。管理请求由独立控制通道串行受理，不持有回调所需的锁。

| 操作 | 当前状态或在途事务 | 处理与结果 |
|---|---|---|
| Pause | Running，已有 Step 或自动区间在执行 | 阻止下一次授权，在原期限内完成当前事务后进入 Paused，返回实际暂停时刻。失败按原故障处理 |
| Step | Running 或 Paused，有未结束请求 | 同 ID 按[幂等规则](server-client.md#同步步进事务)查询，其他请求报 STEP_IN_PROGRESS。非同步模式优先返回 MODE_MISMATCH |
| Reset | Ready、Running 或 Paused，可能正等待回调 | 取消未完成事务，通知参与端，冻结旧回调记录并隔离[退役池](server-client.md#缓冲租约与回收)。新批次预热后进入 Ready |
| Stop | 含等待步内反馈、设备或网络的运行状态 | 解除等待，终止未完成事务，停止投递，排空或隔离不可取消的作业。进入 Stopped，重复请求幂等 |
| Checkpoint | 已暂停或在完整区间结束处取得安全边界 | 保存[可恢复状态](simulation-runtime.md#检查点与回放边界)。半步、等待必要回调或确认时返回 CHECKPOINT_BUSY |
| Reload | Ready、Running、Paused 或 Stopped | 先安全停止旧批次，再验证配置、地图和依赖。失败不得继续使用半套资源 |
| 断链 | GPU 仍在执行或等待参与端 | 按[步进故障规则](server-client.md#超时与故障)处理。禁止为了断链回收仍被硬件访问的缓冲 |

Stop、Reset 可打断等待中的 Pause。事务取消与最终成功按服务器首次提交的终态裁决。取消返回 `STEP_CANCELLED`、最后提交时刻及已交付范围，已提交事实不回滚。处于 Stopping 时禁止新授权，未列出的非法状态组合返回 `INVALID_STATE`。回调内部只允许异步提交管理请求，禁止阻塞等待自身退出。

**验收。** 同一进程连续切换场景，检查线程、句柄、内存、显存、旧事件和历史残留。注入加载失败、慢消费者、重复 Stop 和设备断开，检查错误可定位、无重复释放、无跨批次输出。
