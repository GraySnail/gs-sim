# 渲染架构与 GPU 资源管理

[返回总体设计](sim-engine-design.md) · v1.0

[两层渲染架构](#两层渲染架构) · [每个采样时刻的数据流](#每个采样时刻的数据流) · [GPU Scene 数据共享](#gpu-scene-数据共享) · [单路径 BC5/BC7 纹理管线](#单路径-bc5bc7-纹理管线) · [多相机可见性掩码](#多相机可见性掩码) · [Render Graph 任务依赖](#render-graph-任务依赖) · [G-Buffer 与 MRT](#g-buffer-与-mrt) · [显存生命周期与复用](#显存生命周期与复用) · [空间与流送](#空间索引与地图流送) · [管线管理](#着色器和管线管理) · [历史重置](#时域历史重置) · [光照和画质分档](#光照和画质分档) · [三级反射](#三级反射) · [光追独立 LOD](#光追独立-lod) · [多 GPU 扩展](#多-gpu-扩展) · [渲染验证顺序](#渲染验证顺序) · [后端与算法选型](#后端与算法选型)

目标平台为 Linux、C++17 与无头 **Vulkan 1.3**（严格零 X11/Wayland 交换链依赖，支持 NVIDIA RTX 硬件光追与 Mesa Lavapipe 软光栅/软光追回归验证）。GPU 显存与帧耗分级基准覆盖 **RTX 5070 12 GB**（配置 C 20 Hz 正式基线）、**RTX 5080 16 GB**（配置 C 30 Hz 目标）与 **RTX 3060 12 GB**（本地开发与功能硬件验证平台）。

## 两层渲染架构

GS-Sim 采用严格分层的**两层无头 Vulkan 1.3 渲染架构**，共享同一 `VulkanContext`、VMA 显存预算追踪器（`VramBudgetTracker`）、`GL_EXT_ray_query` BLAS/TLAS 加速结构与单路径 `.gstex` BC5/BC7 纹理资源，分别服务于低延迟闭环 HIL/SIL 与照片级视觉保真：

| 层级与核心类 | 核心着色器 | 适用场景 | 关键能力 |
|---|---|---|---|
| **Tier 1：实时 HIL/SIL 混合光栅 + 选择性光追路径**<br>`VulkanRenderer` / `VulkanRtPipeline` | `perspective_pbr.{vert,frag}`、`multiview_pbr.{vert,frag}`、`fisheye_raycast.comp`、`ray_query_rt.comp` | 实时 HIL / 大规模 SIL 闭环（Config A/B 30 Hz、Config C 20–30 Hz） | 多视图/间接光栅主可见性 + `GL_EXT_ray_query` 鱼眼主射线与近场选择性光追反射、低开销 MRT 真值导出、确定性预算控制 |
| **Tier 2：照片级路径追踪路径**<br>`PhotorealVulkanRenderer` | `ddgi_update.comp`、`photoreal_pt.comp`、`sharc_resolve.comp`、`svgf_temporal.comp`、`denoise_isp.comp` | 高保真感知评测、端到端视觉训练数据生成、离线/准实时回放 | 统一 `GL_EXT_ray_query` 路径追踪、**SHaRC** 多相机世界空间辐射缓存、逐相机隔离 **SVGF** 时域降噪、3 级环形滚动 **DDGI**、滚动快门、步进自动曝光（AE）、ACES 电影级 ISP 及 5 级离线地图 BLAS 流送 |

Tier 2 照片级路径的核心架构与关键机制：

- **256 槽 Bindless 逐资产 PBR、ReSTIR DI 与物理光学（`photoreal_pt.comp`）：** 支持从 glTF 2.0 资产提取每材质 BaseColor/Normal/ORM/Emissive 贴图经单路径 `.gstex` BC5/BC7 上传至 256 槽 Bindless 纹理数组（支持引用计数动态回收复用）；直接光照采用解析光源 SSBO 与 **ReSTIR DI**（RIS 重要性重采样 + 时域/空域蓄水池复用），在全天候夜间/隧道场景下高效收敛多路灯、车灯与逆反射交通标志照明；采样采用低差异 R2 序列与 Cranley-Patterson 旋转抖动；同时集成主射线 Alpha-Test Cutout 镂空遍历与次级反弹硬件不透明早停阴影、各向同性 Ray Cone Mip LOD、Snell 玻璃折射、Rayleigh+Mie 大气散射雾与近场（`< 35 m`）逐像素复用接触 AO。
- **SHaRC 多相机世界空间辐射缓存（`sharc_resolve.comp`）：** 固定容量 `kSharcCapacity = 262,144` 哈希槽（累积缓冲 + 解析缓冲共 16 MiB），按窄视场优先顺序在多路相机之间共享世界空间间接光辐射度；同帧组内相机间执行 `mode=1`（仅解析复用），跨帧执行 `mode=2`（指数衰减 `decay_factor = 0.85` 与 `max_age = 16` 周期性墓碑槽位回收，防止长稳运行下线性探测链退化），显著降低重叠视角二次光线开销并消除跨镜头亮度差。
- **逐相机隔离漫反射/镜面分离 SVGF 与 Sim2Real GPU ISP（`svgf_temporal.comp` + `denoise_isp.comp`）：** 每路相机持有严格隔离的双缓冲时域状态（`hdr` 漫反射 + `.a` 复用 `history_len`、`spec_hdr` 独立镜面/清漆、`moments`、`normal_depth`、`ids` 及 `restir_reservoirs`），并按 LRU 上限淘汰闲置相机历史；重投影结合屏幕空间运动矢量、预期上一帧深度（`expected_prev_z`）、虚拟反射深度重投影与 YCoCg 3×3 方差邻域钳制抑制运动残影与遮挡鬼影；漫反射通道执行 Albedo 解调/复调，镜面/清漆通道保持未解调独立降噪，À-Trous 滤波器采用屏幕空间深度梯度自适应 `sigma_z` 并与可分离 Bloom H/V 复用同一 **4 KiB LDS 缓冲**；ISP 阶段内置 Sim2Real 相机成像模型（CMOS 光子散粒噪声与读出噪声、白平衡与色彩校正矩阵 WB/CCM、镜头色差、眩光与雨滴效果）及 ACES 色调映射，直接按任意宽度（含非对齐宽度）在 GPU 上紧排编码 `RGBA32`/`RGB24`/`NV12`/`YUV420`。
- **2 帧在途流水线、单次合批提交与零缺页并行回读（`RenderCameraSuite`）：** 渲染管线支持 `kMaxFramesInFlight = 2` 双槽在途命令缓冲/Fence 与按分辨率复用的瞬态 `RenderTargets`（启用外部 `OPAQUE_FD` 导出时按相机槽位隔离），将每步 `[延迟 TLAS 构建/更新 → DDGI 探针更新 → SHaRC 老化/解析 → ≤16 路相机]` 融合录制进**单次 `VkCommandBuffer` 与单次 `vkQueueSubmit`**（消除多轮 CPU↔GPU Fence 气泡，配合 256 槽硬件时间戳池精确定位各阶段 GPU 耗时）；PT/SVGF/降噪描述符集按资源绑定键缓存实现稳态零 `vkUpdateDescriptorSets` 写入，过期资源挂入按提交序号（`submit_serial_ + 1`）推进的延迟销毁队列（热路径零 `vkDeviceWaitIdle`）；宿主回读使用 BAR 安全 `VMA_MEMORY_USAGE_AUTO_PREFER_HOST` 持久化暂存池，配合预缺页复用的线程安全 `HostColorBufferPool`（稳态零 Linux minor page faults）与多核 `ReadbackWorkerPool` 并行拷贝（NV12 较 RGBA32 降低 62.5% PCIe 流量），且纯 GPU `OPAQUE_FD` 消费者可启用 `skip_host_readback` 完全跳过 PCIe 暂存回读。
- **3 级环形滚动 DDGI（`ddgi_update.comp`）：** 以自车为中心的 3 级 `8 × 8 × 4` 探针级联（总计 **768 探针**），覆盖半径 `15 m / 50 m / 150 m`、垂向 Z 跨度 `6 m / 12 m / 24 m`，直接绑定 `PbrMaterialBuffer` 以准确捕获动态 glTF 自发光表面，并结合隧道天空遮蔽判定、Alpha-Masked 植被穿透与 Chebyshev 可见性检验抑制薄墙及桥底漏光；按自车 `2.5 m` 位移阈值与重置/天气变化按需触发整数环形滚动更新，并与同帧相机组融合于单次提交。
- **硬件 TLAS 掩码动态滚动快门、距离自适应材质 LOD 与 GPU 自动曝光（AE）：** `UpdateInstances` 在 TLAS 实例掩码中以 bit 6（`0x40`）标识静态可见实例、bit 7（`0x80`）标识运动可见实例（低位 0–5 保留供 Visual/Shadow/Ranging 共用），使运动车辆在常规光线与阴影/测距下保持完整硬件不透明加速（无需 `FORCE_NO_OPAQUE`），并在启用滚动快门/运动模糊时由 `photoreal_pt.comp` 按掩码硬件过滤静态/动态实例并结合 `GpuInstanceMotion` 逆变换求交；沥青标线/裂缝/积水与树冠植被材质采用距离自适应噪声 LOD 降低远场着色器 ALU；AE 通过 GPU 计算着色器直接归约场景对数亮度统计至小型主机缓冲，支持单相机独立 AE 与跨相机组锁定 AE（`ae_group_lock`）。
- **Free-List GPU 几何 Arena 与 5 级离线地图 BLAS 流送（`MapStreamingSceneBridge`）：** 衔接离线 `map.json` 地图包、5 级 `ChunkStreamer`（Core / Active / Preload / FarHlod / Release + 速度前瞻）与 `.gstex` 压缩纹理。GPU 顶点/索引/图元缓冲采用合并 Free-List 子分配 Arena，新块通过增量散射 `vkCmdCopyBuffer` 写入空闲槽位，淘汰块与旧 TLAS 挂入按提交序号回收的延迟销毁队列，全程消除全量几何重建与 `vkDeviceWaitIdle` 同步卡顿，且远景流送不破坏相机 SVGF/SHaRC/AE 时域历史。

## 每个采样时刻的数据流

1. 同一组相机读取相同世界快照（含统一的 256 m `WorldSnapshot::LocalChunkOrigin()`）。物理频率、控制频率、相机采样频率独立，使用统一时间轴。动态物体按[采样策略](simulation-runtime.md#可配置的状态采样策略)配置采样。
2. 共享网格、`.gstex` BC5/BC7 纹理、实例变换、静态底层加速结构（BLAS）和顶层实例结构（TLAS）。刚性车辆移动主要更新实例变换，变形网格单独评估更新成本。光追场景保留可能产生反射、阴影或 LiDAR/Radar 测距命中的画外物体；GPU LiDAR 与 Radar 管线（`GpuRangingSensorPipeline`）直接只读复用同一套 BLAS/TLAS，零额外几何显存拷贝。
3. Tier 1 对每个实例生成相机可见性掩码，按视图选择细节层级，并对比间接批量绘制与 Vulkan Multiview；Tier 2 统一走 `photoreal_pt.comp` 射线求交并复用共享 SHaRC/DDGI。两层均保留各相机独立的曝光、运动矢量与时域历史。
4. 复用主可见性获取深度、实例 ID、语义、法线和运动信息。按需启用多渲染目标，避免 HIL 为未订阅的真值支付带宽。玻璃、反射物体和透明表面的标注规则随传感器输出配置保存。
5. 本机 GPU 零拷贝路径支持 Vulkan `VK_KHR_external_memory_fd` 专用显存分配与 `VK_KHR_external_semaphore_fd` 时间线信号量导出（经 `PhotorealVulkanRenderer` / `ExternalExportHook` → `SimEngineApp` → `SimIpcServer` 端到端贯通，可选 `--enable-uds-external-fd` 与 `--skip-camera-host-readback` 完全免主机回读），经 UDS `SCM_RIGHTS`（`WireMessageType::kExternalMemoryFd`）传递文件描述符至 `CudaExternalInteropAdapter`（运行时经 `dlopen("libcuda.so.1")` 加载，零链接期 CUDA 依赖，绑定主 CUDA 上下文、显式 `CUstream` 同步并支持线性缓冲与 2D Mipmapped Array 导入）。面向外部 PC 或域控制器时，按[HIL 逐路流水线](hil-architecture.md#逐路流水线)执行格式转换、异步传输及接收确认。每路导出依赖自身及共享前置任务，禁止人为增加整组完成屏障。

## GPU Scene 数据共享

| 数据 | 布局与共享单位 | 更新条件 |
|---|---|---|
| MeshTable | meshId → 顶点、索引、各 LOD 范围、材质槽、局部包围盒、BLAS 引用 | 资产加载、5 级流送或版本切换 |
| InstanceTable | 稳定实例 ID 和代次、网格 ID、世界变换、上一帧变换、语义、材质覆盖、可见类别 | 每份快照按变更范围写入，删除时延迟回收槽位 |
| MaterialTable | 物理材质 ID / `PhotorealMaterialSlot` → 五域参数及 `.gstex` 纹理索引 | 版本切换时发布新表 |
| ViewTable | 外参、上一帧外参、投影或射线 LUT、滚动快门参数、裁剪范围、采样时刻和历史索引 | 每视图更新，历史以运行批次、相机和标定版本隔离 |

同一车型共享网格和可复用的底层加速结构。刚体移动只变更实例和顶层结构，骨骼变形另测更新与重建成本。运动矢量引用该相机上一次有效采样的姿态和顶点历史，不能直接引用最近一次物理步。跨视图只共享同版本、同时间语义的数据。

**共享检查。** 对两个相同车型实例只移动其一，确认静态网格没有重新上传，另一实例的位置、材质和实例标签不变。删除再生成同槽位对象，历史回放仍需命中旧代次。

## 单路径 BC5/BC7 纹理管线

为消除运行时未压缩 RGBA8 纹理显存膨胀与多路径维护分歧，GS-Sim 统一采用**单路径 `.gstex` BC5/BC7 块压缩纹理管线**（编解码与容器实现位于 `engine/assets/bc_codec.{hpp,cpp}`，离线打包由 `asset_compiler` 完成，运行时直接以 Vulkan 原生块压缩格式上传，不维护并行未压缩运行时纹理路径）：

| 贴图语义 | Vulkan 硬件格式 | 通道布局与 Mipmap 规则 | 压缩比 |
|---|---|---|---|
| BaseColor / Albedo | `VK_FORMAT_BC7_SRGB_BLOCK`（`BcFormat::kBC7_SRGB`） | RGBA（纯 CPU 多模式 BC7 编码器支持 Mode 1/3/5/6/7 与完整 Mode 0–7 解码及 AVX2 加速）；**线性空间 sRGB Mipmap**（先转线性空间盒滤降采样，再编码回 sRGB） | 4:1（16 B / 4×4 块） |
| 合并 ORM 贴图 | `VK_FORMAT_BC7_UNORM_BLOCK`（`BcFormat::kBC7_UNORM`） | **`R = AO, G = Roughness, B = Metallic`**，A = 1.0；多模式 BC7 线性空间盒滤降采样 | 4:1（16 B / 4×4 块） |
| 切线空间法线贴图 | `VK_FORMAT_BC5_UNORM_BLOCK`（`BcFormat::kBC5_UNORM`） | 两通道 BC4 存储 X、Y，着色器以 $z = \sqrt{\max(0, 1 - x^2 - y^2)}$ 重建；**逐级 Mipmap 重归一化法线** | 4:1（16 B / 4×4 块） |

- **容器与防篡改校验：** `.gstex` 文件使用固定 `GSTX` v1 二进制头、完整 Mip 表和连续块载荷，头部内置覆盖规范前缀、Mip 表与全部块数据的 SHA-256 摘要，加载阶段拒绝任何单字节损坏或篡改。
- **显存收益：** 相比未压缩 RGBA8 + Mip 链节省约 **75% 纹理显存**，使 RTX 5070 10 GiB 目标下 `kTextures` 得以从 4.0 GiB 压缩至 **3,584 MiB（3.5 GiB）**，从而为 11 路相机 SVGF 时域历史腾出预算。

## 多相机可见性掩码

每实例分配 32 位 cameraMask，位序由本批视图表给出。若只被 Cam0 和 Cam2 看见，掩码为 0x5。超过 32 个视图时分批。此掩码仅供主视图剔除，光追实例过滤另行编码。

1. 对实例或空间簇批量做保守视域测试。鱼眼按有效射线锥体的并集判断，保留跨边界物体。
2. 在各视图独立做遮挡测试和屏幕误差 LOD 选择。历史深度失效或镜头突变时退回保守可见，避免新出现的行人被剔除。
3. 按有效位展开（视图、材质管线、网格 LOD、实例）列表，前缀和压紧后生成间接绘制命令。记录缓冲溢出，禁止静默截掉实例。
4. 比较逐视图间接绘制与 Multiview 的提交时间、实际绘制三角形和 GPU 时间。画外车辆仍可参与反射和投影。

以逐视图、关闭遮挡剔除的画面做参考，检查鱼眼边缘和遮挡解除时是否有漏绘。对 11 路都可见的测试实例应得到低 11 位全为 1（0x7FF）。测试实例列表容量溢出时须报告视图、需求数和容量。

## Render Graph 任务依赖

每个 Pass 声明读写资源、视图范围、队列与外部依赖。编译时按生产者和消费者拓扑排序，剔除无订阅输出的分支，显式声明上帧历史，避免形成当帧环。

~~~mermaid
flowchart TD
    U[快照上传与 5 级流送同步] --> V[剔除与间接绘制 Tier 1]
    U --> T[构建或更新 BLAS 与 TLAS]
    U --> S[阴影 Tier 1]
    V --> P[透视主可见性 Tier 1]
    T --> F[鱼眼主射线 Tier 1]
    T --> D[3 级环形 DDGI 更新]
    T --> PT[路径追踪与 SHaRC 写入 Tier 2]
    T --> RANG[GPU LiDAR / Radar 共用求交]
    D --> PT
    PT --> SR[SHaRC 解析与衰减]
    PT --> SVGF[逐相机 SVGF 时域降噪]
    P --> G[逐视图表面数据]
    F --> G
    G --> A[几何真值与标签对齐]
    S --> L[PBR 与选择性光追反射 Tier 1]
    D --> L
    T --> L
    G --> L
    L --> C[降噪与 ACES 相机成像 ISP]
    SVGF --> C
    A --> O[按订阅逐路导出]
    C --> O
~~~

图为两层架构的阶段概览。具体依赖包括剔除写入到间接读取、加速结构构建到射线读取、颜色附件写入到计算采样。动态探针（DDGI）与 SHaRC/路径追踪使用本帧 TLAS 时，必须等待 TLAS 构建完成。跨队列用时间线信号量并处理所有权转移。通过逐通道关闭验证真值分支无需等待降噪，纯状态输出无需启动渲染。

透视主可见性和鱼眼主射线在 Tier 1 分别服务不同相机批次；Tier 2 通过 `photoreal_pt.comp` 统一处理透视、Brown-Conrady 畸变与鱼眼/LUT 相机。仅订阅透视几何真值时，若未启用其他射线任务，编译后应裁掉 TLAS、探针、阴影、反射和 ISP。跨帧历史（`ddgi_probe_history`、`sharc_accum`、逐相机 SVGF 历史）为显式导入资源，编译器发现当帧读写环或无生产者的读操作时，输出冲突资源和 Pass 名单。

## G-Buffer 与 MRT

同一视图的 RGB 与标签复用主可见性。透视采用多渲染目标，鱼眼与路径追踪将首次命中的同类字段写入存储图像。不同视点仍须独立求可见面。

| 字段 | 内部格式示例 | 下游 |
|---|---|---|
| 深度 | D32 或 R32F（历史槽紧凑为 `RGBA16F.w`） | 明确区分设备深度、光轴深度与射线距离 |
| 法线与粗糙度 | `RGBA32F`（当前） / `RGBA16F`（历史）或两通道八面体法线 | 着色、反射、SVGF 降噪 |
| 实例与材质 | 当前 `RG32_UINT`（历史打包为 `R32_UINT`） | 稳定 ID、类别、材质查询，背景使用保留值 |
| 运动 | `RGBA16F`（`xy` = 像素位移，`z` = `expected_prev_z`） | 按视图历史求像素位移与深度一致性校验，提供无效掩码 |
| 颜色 | `RGBA16F` HDR 中间色（`.a` 复用 `history_len`） | SVGF、À-Trous、ACES ISP、编码 |

优先通过实例表查语义，单个对象跨类别时使用图元或区域映射。透明玻璃的首界面与透过玻璃看到的对象可分别输出，输出接口必须指定标注规则。ID 不得线性过滤。导出格式与带宽见[性能预算](performance-budget.md#多通道输出带宽)。

**验收。** 在车窗遮挡行人场景分别导出首界面标签和透过玻璃的标签，确认深度与所选标签用同一命中。关闭语义通道后，比较其余通道及帧组编号，检查未订阅的导出缓冲不再分配。

## 显存生命周期与复用

长期驻留网格、`.gstex` 纹理和静态块 BLAS，按视图持有 SVGF 历史，按在途批次分配实例及输出缓冲。只有生命周期不重叠、内存要求兼容且已完成同步的临时资源才可别名复用。外部导出的图像必须等 CUDA、编码器或传输端释放。使用槽位代次和完成值防止提前覆盖。对外共享或复制到传输池的每段资源分别登记[缓冲租约](server-client.md#缓冲租约与回收)，拷贝完成后即可回收无其他引用的源图，目的槽继续受独立租约约束。

`VramBudgetTracker` 按 8 个固定类别实时追踪常驻与峰值占用，并在跨越 85% 软水位和 100% 硬水位时输出诊断日志。显存紧张时先减少并行视图批数和未订阅附件，再调整预取范围。HIL 验收中禁止静默降低画质。压力测试记录常驻量、峰值、在途帧数、等待时间及分块切换时的额外分配。

| 资源 | 首次需要 | 最早可回收时机 |
|---|---|---|
| 间接命令 | 剔除写入 | 引用它的最后一次绘制完成 |
| G-Buffer | 主可见性 | 最后一个着色、真值或降噪消费者完成 |
| SVGF 历史图 | 当帧时域累积 | 下一个有效采样读完，或重置后旧作业退役 |
| 导出槽 | 格式转换 | 所有本地 GPU、DMA 等访问已完成，持有该槽的消费者均已归还租约 |

让接收端持有一个槽位跨越多个周期，确认池满时触发背压或超时而非覆盖旧内容。异步队列的资源活跃期以完成信号确定，不能只按命令提交序号判断。Reset 后仍在途的导出池进入 Retired，允许旧租约精确归还。远端整组交付回执不参与本地槽引用计数。

## 空间索引与地图流送

世界系统共享对象 ID、代次、[ENU 分块位置](coordinate-system.md)、包围体、资源版本和生存期。不同查询各自建立索引，不用画面可见性决定对象是否存在。

| 任务 | 索引及更新方式 |
|---|---|
| 静态道路网格、建筑、植被 | 规则分块定位资产包，块内 BVH 做空间查询，跨块实例按 ID 去重 |
| 动态车辆、行人 | CPU 空间哈希或动态 BVH，按权威变换增量更新 |
| OpenDRIVE | 独立车道及路口索引，保留道路拓扑和信号关联 |
| 光追与碰撞 | GPU 使用共享 BLAS/TLAS（相机 + LiDAR + Radar），物理系统维护[独立 Jolt 宽阶段](physics-system.md#多速率区间检测)，按用途选代理 |

静态环境的流送输入仅为[离线发布的地图包](asset-specification.md#地图制作与发布)。`MapStreamingSceneBridge` 依照 `map.json` 块清单读取已合并的道路、编辑内容及 `.gstex` 纹理，增量构建块级 BLAS 并刷新 TLAS。设备相关 BLAS 的建立或重建不改变网格拓扑。缺失必需块时报告地图版本和块号，不回退到运行时生成道路。

**驻留分级。** 以下为视觉资源起测半径（对应 `ChunkStreamer` 5 级状态机：`Core` / `Active` / `Preload` / `FarHlod` / `Release`）。以所有活动视点、传感器量程、阴影和反射需求的并集提升资源等级。物理和场景资源按各自覆盖要求保留。

| 距离 | 级别与默认资源策略 |
|---|---|
| 0–100 m | `Core` 核心区，近场几何、完整 BLAS 及完整传感器代理 |
| 100–300 m | `Active` 活跃区，中等细节并保留关键轮廓与 BLAS |
| 300–800 m | `Preload` 预加载区，异步读取、解压 `.gstex` 与上传 |
| 800–2,000 m | `FarHlod` 远景区，HLOD 和低精度轮廓 |
| 更远 | `Release` 无查询和在途引用时退役并释放视觉资源与 BLAS |

沿车速、规划路径和可能分支前推（默认前瞻 5.0 s，120 km/h 对应约 166.7 m），覆盖最远可见或可测范围再加运动余量。按读取、解压、上传和建加速结构的 P99 调整提前量。分块经 `Requested → CpuReady → GpuReady → Published → Retired → Unloaded` 在快照版本边界切换，卸载使用滞回和最后引用完成信号，支持取消过期预取。HIL 关键资源未就绪时显式报告，禁止以漏物体或改变 NPC 状态维持帧率。测试高速行驶、岔路急转、瞬移和显存压力。

## 着色器和管线管理

1. 离线将 `engine/shaders/` 下全部 GLSL 着色器经 `glslangValidator -V --target-env vulkan1.3` 编译为 SPIR-V，通过结构静态断言（`static_assert`）与反射校验 CPU/GPU UBO、Push Constants 及 Render Graph 附件格式。以材质、投影、真值通道、光追路径和输出格式枚举可达变体，裁剪不使用的组合。
2. 缓存键包含着色器版本、变体、布局、附件、固定状态及设备兼容信息。加载时检查设备、驱动和管线缓存标识，失配或损坏时丢弃缓存并于预热阶段重建。
3. 按全场景及沿线预取清单建立关键管线并试运行，包括夜雨、玻璃、鱼眼和格式转换。预热缺项不得进入正式 HIL。运行中关键管线缺失时记录变体并报告失败，不在实时路径临时编译。
4. 开发模式允许异步热重载。布局兼容时在帧边界切换版本，保留旧管线至最后一次使用完成。失败沿用原版本并输出诊断。验证冷启动、驱动变更、缓存损坏和首次出现新材质时的耗时。

## 时域历史重置

视图历史按运行批次、世界代次、相机 ID、标定及分辨率绑定。DDGI 与 SHaRC 等共享光照历史按世界、空间区域和设备管理。连续帧的普通状态更新及远景地图块流送不改变世界代次，不误清空时域历史。新建或失效后正确初始化历史权重及有效标记。

| 事件 | 处理 |
|---|---|
| 场景 Reset 或 Reload | 清空旧批次的 SVGF、SHaRC、曝光、TAA、运动矢量、反射及 DDGI 探针历史 |
| 自车瞬移 | 清空相关相机 SVGF 重投影历史和失效区域缓存，首帧运动矢量标无效，触发 DDGI/SHaRC 重置 |
| 内参、外参、分辨率变化 | 重置受影响视图的 SVGF 与 AE 历史，投影参数变化时重建射线 LUT |
| 天气或照明突变 | 使 DDGI、SHaRC、反射、曝光及 SVGF 历史失效，保留未变化几何 |
| 回退或恢复 | 恢复兼容检查点，否则从已知初态预热并标记影响范围 |
| 传感器重新启用、GPU 迁移 | 清除或验证迁移后的对应历史和设备资源，再发布有效帧 |

对照冷启动与重置后的同一输入，检查拖影、错误光流和前一场景残留。纯 ENU 分块切换要正确重投影，不应触发瞬移清空。

## 光照和画质分档

| 效果 | Tier 1 实时 HIL/SIL 路径 | Tier 2 照片级路径追踪路径 |
|---|---|---|
| 车漆、金属 | PBR 清漆层、环境探针、近场选择性光追反射 | 多反弹路径追踪 + SHaRC 缓存 + 独立镜面/清漆 SVGF 分离通道 |
| 车窗、建筑玻璃 | 透射近似、菲涅耳反射、限定折射开销 | 物理菲涅耳透射/折射与车内可见性校验 |
| 湿路、积水 | 水膜、粗糙度调制、局部光追反射 | 物理湿滑粗糙度衰减、积水倒影（虚拟反射深度重投影）与间接光耦合 |
| 太阳、天空与夜间多光源 | 共享方向光阴影、局部接触阴影、2K HDRI 天空光 | 物理太阳圆盘软阴影、2K HDRI、Analytic Light SSBO + **ReSTIR DI**（含逆反射标志）、3 级环形 DDGI（动态 glTF 自发光 + 隧道天空遮蔽）+ SHaRC |
| 镜头与成像 | 标定投影、固定/自适应曝光、ACES 色调映射、可配置噪声 | 动态物体滚动快门（`GpuInstanceMotion`）、GPU 归约 AE、漫反射/镜面分离 SVGF + 自适应 `sigma_z` À-Trous、Sim2Real ISP（CMOS 噪声/WB/CCM/色差/眩光/雨滴）与 ACES 紧排编码 |

HIL 从单次反射、限定作用范围和按材质分配射线起步，按实测调整。必须检查降噪产生的拖影、细杆消失、车灯闪烁与相机间亮度差。GPU 激光雷达与毫米波雷达直接复用同一套 BLAS/TLAS，独立定义扫描时序、多径回波、噪声和五域物理材质响应（见[传感器系统](sensor-system.md)）。

## 三级反射

Tier 1 实时路径采用三级反射：基础层使用共享环境探针；中等光滑表面可按需启用屏幕空间反射（SSR），按命中可信度在离屏、遮挡断裂和边缘退回探针；重点车漆、玻璃和积水按预算使用近场硬件射线。对同一路径按可信度选择或混合，防止三份反射能量相加。DDGI 与 SHaRC 负责漫反射及多视角共享间接光。用跨镜头重叠区和画外车辆检查倒影，必要时关闭屏幕空间路径。

| 路径 | 输入与有效条件 | 失效时的选择 |
|---|---|---|
| 环境探针 | 局部探针位置、法线、粗糙度 mip | 查询天空或明确缺失标志 |
| 屏幕空间反射（SSR） | 同一视图的颜色与深度，检查命中厚度、边界和遮挡 | 按材质回退到探针或允许的光追路径 |
| 硬件反射 | TLAS、材质和反射射线，默认先测一次反弹 | 未命中时取环境，预算用尽时按固定质量档回退 |

用车身反射中仅在另一路画面可见的建筑检查跨镜头一致性。保持主相机不动，将反射物移出视口，记录反射突变和时域残影。

## 光追独立 LOD

按射线用途分别维护视觉、反射、阴影和测距代理。用距离、投影误差和材质决定反射代理，保持玻璃开口与轮廓。阴影可简化树冠，不能漏掉画外遮挡。测距代理（LiDAR/Radar）按几何误差及传感器规格固定，禁止随观察相机换级。若不同用途需要不同几何，分别构建代理实例或加速结构，并避免重复命中。对照[资产编译清单](asset-specification.md)定位来源。

**验收。** 强制视觉 LOD 连续切换，固定若干射线穿过窗框、护栏间隙与路缘，比较测距命中 ID 和距离。测距代理保持不变时结果应在数值容差内稳定。对反射与阴影分别记录轮廓误差、BLAS 增量及构建时间。

## 多 GPU 扩展

单卡基准达标后（RTX 5070 12 GB 配置 C 20 Hz、RTX 5080 16 GB 配置 C 30 Hz），面向更高分辨率或双卡 30 Hz 配置 C HIL 可按相机组分卡。引擎启动阶段通过 `--gpu-index <N>` 或 `--gpu-uuid <UUID>` 显式绑定目标 Vulkan 物理设备（消除多卡宿主机上的非确定性设备枚举），每卡保留本地场景副本和独立视图历史，广播同一批次的快照与资源版本。先测试七路透视和四路鱼眼分别排队，再按实测成本均衡。可分别计算共享光照或显式同步缓存，对比一致性和传输成本。各卡逐路提交输出，接收端按帧组和时间戳汇合，慢卡超期按台架协议处理。验收看最慢卡、跨卡等待与实际交付延迟，不将两卡显存简单相加。

每个工作端回传运行批次、帧组 ID、相机 ID、标定和资源版本。聚合端先校验再合并。固定 HIL 运行中不迁移带历史的相机。离线迁移时传递或重建历史并标记预热帧。模拟一张卡延迟、重复上报和版本不一致，验证不会混入上组结果。

## 渲染验证顺序

1. **共享光照（DDGI 与 SHaRC）。** 当前默认 3 级环形滚动 DDGI 探针网格为每级 `8 × 8 × 4`（共 768 探针），覆盖半径 `15 m / 50 m / 150 m`、垂向 Z 跨度 `6 m / 12 m / 24 m`（对应实际水平间距 `4.29 m / 14.29 m / 42.86 m`，垂向间距 `2.0 m / 4.0 m / 8.0 m`，每探针 24 条射线，Chebyshev 可见性检验与隧道天空遮蔽）；高密离线档可扩展探针分辨率向 1/3/8 m 间距逼近。配合 262,144 槽 SHaRC 世界空间辐射缓存与 ReSTIR DI 验证桥底、薄墙、隧道出入口、夜间车灯与 11 路重叠区一致性。
2. **受控画质对照。** 固定回放，依次测 Tier 1 纯光栅 PBR、增加环境探针、启用 DDGI、增加选择性光追反射、切换 Tier 2 路径追踪 + ReSTIR DI + SHaRC + 漫反射/镜面分离 SVGF，并保留 UE5 Lumen 对照。对玻璃清漆、夜雨积水、跨视野重复目标进行画质评审。
3. **真值与缓存。** 比较多渲染目标直接写出与按实例 ID 查表。评估深度、语义、实例、法线、光流依次开启的增量成本。关闭未订阅通道。测试重置、瞬移或重新标定后清理历史，防止降噪残影污染标签。超分辨率只作为独立实验，保留原生输出基准，禁止以生成帧计数。
4. **大场景和资源。** 验证单路径 `.gstex` BC5/BC7 纹理压缩、5 级 `MapStreamingSceneBridge` 分块预取、静态 BLAS 压缩、LRU 时域上限与延迟资源回收。测量转弯露出新区时的峰值及长尾延迟。

## 后端与算法选型

| 范围 | 锁定/当前实现 | 演进与备选 |
|---|---|---|
| 图形后端 | 直接无头 **Vulkan 1.3** RHI（`engine/rhi/vulkan/`），零 X11/Wayland 依赖，支持 `--gpu-index`/`--gpu-uuid` 指定设备、NVIDIA RTX 与 Mesa Lavapipe | 避免引入额外抽象层导致多视图/外部内存/光追能力受阻，保持单一生产后端 |
| 显存管理 | **VMA 3.0.1** + `VramBudgetTracker`（8 类水位监控）+ BAR 安全主机暂存池 + 延迟回收队列 | 单一路径管理 Vulkan 分配，与 `.gstex` BC5/BC7 单路径纹理协同控峰 |
| 直接多光源与漫反射间接光 | 低寄存器单遍 **ReSTIR DI**（Analytic Light SSBO + 紧排 `rg32ui` 懒分配时域复用，自动车灯/路灯按低照度门控，支持夜间逆反射标牌）+ 自研 3 级环形 **DDGI**（`ddgi_update.comp`，动态 `PbrMaterialBuffer` 自发光 + 隧道遮蔽 + Chebyshev 可见性） | 高密档可扩展探针分辨率或与 RTXGI-DDGI 对照验证 |
| 多相机间接辐射 | 自研 **SHaRC** 世界空间哈希辐射缓存（`sharc_resolve.comp`，262,144 槽 + 墓碑回收） | 与 RTXGI 2.0 SHaRC/NRC 参考方案持续对照收敛速度与内存开销 |
| 镜面反射与降噪 | Tier 1 近场 `GL_EXT_ray_query` + 探针；Tier 2 物理微表面遮蔽 GGX + 逐相机隔离 **漫反射/镜面分离 SVGF**（融合非虚反射重投影、YCoCg 方差钳制、虚拟反射深度重投影、解析坡度 `sigma_z` 与连续片上 LDS 高斯 Bloom） | 保持逐相机历史隔离；可选接入 NVIDIA NRD 做画质与耗时对照 |
| 测距传感器复用 | 统一 `GpuRangingSensorPipeline`（`lidar_rt.comp`、`radar_rt.comp`）共享同一 BLAS/TLAS | 零几何冗余，支持多径回波、微多普勒与五域材质联动 |
| 对照与参考 | [CARLA UE5 Lumen](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine)、[Falcor](https://github.com/NVIDIAGameWorks/Falcor)、[Vulkan-Samples](https://github.com/KhronosGroup/Vulkan-Samples) | 留在对照环境做画质与性能 A/B 基准评估 |

## 参考资料

- [UE Linux 图形后端配置](https://dev.epicgames.com/documentation/en-us/unreal-engine/linux-settings-in-the-unreal-engine-project-settings) 用于核对对照组。
- [Khronos Vulkan Samples](https://github.com/KhronosGroup/Vulkan-Samples) 用于核对无头 Vulkan 1.3 与 `GL_EXT_ray_query` 用法。
- [CARLA UE5 渲染架构](https://github.com/carla-simulator/carla/blob/ue58-dev/Docs/core_rendering.md)
- [Epic 硬件光追与 Lumen 性能指南](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-performance-guide-for-unreal-engine)
