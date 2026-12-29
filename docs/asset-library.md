# 仿真资产库选型、授权与自动入库

[返回总体设计](sim-engine-design.md) · v1.0 开发基线 · [3D 资产制作规范](asset-specification.md) · [AI Agent 与 Blender 自动制图](ai-agent-blender-map-pipeline.md)

**首版决策。** 用 ambientCG 建立道路实拍材质和损伤贴花库，用 Poly Haven 建立建筑模块、道路设施、植被与照明参考库，大型二进制资产统一托管于独立外部仓库 **`GraySnail/gs-sim-assets`**（由主仓库根目录 `assets.lock.json` 锁定版本，当前锁定位点 **`gs-sim-assets@v1.0.0`**，共 **21 项资产 / 100 个文件 / 约 146.8 MiB**）。`asset_library/` 在主仓库中保持 `.gitignore` 隔离，通过 `python3 tools/asset_manager/sync_assets.py` 拉取与 `--verify-only` 执行全量 SHA-256 校验。每项素材在内部只做一次来源核验、标准化和分级验收，多张地图按固定版本复用。Level 2 的日常制图不依赖公网素材站，也不要求逐图人工选材。

本文定义从外部资源到内部可用模板的流程。[资产制作规范](asset-specification.md#统一交付要求)规定成品质量与 `.gstex` BC5/BC7 编译规范，[自动制图专项](ai-agent-blender-map-pipeline.md#素材库与编辑层)规定模板如何进入地图。下节同时记录**已锁定的 `gs-sim-assets@v1.0.0` 生产基线库存（21 项资产 / 100 个文件）**与后续扩充候选目录。

[来源选型](#来源选型) · [首批素材目录](#首批素材目录) · [许可与交付](#许可与交付) · [内部资产库](#内部资产库) · [自动下载](#自动下载) · [预处理](#预处理) · [验收入库与版本管理](#验收入库与版本管理) · [首批建设与回归](#首批建设与回归)

## 来源选型

| 来源 | 首版定位 | 许可依据和引入方式 |
|---|---|---|
| [ambientCG](https://ambientcg.com/) | 主库。沥青、水泥、破损、井盖和标线外观 | [官方许可](https://docs.ambientcg.com/license/)说明下载资产与材质预览采用 CC0 1.0。优先使用官方 API 选择性同步 |
| [Poly Haven](https://polyhaven.com/) | 主库。高模、建筑立面、植被、PBR 材质与 HDRI | [资产许可和网站条款](https://polyhaven.com/en/license)区分 CC0 资产与网站内容。仅使用官方提供的下载与 API 途径 |
| [TextureCan](https://www.texturecan.com/) | 补充沥青封缝、程序化损伤和建筑纹理 | [使用条款](https://www.texturecan.com/terms/)对纹理、图形和照片声明 CC0，允许随项目和 3D 资产分发。首版从已取得的材料包导入 |
| [Quaternius](https://quaternius.com/) | 模块化街区、建筑远景与功能原型 | 下列两个套件页标为 CC0。记录免费版或付费版的实际内容，单独核对附带工程、脚本、字体和第三方文件 |
| [Poly Pizza](https://poly.pizza/) | 低复杂度交通设施原型 | 逐模型核对作者和许可，仅下表指定条目按页面所示 CC0 列为候选。不能按整站授权处理 |
| [CARLA](https://github.com/carla-simulator/carla#carla-licenses) | 第二批评估。交通设施、车辆、行人及场景参考 | 官方将专属资产列为 CC BY。须按版本确认文件归属、署名和可获得的源格式，不能将代码 MIT 许可套用到模型或 UE 内容 |
| [3DStreet](https://github.com/3DStreet/3dstreet-assets-source) | 默认排除在商业地图库之外 | 仓库说明对象默认采用 CC BY-NC-SA，另有声明者除外。仅在有独立适用许可且用途相符时引入对应对象 |

**优先自制的部分。** OpenDRIVE 决定可行驶面、车道线、停止线和斑马线的几何与位置。采用参数化构件生成路缘、连续护栏和标杆。面向指定地区的标牌图案、文字、灯组尺度、箭头方向和逆反射特征按目标地区要求与授权素材制作。主车外形、安装点和遮挡按实车核对。外部模型可作为结构参考，不能据其外观推定交通含义或控制逻辑。

## 首批素材目录

### 已锁定生产基线库存（`gs-sim-assets@v1.0.0`：21 项资产 / 100 个文件）

主仓库通过 `assets.lock.json`（commit `05287c95246070e399a8d27cd1727bf0b48d28e8`）锁定以下 **21 项已验收资产（共 100 个受控文件，总计 153,959,997 B ≈ 146.8 MiB）**，可通过 `python3 tools/asset_manager/sync_assets.py --verify-only` 一键校验完整性：

| 资产分类 | 数量 | 已锁定 `asset_id` 列表 |
|---|---:|---|
| 道路与建筑 PBR 材质 | 7 | `Asphalt020L`、`Asphalt033`、`Bricks075A`、`Concrete040`、`ph_asphalt_02`、`ph_concrete_pavement`、`ph_plastered_wall` |
| 2K HDRI 天空光照 | 6 | `sky_sunny_partly_cloudy`、`sky_overcast_wet`、`sky_sunset_golden`、`sky_night_clear`、`urban_street_01`、`urban_street_02` |
| 车辆与交通/道路 3D 模型（GLB） | 7 | `Vehicle_SedanA_Body_LOD0`、`Vehicle_SuvA_Body_LOD0`、`Traffic_GantryLight_Main_LOD0`、`Traffic_RoadSign_Main_LOD0`、`concrete_road_barrier_02`、`fire_hydrant`、`street_lamp_01` |
| 五域物理材质库 | 1 | `builtin_5domain_v1` |
| **合计** | **21** | 另含 `examples/Map01/Map01.xodr` 及 `manifests/` 来源授权清单，共计 **100 个受控文件** |

以下 32 个条目为持续扩充的候选详情页目录，另列两个分类入口。优先保存长期可追溯的详情页与来源 ID。带有效期的下载地址仅在实际获取时解析。标注的覆盖尺寸指一份纹理对应的实物范围，不能直接当成道路宽度或单个物件尺寸。

### 路面与局部细节

| 素材链接 | 来源与制作方式 | 建议用途和预处理 |
|---|---|---|
| [Asphalt 020 L](https://ambientcg.com/view?id=Asphalt020L) | ambientCG，摄影测量，约 4.6 × 4.6 m | 深色平整底材，作为新铺路起点（已入库） |
| [Asphalt 033](https://ambientcg.com/view?id=Asphalt033) | ambientCG，摄影测量，约 2.5 × 2.5 m | 粗颗粒道路，核对近场颗粒尺度（已入库） |
| [Asphalt 023 S](https://ambientcg.com/view?id=Asphalt023S) | ambientCG，摄影测量，约 1.25 × 1.25 m | 平滑灰色沥青，避免大面积重复 |
| [Asphalt 019](https://ambientcg.com/view?id=Asphalt019) | ambientCG，程序化 | 老化路面变体，分离明显重复的损伤 |
| [Asphalt Damage 001](https://ambientcg.com/view?id=AsphaltDamage001) | ambientCG，摄影测量，约 1.2 × 1.2 m | 单处裂纹和破损，提取有效区域 |
| [Asphalt Damage Set 001](https://ambientcg.com/view?id=AsphaltDamageSet001) | ambientCG，摄影测量贴花集 | 分离局部坑洼与破损，保留父资源 ID。禁止与单项重复计数 |
| [Manhole Cover 005](https://ambientcg.com/view?id=ManholeCover005) | ambientCG，摄影测量，约 0.8 × 0.8 m | 裁出井盖，核对实物直径和文字标识 |
| [Manhole Cover 007](https://ambientcg.com/view?id=ManholeCover007) | ambientCG，摄影测量 | 排水设施变体，井盖与路面材质分区 |
| [Road Lines 009](https://ambientcg.com/view?id=RoadLines009) | ambientCG，程序化 | 提取漆面边缘与磨损遮罩 |
| [Road Lines 011](https://ambientcg.com/view?id=RoadLines011) | ambientCG，程序化 | 标线外观变体，不改源线型和可识别区域 |
| [Concrete 040](https://ambientcg.com/view?id=Concrete040) | ambientCG，摄影测量，约 1.4 × 1.4 m | 混凝土基底，板缝按项目几何单独生成（已入库） |
| [Asphalt 01](https://polyhaven.com/a/asphalt_01) | Poly Haven | 粗糙、磨损沥青，检查色差及平铺效果 |
| [Asphalt 02](https://polyhaven.com/a/asphalt_02) | Poly Haven | 带细裂纹的灰色沥青，限制重复出现的显著特征（已入库 `ph_asphalt_02`） |
| [Asphalt Texture Covered by Bitumen](https://www.texturecan.com/details/263/) | TextureCan，程序化 | 沥青封缝、补丁及新旧材质交界 |

补充检索入口为 TextureCan 的 [Motorway](https://www.texturecan.com/tag/Motorway/) 和 [Bitumen](https://www.texturecan.com/tag/Bitumen/)。分类页只用于发现候选。正式记录必须落到具体素材页与文件版本。

### 建筑、设施、植被与照明

下表均来自 Poly Haven。面数为页面标示的近似三角形数，可能涵盖整套构件或多个细节版本。入库时另测每个实例展开后的面数、LOD、透明覆盖和显存。

| 素材链接 | 页面量级 | 建议用途和处理 |
|---|---:|---|
| [Modular Urban Apartments Facade](https://polyhaven.com/a/modular_urban_apartments_facade) | 11.8 万 | 住宅窗、门、转角和墙板拆分成有拼接锚点的模块 |
| [Modular Factory Facade](https://polyhaven.com/a/modular_factory_facade) | 17.5 万 | 厂房、库房和装卸口，区分真实开口与贴图窗 |
| [Concrete Road Barrier](https://polyhaven.com/a/concrete_road_barrier) | 8.1 万 | 隔离墩母版，重建低模和独立碰撞体 |
| [Concrete Road Barrier 02](https://polyhaven.com/a/concrete_road_barrier_02) | 4.3 万 | 隔离墩变体，测量端部与拼接间隙（已入库） |
| [Street Lamp 01](https://polyhaven.com/a/street_lamp_01) | 3.1 万 | 装饰型立灯，分离灯罩与发光区（已入库） |
| [Street Lamp 02](https://polyhaven.com/a/street_lamp_02) | 2 万 | 壁挂灯，保留墙面安装基准，不作道路立杆 |
| [Fire Hydrant](https://polyhaven.com/a/fire_hydrant) | 8.6 万 | 消防栓，简化细节并保持近场轮廓（已入库） |
| [Tree Small 02](https://polyhaven.com/a/tree_small_02) | 500 万 | 小树母版，先检查已有 LOD，再评估重建树冠 |
| [Fir Tree 01](https://polyhaven.com/a/fir_tree_01) | 800 万 | 冷杉，核对地区适用性、针叶覆盖和稀疏代理 |
| [Pine Tree 01](https://polyhaven.com/a/pine_tree_01) | 1,700 万 | 松树母版，优先离线烘焙与远景替身 |
| [Urban Street 01](https://polyhaven.com/a/urban_street_01) | HDRI | 阴天城市光照及粗糙度对照（已入库） |
| [Urban Street 02](https://polyhaven.com/a/urban_street_02) | HDRI | 街道反射与曝光对照（已入库） |
| [Urban Courtyard 02](https://polyhaven.com/a/urban_courtyard_02) | HDRI | 庭院反射与建筑材质对照 |

HDRI 默认用于离线材质验收。若作为环境光源，须核对太阳方向、亮度与动态天空，避免重复直射光。全景中拍到的车辆、楼房和标志不能充当可交互对象或测距依据。

### 套件与功能原型

| 素材链接 | 授权核对点 | 首版用途 |
|---|---|---|
| [Downtown City MegaKit](https://quaternius.com/packs/downtowncitymegakit.html) | Quaternius，CC0，免费版仅含部分内容 | 模块化美式街区，按地域和风格筛选，核对实际取得的构件 |
| [Modular Streets Pack](https://quaternius.com/packs/modularstreets.html) | Quaternius，CC0，提供 FBX、OBJ 和 Blender 格式 | 摆放及拼接原型，不能替代 OpenDRIVE 生成的路面 |
| [Traffic light A](https://poly.pizza/m/aYC3t5ymln) | Poly Pizza，Kay Lousberg，页面标示 CC0 | 信号状态绑定原型，检查独立灯面 |
| [Traffic light B](https://poly.pizza/m/Q6k7Izx6YD) | Poly Pizza，Kay Lousberg，页面标示 CC0 | 不同灯具外形的适配测试 |
| [Traffic Cone](https://poly.pizza/m/aDIrUbMbW3) | Poly Pizza，Quaternius，页面标示 CC0 | 施工锥占位与批量实例测试，正式使用前复核尺寸及反光带 |

## 许可与交付

**分开记录素材权利、获取方式和项目用途。** 下载权、修改权、商业使用、向外部服务提供预览、随地图交付和独立交付源文件逐项判定。每项记录为允许、禁止或待核实。待核实的用途不得自动放行。许可结论绑定取得的版本与证据，源站的说明更新时保留历史依据。

| 条件 | 内部处理 | 交付动作 |
|---|---|---|
| [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | 可作为自动准入的版权许可候选，仍检查标志、商标、人物隐私及嵌入的第三方内容 | 保存来源记录。另行履行在线 API 义务，不能把站点页面或标识随素材一起镜像 |
| CC BY | 确认许可版本和作者。以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)为例，需保留适用署名、许可链接和修改说明 | 生成随包署名表，包含作品、作者、来源、实际许可版本与变更。CARLA 具体版本不得自行假设为 4.0 |
| NC、SA、付费条款或混合授权 | 按具体用途隔离复核。含 NC 的条目不得进入默认商用集，带 SA 的改编内容需核对相同方式共享义务 | 未满足目标用途或交付方式时排除。付费取得文件不自动授予全部再分发权 |
| 自制或委托 | 登记作者、合同范围、素材依赖与权属凭据 | 按实际约定交付。使用外部贴图的自制模型仍须追踪贴图许可 |

**依赖追溯。** 一栋楼使用的窗框、墙面、店招、字体与贴图各有来源。减面、烘焙、图集和街区合并均保存全部父项，地图发布前遍历实际引用的完整依赖集合。若其中一张店招贴图不允许目标交付，替换该贴图并重新烘焙受影响的图集，重新验证后才能放行。不得仅删除署名记录或将混合产物统一标为 CC0。

**与 AI Agent 的边界。** 按[精修任务约束](ai-agent-blender-map-pipeline.md#工作方式与可插拔后端)只提供允许外发的证据。禁止在预览、任务日志或交付物中夹带受限源文件、付费凭据和访问令牌。素材能用于内部渲染，不代表允许将原始文件发往外部服务。

## 内部资产库

### 目录与持有关系

**公共素材库是本地制作工具的可选输入（独立外部仓库 `GraySnail/gs-sim-assets`，在主仓库 `.gitignore`）。** 素材和元数据都保存在文件目录中。取消 SQLite，不需要数据库服务、上传素材或联网注册。新建地图可从 `asset_library/` 选材，已有[独立地图目录](asset-specification.md#独立地图目录)可直接打开、编辑、重建和迁移，无需配置公共库。工具开发顺序见[独立开发计划](map-toolchain-development-plan.md)。

~~~text
asset_library/                      由 tools/asset_manager/sync_assets.py 按 assets.lock.json 同步
├── incoming/                         临时下载和授权导入区
├── quarantine/                       授权不明、损坏或验收失败
├── source/                           按来源、外部 ID 和修订保存的只读原件
│   ├── ambientcg/  polyhaven/  texturecan/
│   ├── quaternius/  polypizza/  carla/
│   └── custom/
├── materials/                        标准化视觉材质
│   └── asphalt/  concrete/  metal/  glass/  road_marking/  vegetation/
├── decals/                           裂纹、坑洼外观、补丁、轮迹与井盖
│   └── cracks/  potholes/  repairs/  tire_marks/  manholes/
├── models/
│   ├── buildings/  vehicles/  pedestrians/  vegetation/
│   └── traffic_signs/  traffic_lights/  street_furniture/
├── hdri/                             环境光照参考
├── physical_materials/               各物理域参数版本及绑定关系
├── compiled/                         按目标平台和编译版本生成的派生资源
├── manifests/                        来源证据、变更、质检与署名
├── releases/                         可选的选材快照，记录所选修订和摘要
└── index.json                        可选的检索缓存，删除后可重建
~~~

同一行并列的子目录为同级。`incoming`、`quarantine` 和 `source` 均不对制图任务直接开放。可选用的每个资产修订自带 `asset.json`，例如下列沥青材质。文件名仅作目录示意，实际通道以清单为准。

~~~text
materials/asphalt/Asphalt020L/r1/
├── asset.json
├── BaseColor.png
├── Normal.png
├── Roughness.png
└── preview.jpg
~~~

### 文件与内存索引

1. **记录。** 每个 `asset.json` 是对应修订的权威描述，含格式版本、下表元数据、各变体和文件清单。文件记录包含用途、相对路径、字节数和内容摘要。纹理还要给出通道、色彩空间与实物覆盖尺寸。来源网址仅用于追溯，不能作为加载路径。
2. **发现。** 启动时扫描已配置的本地分类目录，读取 `asset.json`，在内存中按资产 ID、修订、类型、标签、用途和依赖建立索引。先校验记录和准入状态，不能因文件存在就视为已发布。相同 ID 与修订但内容不同、依赖成环、文件缺失或路径越界时排除该项并报告具体文件。
3. **缓存。** `index.json` 仅加速扫描。检测目录增删、描述文件变化和缓存格式版本，复用未变化的条目。缓存丢失、损坏或状态不明时全量重扫。只读目录可只建内存索引。选中素材后仍要验证实际文件摘要，缓存不能替代许可和完整性检查。
4. **写入。** 在临时区完成文件与描述校验，再整体发布到新修订目录，刷新索引。旧修订保持可读。制图时将选定版本及依赖复制到地图内，后续公共库更新不会自动改写任何地图。

### 资产记录与检索

| 记录 | 必备信息 |
|---|---|
| 来源 | 平台、外部 ID、详情页、作者、取得时间、原版本、变体、格式、文件大小、源校验值和本地内容摘要 |
| 权利 | 许可名称与版本、条款链接、取得时的证据引用、可用范围、需履行义务、限制原因和复核记录 |
| 身份 | 不变的内部 asset_id、资产修订、父资源及部件 ID、分类标签、制作方式、适用地区和用途 |
| 尺度与摆放 | 单位、轴向、包围盒、底面与枢轴、安装锚点、净空、拼接端面、占地轮廓、纹理实际覆盖范围 |
| 外观与几何 | 贴图通道、色彩空间、法线约定、可平铺方向、LOD 面数、材质槽、纹理及加速结构预算 |
| 传感器与物理 | 物理材质 ID 和版本、语义类别、可见掩码、碰撞与求交代理、测量或近似标识、适用验证范围 |
| 生产与质量 | 处理配方、Blender 与编译器版本、输入输出摘要、检查结果、失败原因、准入用途和替代版本 |

同一素材的 2K 和 4K 文件是分辨率变体。由该素材生成的多个地图实例拥有各自的实例 ID。拆分出的可独立摆放构件保留父项。原站没有稳定修订号时使用文件内容摘要标识源修订。更换授权记录或改变派生配方也要生成新的内部修订，不能覆盖旧记录。

**给制图工具的查询。** 新建地图从本地可用目录筛选，已有地图默认只读取本图锁定清单。按用途权限、地区、类别、尺寸、锚点和传感器能力过滤，再按风格、重复间距及预算选材。候选按稳定 ID 排序后使用[地图种子](ai-agent-blender-map-pipeline.md#随机化规则)抽取。若缺少指定灯型，明确报告缺项。一般装饰可以按固定规则省略。禁止在线临时搜索一个相似模型替代。

## 自动下载

### 获取策略

**首版只为 ambientCG 和 Poly Haven 建立自动同步通道。** 其余来源使用已合法取得的本地素材包和伴随清单，进入相同预处理流程。没有明确的自动获取条件时，不批量抓取网页。未授权的付费包不自动购买。素材库维护与地图构建独立运行。

| 通道 | 资产发现与文件选择 | 约束 |
|---|---|---|
| [ambientCG API v3](https://docs.ambientcg.com/api/v3/assets/) | 通过 `/api/v3/assets` 按来源 ID 或关键词匹配，使用 `include=downloads` 取得可用文件，按 limit、offset 分页。核对精确 ID 后选择目标格式和分辨率 | 仅使用可访问的版本。依照[官方 API 说明](https://docs.ambientcg.com/api/)缓存目录并容忍服务中断，监测[接口变化](https://docs.ambientcg.com/updates/) |
| [Poly Haven API](https://polyhaven.com/our-api) | `/assets` 获取目录及分类，`/files/{id}` 获取各格式与分辨率的下载清单，连同其引用的贴图和附属文件一起锁定 | 使用项目专属 User-Agent。产品、网站或服务使用在线 API 时向用户明确标注 Poly Haven 来源。该义务与资产 CC0 分开记录 |
| 本地授权导入 | 对照套件版本、来源页、文件清单与授权凭据，逐项登记后再解包 | 来源缺失、包内许可冲突或仅有展示截图时隔离。原始购买凭据保存在受控位置 |

### 下载与恢复顺序

1. **生成需求清单。** 根据各分类的目标库存、实际缺口和已批准的来源 ID 生成候选。先拉取元数据，列出新增、变更、重复、预计字节数和无法取得的项目。已锁定并校验通过的内容不重复获取。
2. **选择变体。** 试样纹理优先 2K，近场母版可选 4K 或更高。模型优先 glTF/GLB，需要节点编辑时保留可用的 Blender 源工程，FBX、OBJ 作为交换备选。HDRI 保留动态范围。缺少必要通道或依赖时退回筛选，不用网页预览替代正式纹理。
3. **检查准入。** 检查来源、许可证据、允许用途、文件类型、依赖域名和磁盘预算。按站点限制并发与流量，凭据只交给相应的下载器。每次构建使用固定清单，禁止同步中途切换上游版本。
4. **获取与重试。** 下载到任务临时区，按文件记录进度。只有远端支持续传且文件版本未变化时才续接。遇限流按服务端等待提示退避。网络超时和临时服务错误可有限重试，达到次数或总时限即记录失败。授权拒绝、资源下架或条款变化转入复核，不无限重试。
5. **检查完整性。** 校验上游提供的大小与摘要，同时生成内部 SHA-256 内容摘要。上游未给摘要时标注仅有本地校验。验证实际文件类型、引用完整性、解压后大小与路径边界，禁止加载随包脚本。损坏包或缺件隔离，保留出处和错误。
6. **归档并派工。** 仅在整个依赖集合确认完整后将原件原子移入只读源区。相同字节可以共享存储，各自保留许可与来源。以源修订、处理配方和目标版本标识预处理任务，重复提交不得产生重复条目。

**离线保障。** 外部站点不可用时，已冻结的本地素材版本仍可用于制图。内部缺件时返回资产 ID、期望修订和缺失文件，交由独立同步任务补齐。仿真 Server 不发起下载。

## 预处理

### 纹理、贴花与 HDRI

1. **尺度与通道。** 登记实物覆盖宽高、纹理尺寸和单位面积像素密度。区分摄影测量与程序化来源。检查 Base Color、Normal、Roughness、AO、高度、透明度及金属度的可用性，解开已打包通道。底色按 sRGB 处理，法线、粗糙度及遮罩使用线性数据。转换法线 Y 方向时以源约定和标准光照测试为准。
2. **外观清理。** 检查残留阴影、镜面亮斑、明显重复物、文字与商标。底材验证四向平铺、接缝和远景过滤。局部裂纹、坑洼与井盖提取遮罩、扩展透明边缘并保留实际尺寸。贴花不得被误登记为整路平铺底材。
3. **派生版本。** 保留原始母版，生成适应近景、常规与远景的纹理、mipmap 和目标平台压缩版本。按[路面随机化设计](ai-agent-blender-map-pipeline.md#路面纹理与随机化)分别登记底材、破损、修补和标线掩码。HDRI 校验动态范围、朝向和曝光，保留参考光照版本。
4. **物理边界。** 平面裂纹、车辙颜色和修补贴花默认只改变外观。若要模拟真实坑槽，需单独提供已知深度和轮廓，同步更新接触面、测距几何及语义。没有尺寸依据的位移图不能直接驱动车辆动力学。

### 模型与模板

| 工序 | 输出和检查 |
|---|---|
| 隔离导入 | 禁用自动执行，检查缺失外部贴图、单位和轴向。按[统一坐标规则](coordinate-system.md#坐标和精度)验证真实尺寸、枢轴、朝向和部件变换 |
| 几何清理 | 移除无效面与重复对象，检查绕序、法线、切线、UV、非预期孔洞和材质分区。不得焊接护栏开口或跨部件简化 |
| 模块拆分 | 住宅按门窗、墙板和转角拆分。灯具单独保留灯面和安装点。建立部件到源网格、材质、语义及信号绑定的映射 |
| 实时化 | 先测源包已有 LOD，再按类别减面或重拓扑，烘焙高模细节到低模。按[建筑预算](asset-specification.md#建筑与街区)及[植被与设施预算](asset-specification.md#植被与道路设施)生成对应级数，逐视图检查轮廓和换级跳变 |
| 独立代理 | 碰撞体保留可接触表面，测距代理保留杆件、开口和玻璃等关键边界。树冠验证透射与覆盖。不得随视觉 LOD 改变测距结果 |
| 交换与回读 | 输出标准化网格、实例与锚点、贴图和源映射，重新导入检查尺寸、部件数、控制状态和纹理方向。按[资产离线编译](asset-specification.md#资产离线编译)生成平台派生文件 |

**树木示例。** Tree Small 02 页面标示约 500 万三角形。先分辨源文件中高模、已有低模和展开实例。若按普通树入库，可从规范的 8k、3k、800 三角形三级预算起测。树干保留几何，枝叶可改用烘焙叶簇和远景替身。若出现遮挡错误、严重透明过绘或轮廓丢失，改用其他模板或限制为离线母版，不按统一减面比例强制发布。

### 物理材质绑定

纹理与[物理材质库](physical-material.md#统一物理材质数据库)分别版本化。多个沥青外观可复用一个经验证的基础物理模板，井盖与标线单独分区。各部件绑定 optical、lidar、radar、acoustic、contact 参数及其来源。雨水和积雪由世界状态叠加，不在入库时固化。

普通 PBR 贴图不能给出 905 nm 或 1550 nm 的反射率、77 GHz 电磁响应、超声反射或轮胎附着系数。缺少数据时标为近似或缺测。允许近似的项目必须在质量报告中披露。需要实测参数的用例在模板筛选阶段排除未满足要求的资源。

## 验收入库与版本管理

### 发布条件

| 状态 | 进入条件 | 可用范围 |
|---|---|---|
| 候选 | 已有来源页与用途 | 只可参与筛选，不计可用库存 |
| 源文件已归档 | 来源、允许获取的依据、文件完整性均已记录 | 仅供离线预处理 |
| 待验收 | 标准化产物、代理及质检清单已生成 | 仅在隔离测试场景试用 |
| 离线制作验收通过 | 许可、文件、Blender 预览和交换资产回读通过 | 允许进入自动制图，生成 Level 2 候选地图 |
| 运行时验收通过 | 目标引擎完成指定用途的回读、渲染和代理检查 | 可随相应用途的正式地图包发布，标定与 HIL 指标另验 |
| 隔离 | 权利、完整性、几何或质量有未解决问题 | 记录原因和修复入口，不得被自动选择 |
| 已停用 | 已发布修订被替换或发现缺陷 | 停止新增引用，按影响范围处理已发布地图 |

**准入顺序。** 先检查许可、来源与依赖，再检查文件、尺寸、着色与资源预算，最后用固定机位、参考几何和射线在独立测试场景回读。按[资产入库验收](asset-specification.md#资产入库验收)保留晴天、逆光、夜间、雨后及鱼眼近场证据。缺少目标引擎回读时仅标记离线检查结果。原型资产不能自动升级为 Level 2 资产，单项入库也不代表整图达成 HIL 时限。

**示例。** 将 Asphalt 020 L 的一份文件登记为深色沥青底材，核对 4.6 m 实物平铺尺度和通道，生成 2K 制图变体。将 Asphalt Damage 001 独立登记为贴花。发布清单分别锁定两项修订与材质版本。自动制图工具可用同一底材生成新铺与磨损路段。仅替换裂纹时重建含该贴花的图集与地图块，不改车道、灯组或碰撞面。

### 地图构建与回退

1. **锁定选材。** 制图工具将选定资产及其依赖的 ID、修订、变体、用途权限和文件摘要写入本图清单。公共库的选材快照仅供追溯。继续制作以地图副本为准，不能在同一任务中混入刚同步的新资源。
2. **按用途复制。** 完整地图保存编辑和重建所需的本地副本、生成规则、源映射及必要署名。运行精简包只保留实际需要的派生资源。分别核对可编辑源文件与运行产物的分发权。禁止外发源文件时，不得把缺源的精简包标为可编辑交付。
3. **显式更新。** 扫描指定地图的清单，在内存中反查受影响的模板、图集和地图块。仅在明确升级某张地图时复制新修订并重新验证。在临时目录构建新版本，验收通过后切换入口，失败保留原可用版本。已复制到其他机器的地图不会被自动发现或更新。
4. **停用与回退。** 质量回退只选择仍满足用途许可的历史版本。发现权属争议时冻结相关新交付，列出受影响的已交付地图，按核查结果替换、重建或恢复。不能通过切回旧快照绕过新的限制。

## 首批建设与回归

以下为库存规划，合计 **485 项**。按可独立选用的资产或构件计数，同一资产的贴图通道、分辨率、格式、LOD 和摆放次数不重复计数。套件拆分后按验收通过的构件计数，不再叠加父包。目标没有要求首轮下载全部资源。

| 类别 | 目标数 | 首批来源 |
|---|---:|---|
| 沥青底材 | 20 | ambientCG、Poly Haven |
| 混凝土材质 | 15 | ambientCG、TextureCan |
| 裂纹与破损贴花 | 50 | 摄影测量损伤集、合规自制 |
| 修补与污染贴花 | 30 | TextureCan、自制遮罩 |
| 井盖及排水设施 | 20 | ambientCG、参数化模型 |
| 建筑表面材质 | 50 | ambientCG、Poly Haven |
| 模块化建筑构件 | 150 | Poly Haven、Quaternius、自制 |
| 交通设施 | 80 | 自制地区模板、Poly Haven、合规引入的专用模型 |
| 树木 | 20 | Poly Haven 母版、自制低模 |
| 灌木与草地 | 30 | 开放素材、程序化植被 |
| 环境光照 | 20 | Poly Haven HDRI |

**首轮先验证一条可用链路。** 选择两套不同尺度的沥青、一套损伤贴花、一套井盖、一套建筑模块、一种隔离墩、一棵树和一张 HDRI。配合已有或自制的必要交通要素，先在无人编辑条件下验证一次获取、多图复用、单项替换和独立部署。通过后再扩充目录。每轮按用途统计可用库存、类别缺口、重复率、失败原因、下载量、缓存命中和处理峰值。

| 用例 | 预期结果 |
|---|---|
| 重复同步同一来源，导入两个分辨率 | 相同内容不重复传输，变体归到同一资产，来源可追溯 |
| 网络中断、限流或上游文件变更 | 有限重试，版本变化时不拼接旧分片，已锁定目录仍可离线制图 |
| 素材含缺失贴图、错误轴向或未说明的子许可 | 不完整版本不发布，诊断指向具体依赖或部件 |
| 一张受限贴图参与多个合并图集 | 可以反查所有受影响块，禁止不相符的地图交付 |
| 切换视觉 LOD、改变裂纹变体 | 车辆接触、测距几何和路网保持一致，语义与实例映射完整 |
| 仅具视觉参数的资产用于严格标定任务 | 预检拒绝并列出缺失物理域，不能以颜色推算实测参数 |
| 制图期间更新树木模板，随后回退 | 在途任务仍使用冻结版，后续只重建依赖块，回退前复核许可 |
| 禁用公网素材源、移除制作工具后加载已发布地图 | 仿真只依赖[运行时地图包](operations.md#地图包加载)，无下载请求、无在线生成 |
| 移走公共库或删除缓存后重新打开地图 | 已有完整地图可在新位置离线编辑和重建。公共库恢复后从各项 asset.json 重建相同的可用候选集合 |
