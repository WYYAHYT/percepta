# Percepta 模型集成计划

2026-12-02 · 基于 `main` 的 `100d54f`

首批通过现有 SDK 和 HTTP 接口接入 14 个模型。其中 5 个用于实例分割，6 个用于单目深度，2 个用于双目深度，1 个用于标定三目深度。每个模型选定一个推理配置。现有 SAM3、FoundationStereo、Fast-FoundationStereo、MVSAnywhere HERO 和 DA3-BASE 用作回归对照。 [原有五模型验收](model-isolation.md#13-最终版本五模型gpuhttp验收2026-11-12)

## 资产准备

Stereo Cross-Injection 的官方权重仍需审批。VGGT-Omega 1B-512 的权重已从魔搭获取并核对 Meta 发布的 SHA-256。

各运行时的 `uv_envs/<model>/assets.json` 记录上游版本、文件名、许可证和 SHA-256。优先比对上游提供的摘要。模型文件存放在 Git 忽略的 `checkpoints/` 或现有模型资产目录。 [现有资产清单示例](../uv_envs/da3/assets.json) · [模型资产契约](model-isolation.md#54-模型资产契约库负责的部分)

## 14 个模型和首轮资产

### 实例分割（5 个）

| 模型 | 首轮权重与辅助资产 | 接入范围 |
|---|---|---|
| YOLOE-26s | `yoloe-26s-seg.pt`、文本编码器 `mobileclip2_b.ts` 和固定版本的 Ultralytics CLIP tokenizer。 [官方文档](https://docs.ultralytics.com/models/yoloe/) · [分割权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26s-seg.pt) · [Apple 文本编码器](https://docs-assets.developer.apple.com/ml-research/datasets/mobileclip/mobileclip2_b.ts) · [Tokenizer](https://github.com/ultralytics/CLIP) | 首版接文本提示，保留原图网格的实例 mask。 |
| YOLO26n-seg | `yolo26n-seg.pt`。 [官方文档](https://docs.ultralytics.com/models/yolo26/) · [分割权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt) | 文本按权重类别表筛选，支持固定类别。 |
| SAM 2.1 Hiera Small | `sam2.1_hiera_small.pt`，以及同版本的 `sam2.1_hiera_s.yaml`。 [官方代码](https://github.com/facebookresearch/sam2) · [权重与配置](https://huggingface.co/facebook/sam2.1-hiera-small/tree/main) | 单图点、框提示，保留支持的正负点语义。 |
| Grounded SAM 2 | 复用 SAM 2.1 Small。文本检测使用 `IDEA-Research/grounding-dino-tiny`，下载 `model.safetensors` 及其模型、预处理器和 tokenizer 配置。 [官方组合](https://github.com/IDEA-Research/Grounded-SAM-2) · [检测器权重](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/main) | 文本检测产生候选框，再交给 SAM 2.1，统一封装实例结果。 |
| SAM-V | `sam_v_stage2.pth`、VGGT-1B 的 `model.pt`，以及上游指定的 HQ-SAM ViT-H 权重，按上游路径命名为 `sam_vit_h_4b8939.pth`。 [SAM-V 权重](https://huggingface.co/Frank-Gong123/SAM-V/tree/main) · [VGGT-1B](https://huggingface.co/facebook/VGGT-1B/blob/main/model.pt) · [HQ-SAM 权重](https://drive.google.com/file/d/1qobFYrI4eyIANfBSmYcGuWRaSIXfMOQ8/view) · [上游说明](https://github.com/gong208/SAM-V) | 先复现上游 Web demo 的 Stage 2 点提示路径。官方仓库的 Table 1 单实例基准使用 Stage 1，如需复现该指标，再加入 `sam_v_stage1.pth`。 |

### 单目深度（6 个）

| 模型 | 首轮权重与辅助资产 | 接入要点 |
|---|---|---|
| YOLO26n-depth | `yolo26n-depth.pt`，使用官方文档的加载方式获取并固定下载产物。 [官方深度文档](https://docs.ultralytics.com/tasks/depth/) | 读取 `result.depth.data`，核对原图对齐和目标工位的米制误差。 |
| DA3Metric-Large | `model.safetensors`、`config.json`。 [权重](https://huggingface.co/depth-anything/DA3METRIC-LARGE/tree/main) · [尺度公式](https://github.com/ByteDance-Seed/Depth-Anything-3#-available-models) | 传入标定焦距，按官方公式换算为米，对齐至原图。 |
| Depth Anything V2 Metric Hypersim Small | `depth_anything_v2_metric_hypersim_vits.pth`。 [室内米制权重](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/tree/main) | 室内米制基线，使用 metric 路径的预处理和有效深度范围。 |
| MoGe-3 ViT-L | `model.pt`。 [权重](https://huggingface.co/Ruicheng/moge-3-vitl/tree/main) · [运行时](https://github.com/microsoft/MoGe) | 使用输出的米制深度及有效区，核对内参与原图网格的对应关系。运行时需验证 FlexGEMM/Triton。 |
| OptiGeo | `OptiGeo.pt`。 [权重](https://huggingface.co/mxliu-hku/OptiGeo/tree/main) · [代码](https://github.com/mx-liu6/OptiGeo) | 用透明和反光物体样本评估深度及有效掩码。资产预检须覆盖所选推理路径的离线初始化。 |
| Depth Pro 2 Small | `depthpro2-s-bgcc6f8bg3.pt`。首版传已知 `fx`，在模型配置里显式设 `fov_checkpoint_uri=None`，关闭预设的 FoV 权重加载。以后启用自动焦距时再下载 `depthpro2-fov-ew55zg4kq7.pt`。 [模型权重与焦距说明](https://github.com/apple-aiml-research/ml-depth-pro-2#models) · [预设源码](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/src/depth_pro_2/model.py) | 单帧原图米制深度。验收天空和超出有效距离的像素处理。 |

### 双目深度（2 个）与三目深度（1 个）

| 模型 | 首轮权重与辅助资产 | 接入要点 |
|---|---|---|
| Lite Any Stereo V2 Small | `LAS2_S.pth`。 [权重](https://huggingface.co/tomtomtommi/LiteAnyStereoV2/tree/main) · [代码](https://github.com/TomTomTommi/LiteAnyStereo) | 首轮用 S 档测延迟及机器人近距视差覆盖。 |
| WAFT-Stereo SynLarge Small | `SynLarge/DAv2S-4.pth`、`configs/SynLarge/DAv2S-4.yaml`。按锁定源码核实 Depth Anything V2 Small 初始化资产及离线缓存。 [权重](https://huggingface.co/MemorySlices/WAFT-Stereo/tree/main) · [配置](https://github.com/princeton-vl/WAFT-Stereo/blob/main/configs/SynLarge/DAv2S-4.yaml) | 使用上游同档配置，核对视差边界和 resize 后的长度缩放。 |
| MapAnything Apache | `model.safetensors`、`config.json`。 [权重](https://huggingface.co/facebook/map-anything-apache/tree/main) · [代码](https://github.com/facebookresearch/map-anything) | 输入三路已标定图像，使用 `depth_z`。验证固定相机位姿和米制尺度确实生效。 |

Ultralytics 按 AGPL-3.0 或 Enterprise 处理。YOLOE 使用的 Apple MobileCLIP2、Depth Pro 2 和 SAM-V 权重各有非商业研究条款。WAFT 权重卡标注 BSD-3-Clause，上游可视化 demo 另有 NVIDIA 条款。 [Ultralytics](https://www.ultralytics.com/license) · [MobileCLIP2](https://github.com/apple/ml-mobileclip/blob/main/LICENSE_MODELS) · [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL) · [SAM-V](https://github.com/gong208/SAM-V#license) · [WAFT](https://github.com/princeton-vl/WAFT-Stereo#visualization)

## 实施顺序

1. **固定运行时和验收样本。** 为每个新运行时建立独立的 `uv` 项目，固定源码、Python/Torch/CUDA 和依赖。核实所有资产，包括配置、tokenizer、外部 backbone 和首次加载会触发的下载。集成前先用上游推理入口验证本地资产可离线加载，接入后使用 `percepta models check` 复核部署配置。配置启用时才加载相应运行时。 [现有隔离方案](model-isolation.md#5-目录与依赖约定)
2. **接单图分割。** YOLOE、YOLO26n、SAM 2.1、Grounded SAM 2 以 `BaseTool` 接入注册表，复用分割 worker 和 `make_observation()`。适配器负责 RGB/BGR、letterbox 逆变换、坐标和阈值。对 Grounded SAM 2 保留检测得分和分割得分各自的含义。用独立工具名和 `options.tools` 从 SDK 或 HTTP 选择。 [工具基类](../src/percepta/tools/base.py) · [分割 worker 接口](../src/percepta/backends/base.py)
3. **接单目深度和目标融合。** 先用 Depth Anything V2 Metric Small 打通一条单图路径，再接其余 5 个。定义单目 worker 的 RGB、可用标定输入及 `float32 (H,W)` 输出。通过请求范围内的共享数据把每相机深度交给 `multi_view_3d`，优先使用调用方明确提供的 `Calibration.depth`，其余相机使用推理结果。深度用米制相机 `+Z` 表示，按原图网格对齐，像素无效用 `0`。记录深度来源及模型权重摘要。依赖标定的推理需把有效标定和模型标识纳入缓存键，或使用现有的无缓存路径。覆盖一条 `YOLOE-26 → 单目深度 → multi_view_3d` 的完整链路。 [Calibration](../src/percepta/schema.py) · [融合](../src/percepta/fusion.py) · [PipelineRunner](../src/percepta/pipeline.py)
4. **扩展双目与三目后端。** 新增双目 worker adapter，将左校正图的 `float32` 像素视差交给 `stereo_3d`，复用 `Z = fB/d` 和世界坐标转换。三目 adapter 输出原图网格上的 `(3,H,W)` 米制相机 Z 深度和可选置信度，扩展 `triview_3d` 的后端加载及 provenance。首版沿用每个几何工具在服务启动配置里选择一个后端的方式。三目沿用三张同尺寸标定图以及可见表面几何语义。 [双目实现](../src/percepta/tools/stereo_3d.py) · [三目实现](../src/percepta/tools/triview_3d.py) · [三目协议](../src/percepta/backends/multiview_protocol.py)
5. **接 SAM-V 跨视角分割。** 新增多图 worker，输入同场景视角及一个点提示。通过请求 `context` 指定点所在相机，把同一物体的各视角结果作为不同 `Percept` 返回，并用 `extras` 记录本次请求的关联标识。用源相机变化、遮挡和原图分辨率恢复做回归。 [Prompt](../src/percepta/schema.py) · [SAM-V 推理说明](https://github.com/gong208/SAM-V)
6. **整体验收与文档。** 为每个模型提供配置、资产清单、可复现的离线 smoke 和模型选择示例。对接线和协议增加 CPU fake 与 HTTP 契约测试，真实权重测试标为 `gpu`。用现有冻结字段和扩展点实现。如果审阅确认需要新增公开可选字段，把根规格及镜像、决策和兼容性检查一起纳入对应变更。 [项目协作规则](../AGENTS.md)

## 验收标准

| 层级 | 通过条件 |
|---|---|
| 资产和运行时 | 14 个首轮配置的主权重与必要依赖均通过路径、版本、摘要检查。禁网时完成启动、一次推理和正常关闭。模型缺失、崩溃和不支持的提示按现有约定映射到 `unavailable` 或 `invalid_request`。 |
| 分割 | 与固定版本的官方示例对照实例数量、框、分数及 mask。验证 `top_k`、阈值、空结果 `not_found` 和原图 `(H,W)`。SAM-V 额外验证一条点提示在多个视角对应同一实例。 |
| 单目与几何 | 使用已知距离和平面靶记录绝对深度误差，用标定桌面物体记录世界坐标误差。覆盖米和毫米混淆、相机 Z 和射线距离混淆、原图对齐、无效像素。双目覆盖视差符号、近距范围和 `Z=fB/d`。三目覆盖尺度、外参方向、退化标定和视角顺序。误差阈值按实际工位距离和容许误差确定。 |
| 接口与回归 | 同图、同配置比较本地和 HTTP 的 mask、框、状态及几何字段，采用固定容差检查浮点结果。跑 CPU `pytest`、可选 OpenCV `pytest`、`ruff`、锁文件检查和真实 HTTP smoke。原有五模型配置和默认流水线通过回归。 |
| 记录 | 每个模型记录权重版本、设备、输入分辨率、预热后的延迟和显存，以及已知场景限制。把技术接入通过和工位精度通过分别记录。 |

## Public models deployment

在仓库根目录按模型名准备运行时和资产。`configs/local-<model>.yaml` 对应下面的模型名。

| 准备脚本 | 模型名 |
|---|---|
| `bootstrap_segmentation.py` | `yoloe-26`、`yolo26-seg`、`sam2`、`grounded-sam2`、`sam-v` |
| `bootstrap_mono_depth.py` | `yolo26-depth`、`da3metric`、`depth-anything-v2-metric`、`moge3`、`optigeo`、`depth-pro-2` |
| `bootstrap_public_geometry.py` | `lite-any-stereo`、`waft-stereo`、`map-anything` |

```bash
uv sync --locked
uv sync --project uv_envs/depth-anything-v2-metric --locked
uv run python scripts/bootstrap_mono_depth.py depth-anything-v2-metric
uv run percepta models check --config configs/local-depth-anything-v2-metric.yaml
uv run python scripts/model_integration_smoke.py --config configs/local-depth-anything-v2-metric.yaml
uv run percepta serve --config configs/local-depth-anything-v2-metric.yaml
```

双目先用 `uv sync --locked --extra stereo` 装 OpenCV。几何资产脚本使用对应模型环境运行，该环境提供 `huggingface_hub`。

在单目服务使用 `context={"return_depth": True}` 获取和原图对齐的 `extras.depth`。传入标定可支持要求焦距的模型。需要目标的世界坐标时，合并所选分割与单目配置的 `tools`，将 `pipeline.default` 设为 `[yoloe_26, mono_depth, multi_view_3d]`，并传入相机标定。调用方提供的 `Calibration.depth` 优先。 [实现决策](decisions.md#d48--carry-estimated-depth-within-one-pipeline-request)

### 实机记录

使用 RTX 3090，对同一输入分别跑本地 SDK 和 loopback HTTP。

| 路径 | 已验证 |
|---|---|
| 单图分割 | YOLOE-26s、YOLO26n-seg、SAM 2.1 Hiera Small、Grounded SAM 2 返回非空实例 mask，两条接口的结果一致。 |
| 跨图分割 | SAM-V Stage 2 在两个输入视图上返回关联实例。SDK 和 HTTP mask 一致。测试把同一张图作为两个视图，真实视角变化和遮挡仍需实测。 |
| 单目深度 | 六个模型均返回与原图对齐的有效深度，两条接口一致。YOLOE-26s、YOLO26n-depth 与 `multi_view_3d` 的联合调用返回世界坐标，并记录深度模型来源。 |
| 双目与三目 | Lite Any Stereo V2 Small、WAFT-Stereo SynLarge Small、MapAnything Apache 均返回有限的世界几何，两条接口一致。 |

真值为 1 m 的合成平面上，Lite Any Stereo V2 和 WAFT-Stereo 的深度中位数分别为 1.0008 m 和 1.0015 m，MapAnything 为 0.7349 m。OptiGeo 在同一合成场景的单视角上预测 172.49 m。上述记录用于接口和尺度初检，真实工位精度待测。 [验证入口](../scripts/model_integration_smoke.py) · [单目 GPU 回归](../tests/gpu/test_mono_depth_models.py) · [双目和三目 GPU 回归](../tests/gpu/test_public_geometry_models.py)

SAM-V 部署使用 PyTorch 2.10 / CUDA 12.8，保留上游 `timm==1.0.22`。SAM-V 请求需传入两张或以上同场景图像，在 `context.sam_v_prompt_camera` 指定正点所在的相机名。每个视图的 `Percept.extras.instance_group_id` 标识同一请求内的匹配实例。 [SAM-V 配置](../configs/local-sam-v.yaml)

## WildDet3D 和 SAM 3.1

WildDet3D Stage 3 已用真实权重在 RTX 3090 上验证。以公交车图像测试文本、框和点提示，每种提示分别使用模型估计的深度和外部标定深度。六组 SDK 与 HTTP 对照的二维框和三维框角点一致。用部署脚本准备源码与资产后，复跑 `bus` 文本提示仍返回同一个检测。三维框按观测的 `object_id` 在 `Percept.extras.boxes3d` 中查找，坐标单位为米。有外参时返回世界坐标，否则返回相机坐标。 [部署配置](../configs/local-wilddet3d.yaml) · [权重清单](../uv_envs/wilddet3d/assets.json)

```bash
uv sync --project uv_envs/wilddet3d --locked
uv run python scripts/bootstrap_wilddet3d.py
uv run python scripts/model_integration_smoke.py --config configs/local-wilddet3d.yaml --image /path/to/bus.jpg --prompt bus
```

SAM 3.1 用每个提示独立的单帧 Multiplex 会话。在 RTX 3090 上使用公交车照片测试，文本、框和点提示各返回一个实例，SDK 与 HTTP 掩码逐像素一致。权重从魔搭固定版本获取，SHA-256 与 Meta 官方记录一致。 [部署配置](../configs/local-sam3-1.yaml) · [权重清单](../uv_envs/sam3-1/assets.json)

```bash
uv sync --project uv_envs/sam3-1 --locked
uv run python scripts/bootstrap_segmentation.py sam3-1
uv run percepta models check --config configs/local-sam3-1.yaml
uv run percepta serve --config configs/local-sam3-1.yaml
```

## VGGT-Omega 1B-512

`triview_3d` 的 `vggt-omega` 后端接收同一场景的三张等尺寸 RGB 图和对应标定。模型预测深度和相机位姿，适配器以实测相机基线和预测基线的长度比估计米制尺度。工具将恢复到原图网格的相机 Z 深度按输入内参和外参投影至世界坐标，输出可见表面几何。权重采用 FAIR 非商业研究许可。 [部署配置](../configs/local-vggt-omega.yaml) · [权重清单](../uv_envs/vggt-omega/assets.json) · [上游许可](https://github.com/facebookresearch/vggt-omega/blob/main/LICENSE)

以三对基线长度比的中位数作为尺度。任一对基线换算后的相对误差超过 35% 时，请求返回 `unavailable`，错误码为 `metric_alignment_failed`。该阈值用于检查相机布局，深度精度需单独验证。VGGT-Omega 和 MapAnything 的米制误差未经标定，`uncertainty_m` 为 `null`。 [适配器](../src/percepta/backends/vggt_omega_adapter.py)

RTX 3090 上验证了 Middlebury TempleRing 三张标定图，SDK 和 HTTP 的世界坐标几何一致，三张图共 921,600 个有效深度像素，模型推理约 529 ms。真值为 1 m 的合成平面返回的世界坐标质心 Z 约为 1.64 m。 [Middlebury 数据](https://vision.middlebury.edu/mview/data/) · [合成场景验证入口](../scripts/model_integration_smoke.py)

```bash
uv sync --project uv_envs/vggt-omega --locked
uv run python scripts/bootstrap_public_geometry.py vggt-omega
uv run percepta models check --config configs/local-vggt-omega.yaml
uv run percepta serve --config configs/local-vggt-omega.yaml
```

本机 SAM 3.1 和 VGGT-Omega 分别监听 `127.0.0.1:8798` 和 `127.0.0.1:8800`，由用户级临时 systemd 单元 `percepta-sam3-1.service` 和 `percepta-vggt-omega.service` 运行。
