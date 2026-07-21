# Qwen-VL 四代论文深度解析

本文分析四篇本地论文：

| 代际 | 本地论文 | arXiv | 本文中的定位 |
| --- | --- | --- | --- |
| Qwen-VL | [PDF](../paper/qwen-vl-2023.pdf) | [2308.12966](https://arxiv.org/abs/2308.12966) | 固定视觉 Token 的经典三段式 VLM |
| Qwen2-VL | [PDF](../paper/qwen2-vl-2024.pdf) | [2409.12191](https://arxiv.org/abs/2409.12191) | 动态分辨率与统一图像/视频位置编码 |
| Qwen2.5-VL | [PDF](../paper/qwen2.5-vl-2025.pdf) | [2502.13923](https://arxiv.org/abs/2502.13923) | 高效原生分辨率、绝对时间与视觉 Agent |
| Qwen3-VL | [PDF](../paper/qwen3-vl-2025.pdf) | [2511.21631](https://arxiv.org/abs/2511.21631) | 多层视觉融合、256K 上下文与多模态推理 |

这里的“版本”指模型代际，不是同一 arXiv 论文的修订版本。

## 0. 逐篇精读入口

这篇文档负责横向比较；逐篇架构、训练、实验和批判性分析见：

- [Qwen-VL（2023）论文精读](./02_qwen_vl_2023_paper_analysis.md)
- [Qwen2-VL（2024）论文精读](./03_qwen2_vl_2024_paper_analysis.md)
- [Qwen2.5-VL（2025）论文精读](./04_qwen2_5_vl_2025_paper_analysis.md)
- [Qwen3-VL（2025）论文精读](./05_qwen3_vl_2025_paper_analysis.md)

## 1. 贯穿四代的核心问题

Qwen-VL 系列一直采用可辨认的主干：

```text
image/video
    -> Vision Encoder
    -> Vision-Language Connector/Merger
    -> Visual Tokens
    -> Qwen Decoder-only LLM
    -> text / box / point / JSON / action
```

四代演进并不是反复推翻主干，而是在回答四个逐渐变难的问题：

1. 原始 Qwen-VL：怎样让 Qwen-7B 看图，并统一生成文字和坐标？
2. Qwen2-VL：怎样摆脱固定分辨率，并把二维图片和三维视频位置交给 LLM？
3. Qwen2.5-VL：怎样降低动态高分辨率的计算量，并获得精确时间、文档和 Agent 能力？
4. Qwen3-VL：怎样避免视觉信息只在输入层注入一次，并扩展到 256K、多步推理和 MoE？

## 2. 原始 Qwen-VL：建立典型 VLM 主干

### 2.1 核心思想

原始 Qwen-VL 将强视觉编码器、轻量视觉压缩器和强语言模型连接起来，再把 Caption、VQA、OCR、Grounding 和对话统一为自回归文本生成。

模型包含三部分：

| 模块 | 初始化 | 参数量 |
| --- | --- | ---: |
| Vision Encoder | OpenCLIP ViT-bigG | 1.9B |
| VL Adapter | 随机初始化的单层 Cross-Attention | 0.08B |
| LLM | Qwen-7B | 7.7B |
| 合计 |  | 9.6B |

它不是“ViT 后直接接一个 Linear”，也不是 BLIP-2 的多层 Q-Former，而是一个带二维位置信息的 Cross-Attention Resampler。

### 2.2 一次完整前向传播

第二阶段使用 448 x 448 图像，ViT Patch Stride 为 14：

$$
448/14=32,\qquad N_{patch}=32\times32=1024
$$

视觉编码器得到：

$$
F_v=ViT(I),\qquad F_v\in\mathbb{R}^{B\times1024\times d_v}
$$

Adapter 维护 256 个可训练 Query：

$$
Q\in\mathbb{R}^{256\times d_a}
$$

Cross-Attention 可简化为：

$$
A=softmax\left(\frac{(QW_q)(F_vW_k)^T}{\sqrt d}\right)
$$

$$
Z_v=A(F_vW_v),\qquad Z_v\in\mathbb{R}^{B\times256\times d_l}
$$

论文在 Query/Key 注意力中加入二维绝对位置编码，以减少从 1024 压缩到 256 时的空间信息损失。

然后视觉 Token 被放入特殊边界之间：

```text
text-before <img> [256 visual embeddings] </img> text-after
```

从 LLM 视角看，图像是上下文中一段连续 Embedding，不需要视觉词表 ID。

### 2.3 为什么使用 256 Query Resampler

如果把 1024 个 Patch 全部送入 LLM，Self-Attention 成本和 KV Cache 都会增大。固定 256 Token 将视觉长度压缩为四分之一。

相比平均池化，Cross-Attention 允许不同 Query 根据内容聚合不同区域；相比完整 Q-Former，单层 Adapter 参数和训练成本更低。

工程解读：这是一种明确的“视觉带宽上限”。它提升效率，但复杂文档、密集小目标和超高分辨率图像都必须争夺同样的 256 个槽位。

### 2.4 输入与输出统一

原始 Qwen-VL 把坐标归一化至 `[0, 1000)` 并直接文本化：

```text
<ref>击掌的位置</ref><box>(536,509),(588,602)</box>
```

像素坐标到归一化坐标的转换为：

$$
x'=\left\lfloor1000\frac{x}{W}\right\rfloor,\qquad
y'=\left\lfloor1000\frac{y}{H}\right\rfloor
$$

因此同一个 LM Head 可以生成：

- Caption；
- VQA 答案；
- OCR 文本；
- 指代表达；
- Bounding Box。

这个设计的创新是接口统一，不代表它在密集检测上一定优于专用检测器。文本坐标会受数字 Token、格式错误和自回归误差累积影响。

### 2.5 三阶段训练

#### 阶段 1：大规模弱标注对齐

- 原始图文数据约 5B 对，清洗后 1.4B；
- 英文约 77.3%，中文约 22.7%；
- 图像分辨率 224；
- 冻结 Qwen-7B；
- 训练 Vision Encoder 和 VL Adapter；
- 用文本交叉熵预测 Caption。

目的：在不破坏语言模型的前提下，让视觉系统产生 Qwen 能使用的表示。

#### 阶段 2：多任务预训练

- 分辨率提升到 448；
- 解冻并训练全部模块；
- 七类任务合计约 76.8M 样本；
- 同时训练 Caption、VQA、Grounding、Ref Grounding、Grounded Caption、OCR 和纯文本。

纯文本数据不是附属品，它用于抵消联合训练对原有语言能力的侵蚀。

#### 阶段 3：视觉指令微调

- 约 350K 指令样本；
- 包含多图、多轮、定位和纯文本对话；
- 冻结 Vision Encoder；
- 训练 Adapter 与 LLM。

这一阶段将预训练能力转化为对话式指令遵循能力，得到 Qwen-VL-Chat。

### 2.6 原始 Qwen-VL 的创新与局限

创新：

1. 位置感知的轻量视觉压缩；
2. 多图交错输入；
3. 中英文 OCR 与文档任务；
4. 用文本格式统一 Grounding；
5. 清晰的冻结/解冻三阶段训练。

局限：

1. 固定 448 分辨率；
2. 每张图固定 256 Token；
3. 视觉二维位置进入 LLM 后仍受一维序列位置限制；
4. 视频不是原生建模重点；
5. 坐标文本化不等于连续几何建模；
6. 语言先验可能压过视觉证据，产生幻觉。

## 3. Qwen2-VL：从固定输入转向动态视觉 Token

### 3.1 核心思想

Qwen2-VL 没有继续用“所有图片缩放成 448，再压成固定 256 Token”的方案。它让不同尺寸图片产生不同数量的视觉 Token，使 Token 预算与图片信息量相关。

模型包括约 675M 参数的 ViT，以及不同规模 Qwen2 LLM：2B、7B、72B 版本共享同一视觉编码器规模。

### 3.2 Naive Dynamic Resolution

改动包括：

1. 去掉 ViT 固定绝对位置 Embedding；
2. 使用 2D-RoPE 表示 Patch 的二维位置；
3. 按输入分辨率生成可变长度 Patch 序列；
4. 在推理时用最大 Token/像素预算限制显存；
5. 使用 MLP 将相邻 2 x 2 Patch 合并成一个视觉 Token。

假设动态调整后的尺寸为 $H'\times W'$，Patch Size 为 14，合并四个相邻 Patch 后：

$$
N_v\approx\frac{H'}{28}\frac{W'}{28}
$$

这意味着简单小图可以少用 Token，复杂文档可以多用 Token。代价是 Batch 内序列长度动态变化，训练并行、Padding 和显存预测更复杂。

### 3.3 M-RoPE

传统 LLM RoPE 只需要一维位置 $p$。图像需要高度和宽度，视频还需要时间。Qwen2-VL 把 RoPE 通道拆成：

$$
position=(t,h,w)
$$

- 文本：`t = h = w = token_position`，等价于普通 1D-RoPE；
- 图片：`t` 固定，`h/w` 随二维 Patch 坐标变化；
- 视频：`t` 随帧推进，`h/w` 表示帧内位置。

这让同一个 LLM Attention 可以在统一位置系统中处理文本、图片和视频。

### 3.4 统一图像与视频

视频被视为空间 Patch 加时间轴。论文使用深度为 2 的 3D Convolution/Temporal Patch，将连续两帧组合；静态图片则可视作两张相同帧，以复用同一视觉流程。

视频按约 2 FPS 采样，并通过动态调整每帧分辨率控制总视觉 Token，论文训练设置中单视频上限为 16384 Token。

### 3.5 训练

Qwen2-VL 延续三阶段思路：

1. 首阶段重点训练 ViT，约 600B Token；
2. 第二阶段全参数训练，额外约 800B Token；
3. 第三阶段冻结 ViT，用 ChatML 多模态指令数据训练 LLM/连接部分。

两段预训练合计约 1.4T Token，只有文本 Token 提供监督。数据加入视频、文档、多图、Agent 和纯文本。

### 3.6 相比原始 Qwen-VL 的关键变化

```text
固定 448                -> 动态原生宽高比
固定 256 Query Token    -> 可变 Patch + 2x2 Merge
2D 绝对位置 Adapter     -> ViT 2D-RoPE + LLM M-RoPE
图片为主                -> 图像/视频统一
单一 7B LLM             -> 2B / 7B / 72B
```

最重要的范式变化是：Qwen2-VL 不再把每张图强制压缩成相同信息带宽。

## 4. Qwen2.5-VL：效率、精确时间与真实世界任务

### 4.1 核心思想

动态分辨率提升了视觉细节，但全局 Self-Attention 对视觉 Patch 的复杂度为 $O(N_v^2)$。Qwen2.5-VL 的主要目标是让动态高分辨率变得可计算，并把能力推进到文档解析、长视频定位和 GUI Agent。

### 4.2 重新设计的 ViT

视觉编码器从头训练，主要配置为：

- Hidden Size：1280；
- Layers：32；
- Heads：16；
- Patch Size：14；
- Window Size：112 x 112，即 8 x 8 Patch；
- 第 7、15、23、31 层使用全局注意力，其余使用 Window Attention；
- 使用 RMSNorm 和 SwiGLU，使 ViT 结构更接近 LLM。

Window Attention 将大多数层从全局 $O(N_v^2)$ 降为近似随 Patch 数线性增长；少数全局层负责跨窗口交换信息。

### 4.3 Vision-Language Merger

相邻 2 x 2 Patch 特征拼接后，通过两层 MLP 映射到 LLM 隐藏维度：

$$
z_{i,j}=MLP([x_{2i,2j};x_{2i+1,2j};x_{2i,2j+1};x_{2i+1,2j+1}])
$$

这延续了 Qwen2-VL 的动态长度，同时将视觉 Token 数缩小到原 Patch 数的四分之一。

### 4.4 动态 FPS 与绝对时间 M-RoPE

Qwen2-VL 的时间位置主要随“第几帧”递增。同一真实事件如果以不同 FPS 采样，会得到不同位置间隔。

Qwen2.5-VL 让 M-RoPE 的时间 ID 与绝对时间对齐：

```text
video A: 1 FPS -> t = 0, 1, 2, 3 ...
video B: 2 FPS -> t = 0, 0.5, 1, 1.5 ...（概念表示）
```

实际实现由离散 Position ID 表达，但核心是时间间隔代表真实时长，而不是单纯代表帧序号。这样模型更容易理解视频速度，并进行秒级事件定位。

### 4.5 空间坐标发生变化

原始 Qwen-VL/Qwen2-VL 主要将框归一化到 `[0,1000)`。Qwen2.5-VL 使用与实际输入尺寸对应的绝对坐标，并支持 Bounding Box、Point 和 JSON 输出。

工程解读：绝对坐标让模型直接学习图像尺度，但输出后处理必须知道送入模型的实际 Resize 尺寸；不同预处理器的坐标还原逻辑不能混用。

### 4.6 数据与能力

预训练规模从 Qwen2-VL 报告中的约 1.2T 扩展到约 4.1T Token，数据重点包括：

- 高质量交错图文；
- OCR、表格、公式、乐谱和布局解析；
- Grounding、Pointing、Counting；
- 视频 Caption 和时间定位；
- GUI 与 Agent 交互轨迹；
- 多模态 STEM 推理。

它的提升不是单靠 Window Attention，而是架构效率让更高分辨率和更大数据成为可能。

## 5. Qwen3-VL：多层视觉注入、超长上下文与推理后训练

### 5.1 模型家族

Qwen3-VL 提供四个 Dense 规模：2B、4B、8B、32B，以及两个 MoE 规模：30B-A3B、235B-A22B。`A3B/A22B` 表示每个 Token 的激活参数规模，而不是总参数量。

模型提供 Non-thinking 与 Thinking 版本，用于低延迟直接回答和复杂多步推理。

### 5.2 视觉编码器变化

Qwen3-VL 使用 SigLIP-2 架构视觉编码器，并继续进行动态分辨率训练：

- 默认较大模型使用 SigLIP2-SO-400M；
- 较小的 2B/4B 使用 SigLIP2-Large 约 300M；
- 使用 2D-RoPE；
- 按输入尺寸插值绝对位置 Embedding；
- 仍用两层 MLP 合并 2 x 2 视觉特征。

相比 Qwen2.5-VL 从头训练自研 ViT，Qwen3-VL 更强调复用 SigLIP-2 的强视觉预训练并继续适配。

### 5.3 DeepStack

普通 VLM 只把 ViT 最后一层特征投影后放入 LLM 输入。问题是低层纹理、边缘和局部信息可能在深层语义化过程中丢失。

Qwen3-VL 从 ViT 三个不同层级提取特征，分别经过专用 Merger，然后以残差形式加到 LLM 前三个对应层的视觉位置 Hidden State：

$$
H_l^{vision}\leftarrow H_l^{vision}+M_l(F_{v,k})
$$

关键价值：

- 同时利用低层细节、中层结构和高层语义；
- 不增加输入上下文长度；
- 视觉信息不再只在 Embedding 层注入一次；
- 改善视觉-语言对齐和细粒度感知。

代价是视觉特征缓存、跨层路由和实现复杂度增加。

### 5.4 Interleaved M-RoPE

原始 M-RoPE 把 Head Dimension 连续切成 `t/h/w` 三段。不同维度区段对应不同 RoPE 频率，可能造成某个轴偏向高频、另一个轴偏向低频。

Qwen3-VL 将 `t/h/w` 在通道维上交错分配，使每个轴都同时覆盖高频和低频：

```text
旧：tttt... hhhh... wwww...
新：thwthwthw...
```

这减少频谱不平衡，特别有利于长视频位置建模。

### 5.5 视频时间改用显式文本

Qwen2.5-VL 将绝对时间写入 M-RoPE Position ID。长视频可能产生巨大且稀疏的时间 ID，而且训练需要覆盖大量 FPS。

Qwen3-VL 改为在视频时间块前添加显式文本时间戳：

```text
<3.0 seconds> [visual tokens]
<00:01:25> [visual tokens]
```

优点是时间语义显式、可解释，并能直接生成时间答案；缺点是占用少量额外上下文。

### 5.6 256K 预训练流水线

Qwen3-VL 预训练分四阶段：

| 阶段 | 可训练模块 | Token 预算 | 序列长度 | 目的 |
| --- | --- | ---: | ---: | --- |
| S0 | 仅 Merger | 67B | 8,192 | 视觉-语言对齐 |
| S1 | 全参数 | 约 1T | 8,192 | 多模态预训练 |
| S2 | 全参数 | 约 1T | 32,768 | 长上下文预训练 |
| S3 | 全参数 | 100B | 262,144 | 超长文档和视频适配 |

后训练继续采用：

1. 长 Chain-of-Thought SFT；
2. 强教师知识蒸馏；
3. 强化学习。

论文还将样本级 Loss 调整为平方根归一化的 Token Loss，以平衡长短样本、纯文本和多模态数据对梯度的贡献。

### 5.7 坐标又回到归一化表示

Qwen3-VL 相比 Qwen2.5-VL 重新采用 `[0,1000]` 归一化坐标。论文给出的动机是增强不同分辨率、宽高比下的鲁棒性，并简化后处理。

这说明坐标表示不存在绝对单向演进：绝对坐标保留原生尺度，归一化坐标则更利于跨尺度统一和部署。

## 6. 四代差异总表

| 维度 | Qwen-VL | Qwen2-VL | Qwen2.5-VL | Qwen3-VL |
| --- | --- | --- | --- | --- |
| 视觉编码器 | OpenCLIP ViT-bigG 1.9B | 自适应 ViT 675M | 从头训练的 32 层 ViT | SigLIP-2 300M/400M |
| 图像尺寸 | 固定 224/448 | 动态分辨率 | 原生动态分辨率 | 原生动态分辨率 |
| 连接器 | 256 Query Cross-Attention | 2x2 Merge + MLP | 2x2 Merge + 两层 MLP | MLP + DeepStack Merger |
| 视觉 Token | 固定 256/图 | 随分辨率变化 | 随分辨率变化 | 随分辨率变化 |
| ViT 位置 | 绝对二维位置 | 2D-RoPE | 2D-RoPE | 2D-RoPE + 插值绝对位置 |
| LLM 多模态位置 | 普通序列位置 | M-RoPE | 绝对时间 M-RoPE | Interleaved M-RoPE |
| 视频时间 | 非主要设计 | 帧序号式时间轴 | M-RoPE 对齐绝对时间 | 显式文本时间戳 |
| 视频效率 | 抽帧式迁移 | 2 帧 Temporal Patch | 动态 FPS + Window Attention | 长上下文 + 自适应采样 |
| 坐标 | `[0,1000)` | `[0,1000)` | 输入尺度绝对坐标 | `[0,1000]` 归一化 |
| 上下文重点 | 多图交错 | 长视频与多模态 | 小时级视频、文档、Agent | 原生 256K 多模态 |
| LLM | Qwen-7B | Qwen2 1.5B/7.6B/72B | Qwen2.5 3B/7B/72B | Qwen3 Dense + MoE |
| 后训练 | 350K SFT | 多模态 ChatML | 高质量 SFT、Agent 数据 | CoT SFT + 蒸馏 + RL |

## 7. 如何实现一个可学习的 Mini Qwen-VL

### 7.1 最小架构

```text
SigLIP/ViT
  -> patch features [B, Nv, Dv]
  -> 2x2 merge or learnable-query resampler
  -> projector [B, M, Dllm]
  -> replace image placeholder embeddings
  -> causal LLM
  -> next-token loss on assistant tokens
```

### 7.2 输入组装伪代码

```python
patches = vision_encoder(pixel_values)
visual_tokens = connector(patches)

text_embeds = llm.embed_tokens(input_ids)
inputs_embeds = replace_image_placeholders(
    text_embeds,
    visual_tokens,
    image_token_mask,
)

labels = input_ids.clone()
labels[user_mask] = -100
labels[image_token_mask] = -100

output = llm(
    inputs_embeds=inputs_embeds,
    attention_mask=attention_mask,
    labels=labels,
)
```

必须保证：

- Placeholder 数量与视觉 Token 数完全一致；
- 多图按输入顺序一一替换；
- Padding 与因果 Mask 正确；
- 视觉位置和 User Prompt 不计算 LM Loss；
- Resize 后尺寸、Grid Shape 与坐标还原信息被保留；
- 训练和推理使用同一 Chat Template。

### 7.3 动态分辨率预处理

```python
def resize_to_budget(h, w, patch=14, merge=2,
                     min_pixels=None, max_pixels=None):
    # 1. 保持宽高比
    # 2. 让 h、w 对 patch * merge 可整除
    # 3. 将总像素约束在预算内
    # 4. 返回 resized_h/w 与 grid_h/w
    ...
```

视觉 Token 数可估算为：

$$
N_v=\frac{H'}{P\cdot m}\frac{W'}{P\cdot m}
$$

其中 $P=14$，2x2 Merge 时 $m=2$。这个公式应在训练前用于 Batch Token Budget，而不是只看图片张数。

### 7.4 推荐训练顺序

1. 冻结 Vision Encoder 与 LLM，仅训练 Projector/Resampler；
2. 解冻视觉编码器最后若干层与 Projector；
3. 使用 Caption + OCR + VQA + 纯文本联合训练；
4. 使用多轮视觉指令数据做 SFT；
5. 加 Grounding 数据，严格验证坐标协议；
6. 最后再扩展视频、M-RoPE 或 DeepStack。

## 8. 论文阅读时最值得复现的实验

### 8.1 实验 1：连接器消融

比较：

- Linear Projector；
- 2-layer MLP；
- 32/64/256 Query Resampler；
- 2x2 Patch Merge。

同时报告准确率、视觉 Token 数、首 Token 延迟和显存，而不是只看 Benchmark。

### 8.2 实验 2：视觉证据依赖

对同一问题分别输入：正确图片、错误图片、空白图片、关键区域遮挡图片。若答案几乎不变，说明模型依赖语言先验而非视觉证据。

### 8.3 实验 3：分辨率曲线

在 OCR、图表和自然图片上分别改变 `max_pixels`，画出：

```text
任务得分 vs 视觉 Token 数 vs 推理时间
```

不同任务的最佳分辨率不会相同。

### 8.4 实验 4：位置编码

比较 1D-RoPE、2D-RoPE、M-RoPE，并重点测试极端宽高比、多图顺序和长视频时间定位。

### 8.5 实验 5：DeepStack

比较只使用 ViT 最后一层与注入低/中/高三层特征，观察 OCR、小物体、纹理和通用 VQA 的变化。

## 9. 总结

Qwen-VL 四代的主线可以压缩成四句话：

```text
Qwen-VL：把视觉压成固定 Token，接入 Qwen，并统一文本与坐标输出。
Qwen2-VL：让视觉 Token 随分辨率变化，并统一文本、二维图像和三维视频位置。
Qwen2.5-VL：用窗口注意力和绝对时间提升高分辨率、长视频、文档与 Agent 能力。
Qwen3-VL：用多层视觉注入、频率均衡位置编码和超长后训练推进多模态推理。
```

学习这个系列时，不要只记模型名称。真正需要追踪的是四个变量：视觉 Token 数、空间/时间位置表示、视觉信息注入深度，以及训练数据与 Loss 如何平衡视觉能力和语言能力。
