# Vision-Language 模型：概念、技术路线与发展历程

> 本文面向已经具备深度学习、Transformer 和 PyTorch 基础的读者。目标不是介绍“怎么调用一个模型”，而是建立理解现代 Vision-Language Model（VLM）的完整框架。

## 1. VL、VLM 和 LVLM 分别是什么

Vision-Language（VL）研究如何让模型联合处理视觉与语言。视觉输入可以是图片、文档页面、图表、视频帧或 GUI 截图；语言既可以是输入条件，也可以是模型输出。

- **VL**：整个视觉-语言研究方向。
- **VLM**：Vision-Language Model，能够联合建模视觉和语言的模型。
- **LVLM/MLLM**：Large Vision-Language Model / Multimodal Large Language Model，通常指以大语言模型为推理和生成核心的大型视觉语言模型。

典型映射是：

```text
(image/video/document, text instruction) -> text / box / point / action / structured data
```

VLM 与传统视觉模型的区别，不只是类别更多，而是任务接口发生了变化：分类器只能从固定标签集中选择；VLM 可以用自然语言描述开放世界中的对象、关系、原因和操作步骤。

## 2. VL 解决的核心问题

VL 并不是简单地把 ViT 和 LLM 拼在一起，它需要同时解决五个问题。

1. **视觉表示**：如何把不同分辨率、宽高比和时长的视觉输入编码为 Token。
2. **模态对齐**：如何让视觉特征进入语言模型的语义空间。
3. **信息融合**：文本如何关注图像区域，多张图和视频帧如何互相交互。
4. **能力学习**：模型如何获得 OCR、Grounding、文档理解、空间推理和视觉问答能力。
5. **输出统一**：如何用一个生成接口同时表达文本、坐标、结构化数据和 Agent 动作。

现代 VLM 的主流答案可以概括为：

```text
视觉编码器 + 跨模态连接器 + 自回归语言模型 + 大规模多任务数据
```

## 3. 典型架构

### 3.1 视觉编码器

视觉编码器通常使用 ViT、CLIP/SigLIP Vision Encoder 或其变体。图像被划分为 Patch：

$$
I\in\mathbb{R}^{H\times W\times3}
\rightarrow
X_v\in\mathbb{R}^{N_v\times d_v}
$$

若 Patch Size 为 $P$，忽略特殊 Token 时：

$$
N_v=\frac{H}{P}\frac{W}{P}
$$

分辨率提升会让视觉 Token 数按面积增长。图片边长扩大两倍，视觉 Token 数约扩大四倍，因此高分辨率与计算成本是 VLM 的长期矛盾。

视觉编码器需要学习的不只是物体类别，还包括：

- 小文字、符号与公式；
- 局部属性和细粒度差异；
- 二维空间关系；
- 页面布局与阅读顺序；
- 视频中的时间变化。

### 3.2 跨模态连接器

视觉编码器输出维度 $d_v$ 通常不同于 LLM 隐藏维度 $d_l$，因此需要连接器：

$$
Z_v=f_{connector}(X_v),\qquad Z_v\in\mathbb{R}^{M\times d_l}
$$

常见方案如下。

| 方案 | 代表模型 | 特点 |
| --- | --- | --- |
| Linear/MLP Projector | LLaVA、Qwen2-VL | 简单稳定，容易端到端训练 |
| Query Transformer/Q-Former | BLIP-2 | 用可学习 Query 压缩视觉信息 |
| Cross-Attention Resampler | Flamingo、Qwen-VL | 固定数量视觉 Token，适合控制成本 |
| Multi-level Injection | Qwen3-VL DeepStack | 将不同 ViT 层特征注入不同 LLM 层 |

连接器承担两个作用：维度对齐和信息压缩。压缩越强，计算越便宜，但 OCR、小目标和密集文档信息越容易丢失。

### 3.3 语言模型

LLM 接收文本 Embedding 和视觉 Embedding 组成的统一序列：

```text
<vision_start> [visual tokens] <vision_end> [question tokens] [answer tokens]
```

随后继续执行标准的 Next-Token Prediction：

$$
p(y|I,x)=\prod_{t=1}^{T}p(y_t|I,x,y_{<t})
$$

训练损失通常只监督目标文本 Token：

$$
\mathcal{L}_{LM}=-\sum_{t\in\mathcal{Y}}\log p(y_t|I,x,y_{<t})
$$

视觉 Token 不必对应词表 ID；它们可以由视觉连接器直接生成连续 Embedding，再写入 `inputs_embeds`。

## 4. 三种主流融合范式

### 4.1 双塔对齐

CLIP 是典型双塔模型：图像和文本分别编码，在共享空间计算相似度。

```text
image -> image encoder -> image embedding
text  -> text encoder  -> text embedding
                       -> contrastive loss
```

优点是检索效率高、适合零样本分类；缺点是图文在编码过程中缺少细粒度交互，不适合直接完成复杂生成式问答。

### 4.2 深层 Cross-Attention

文本网络在多个层中通过 Cross-Attention 读取视觉特征。它能进行充分融合，但会显著修改语言模型结构，训练和部署复杂度更高。Flamingo 是这一思路的重要代表。

### 4.3 视觉 Token 前缀/交错输入

连接器把视觉信息转换成 LLM Token，然后与文本一起送入 Decoder-only LLM。LLaVA 和 Qwen-VL 系列属于这一大类。

优点包括：

- 复用成熟 LLM；
- 使用统一因果注意力；
- 自然支持多图交错；
- 推理框架与文本 LLM 接近。

局限是视觉 Token 会占用上下文，并让 LLM Self-Attention 成本上升。

## 5. VL 的发展历程

### 5.1 任务专用模型阶段：2015-2018

早期 VL 主要围绕 Image Captioning 和 VQA：CNN 提取图像特征，RNN/LSTM 生成描述或答案。每个任务通常有独立模型和输出头，跨任务迁移能力有限。

这时期确立了“视觉编码器 + 语言解码器”的基本形态，但视觉和语言仍是松耦合的。

### 5.2 跨模态 Transformer 预训练：2019-2020

ViLBERT、LXMERT、UNITER 等模型开始使用 Transformer 联合建模区域特征与文本。常见训练目标包括：

- Masked Language Modeling；
- Masked Region Modeling；
- Image-Text Matching；
- Word-Region Alignment。

视觉输入通常依赖预训练目标检测器给出的 Region Feature。这提高了细粒度对齐能力，但视觉系统受检测器类别和区域质量限制。

### 5.3 大规模图文对比学习：2021

[CLIP](https://arxiv.org/abs/2103.00020) 用大规模图文对和对比学习建立开放语义空间。它的重要性在于：

- 不依赖固定类别标签；
- 能进行零样本分类；
- 为后续 VLM 提供强视觉编码器；
- 证明规模化弱标注图文数据具有强迁移能力。

CLIP 擅长“图文是否匹配”，但本身不是对话模型，也不能进行开放式长文本生成。

### 5.4 冻结大模型与桥接模块：2022-2023

这一阶段形成现代 LVLM 的骨架。

- [Flamingo](https://arxiv.org/abs/2204.14198)：通过 Perceiver Resampler 和门控 Cross-Attention 支持交错图文与 Few-shot。
- [BLIP-2](https://arxiv.org/abs/2301.12597)：用 Q-Former 桥接冻结视觉编码器与冻结 LLM。
- [LLaVA](https://arxiv.org/abs/2304.08485)：用简单 Projector 加视觉指令微调，验证高质量指令数据的价值。
- [Qwen-VL](https://arxiv.org/abs/2308.12966)：加入高分辨率 OCR、图文交错和文本化 Grounding。

研究重点从单纯的“图文对齐”转向“让 LLM 按指令使用视觉证据”。

### 5.5 动态分辨率、视频和 Agent：2024-至今

固定 224/336/448 分辨率会损失文档小字和极端宽高比信息，因此模型开始采用动态分辨率和可变视觉 Token。

- [Qwen2-VL](https://arxiv.org/abs/2409.12191)：Naive Dynamic Resolution、M-RoPE、统一图像视频表示。
- [Qwen2.5-VL](https://arxiv.org/abs/2502.13923)：Window Attention、动态 FPS、绝对时间对齐、文档解析和视觉 Agent。
- [Qwen3-VL](https://arxiv.org/abs/2511.21631)：DeepStack、Interleaved MRoPE、256K 多模态上下文、Thinking 与 MoE 版本。

这一阶段的目标不再只是“看图回答”，而是：

```text
感知 -> 定位 -> 推理 -> 规划 -> 调用工具 -> 根据新视觉状态继续行动
```

## 6. 训练目标如何演进

### 6.1 对比学习

批内图文相似度：

$$
s_{ij}=\frac{v_i^Tt_j}{\tau}
$$

CLIP 同时优化 image-to-text 与 text-to-image 交叉熵。SigLIP 则把批内图文配对改写为逐对 Sigmoid 分类目标，降低对全局 Softmax 和超大 Batch 的依赖。

### 6.2 图文生成

给定图像生成 Caption，或给定图像与问题生成答案。生成目标天然兼容 LLM，但只靠 Caption 容易让模型学到全局概述，而不是细粒度区域对齐。

### 6.3 Image-Text Matching

判断图文是否匹配，常搭配 Hard Negative。这类目标能强化跨模态判别，但最终对话模型通常仍以生成损失为主。

### 6.4 Grounding 与结构化生成

目标框、点或区域可离散成特殊 Token 或坐标文本：

```text
<ref>red car</ref><box>(120,300),(480,720)</box>
```

这样可以复用语言模型输出头，但格式合法性和几何精度取决于数据、坐标表示和解码策略。

### 6.5 偏好优化与强化学习

后训练可使用 SFT、DPO、知识蒸馏或 RL 改善：

- 多步视觉推理；
- 回答有用性与安全性；
- 工具调用；
- GUI/机器人连续决策；
- 幻觉抑制。

## 7. 典型训练流水线

一个稳健的 VLM 通常按阶段训练，而不是一次性联合优化。

### 7.1 阶段 A：视觉编码器预训练

使用分类、图文对比、OCR 或多任务数据，让视觉编码器获得通用视觉表示。

### 7.2 阶段 B：模态对齐

冻结 LLM，有时也冻结视觉编码器，只训练 Connector。目标是先让视觉输出进入 LLM 可用的特征分布，避免随机连接器破坏语言模型。

### 7.3 阶段 C：多模态预训练

解冻更多模块，混合 Caption、OCR、VQA、Grounding、文档、视频和纯文本数据。纯文本数据用于减轻语言能力灾难性遗忘。

### 7.4 阶段 D：视觉指令微调

使用多轮图文对话、结构化抽取、推理和 Agent 轨迹，让模型学会遵循指令。通常只对 Assistant 答案部分计算损失。

### 7.5 阶段 E：偏好对齐与 RL

针对复杂推理、事实性、工具使用和安全进一步优化。

## 8. 数据决定模型会“看”什么

| 数据类型 | 主要能力 |
| --- | --- |
| Image-Caption | 物体、属性和全局语义 |
| Interleaved Image-Text | 多图、网页和 In-context Learning |
| OCR/Document Parsing | 文字、版面、表格、公式 |
| VQA | 按问题选择视觉证据 |
| Grounding/Detection | 语言与区域、点、坐标对齐 |
| Chart/Diagram/STEM | 图表、几何和科学推理 |
| Video Caption/QA | 动作、事件、时间关系 |
| GUI/Agent Trajectory | 屏幕理解、动作预测和闭环操作 |
| Pure Text | 保持语言、知识、数学和代码能力 |

数据的关键不只是数量，还有图文相关性、互补性、信息密度、坐标准确度和回答是否真正依赖图片。

## 9. 动态分辨率与视觉 Token 预算

固定分辨率简单但会拉伸、裁剪或缩小图片。动态分辨率则根据原图尺寸生成不同数量的 Patch：

$$
N_v\propto H'W'
$$

工程中通常用 `min_pixels`、`max_pixels` 或最大视觉 Token 数控制成本。动态分辨率不是“无限保留原图”，而是在细节与算力之间分配预算。

视频还多一个时间维度：

$$
N_{video}\propto T'H'W'
$$

因此需要帧采样、Temporal Patch、动态 FPS、Token Merge 和长上下文注意力共同控制成本。

## 10. VLM 能力与评测

### 10.1 感知类

- 图像描述：NoCaps、COCO Caption；
- 通用 VQA：VQAv2、GQA；
- OCR/文档：TextVQA、DocVQA、OCRBench；
- Grounding：RefCOCO/+/g；
- 视频：Video-MME、MVBench。

### 10.2 推理类

- 综合学科：MMMU；
- 数学视觉推理：MathVista、MathVision；
- 图表：ChartQA；
- 图解与科学：AI2D、ScienceQA。

### 10.3 开放式与可靠性

- MMBench、MMVet 等综合评测；
- HallusionBench、POPE 等幻觉评测；
- GUI Grounding 与 Agent Success Rate。

单一 Benchmark 高分不能证明模型可靠。至少还应做四种对照实验：

1. 遮掉图片，答案是否变化；
2. 替换成错误图片，模型能否拒绝语言先验；
3. 裁掉关键区域，置信度是否下降；
4. 改变分辨率与宽高比，输出是否稳定。

## 11. 主要局限

### 11.1 视觉幻觉

语言模型倾向生成概率上自然的答案，不保证每个陈述都有像素证据。成因包括训练数据偏差、视觉压缩、语言先验过强和目标函数缺少证据约束。

### 11.2 细粒度信息丢失

缩放、Patch 化、Token Merge 和 Connector 压缩都会损失小字、小目标与精确几何信息。

### 11.3 位置与计数不稳定

Self-Attention 擅长内容关联，但精确坐标、集合计数和遮挡关系需要更强的空间监督。

### 11.4 视频成本高

时间、空间和上下文长度共同增长。稀疏采样可能漏掉瞬时事件，密集采样又会造成巨大 Token 成本。

### 11.5 评测污染与捷径

模型可能从文本模式、数据重复或常识先验中答对，而不是真正读取图像。评测必须包含视觉干预和未见分布。

## 12. 从研究到实现的学习顺序

建议按下面顺序阅读和复现：

1. **CLIP**：实现双向对比损失和图文检索。
2. **BLIP-2**：理解 Query Token 和冻结大模型桥接。
3. **LLaVA**：实现视觉 Token 替换、Label Mask 和两阶段训练。
4. **原始 Qwen-VL**：理解 Position-aware Resampler 与文本化 Grounding。
5. **Qwen2-VL**：实现动态分辨率、2D-RoPE、2x2 Patch Merge 和 M-RoPE。
6. **Qwen2.5/3-VL**：研究 Window Attention、长视频、DeepStack、长上下文和 Agent 后训练。

最值得完成的 Mini-VLM 项目是：

```text
ViT/SigLIP
  -> MLP Projector 或 Query Resampler
  -> 小型 Causal LLM
  -> Caption 对齐
  -> VQA 指令微调
  -> Grounding/幻觉评测
```

## 13. 总结

VLM 的核心不是让 LLM 机械地接收一组图片向量，而是让模型在有限 Token 和有限监督下建立三种映射：

```text
像素 <-> 语义
区域/时间 <-> 语言指代
视觉证据 <-> 推理与行动
```

理解 VLM 时，应始终沿着四条线分析：视觉 Token 如何产生、模态如何连接、训练数据教会了什么、输出是否真正依赖视觉证据。

下一篇：[Qwen-VL 四代论文深度解析](./01_qwen_vl_paper_analysis.md)。
