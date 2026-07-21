# Qwen-VL（2023）论文精读

> 论文：[Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond](../paper/qwen-vl-2023.pdf)  
> arXiv：[2308.12966](https://arxiv.org/abs/2308.12966)  
> 定位：Qwen-VL 系列第一代，也是理解“视觉编码器 - 连接器 - Decoder-only LLM”范式的理想样本。

## 1. 论文试图解决什么问题

2023 年前后的开源 LVLM 已经能进行基础图像描述和问答，但存在三个明显缺口：

1. **视觉粒度粗**：常用 224 x 224 输入，OCR、小物体、文档和空间定位能力弱。
2. **任务接口割裂**：Caption、VQA、检测、OCR 往往使用不同任务头。
3. **中文与多图能力不足**：主流训练数据偏英文，交错图文和中文 Grounding 较少。

Qwen-VL 的目标不是提出全新的 Transformer，而是构建一个可规模化训练、可对话、可定位、支持中英文的通用视觉语言系统。

论文的核心判断是：只要把视觉信息压缩成 LLM 可消费的 Token，并把任务输出统一为文本序列，就可以最大程度复用 Qwen-7B 的语言知识和生成接口。

## 2. 整体架构

```text
448 x 448 image
    -> OpenCLIP ViT-bigG/14
    -> 32 x 32 = 1024 patch features
    -> position-aware cross-attention adapter
    -> 256 visual tokens
    -> insert between <img> and </img>
    -> Qwen-7B decoder
    -> text / OCR / box coordinates
```

| 模块 | 初始化 | 参数量 | 主要责任 |
| --- | --- | ---: | --- |
| Vision Encoder | OpenCLIP ViT-bigG | 1.9B | 将像素编码成 Patch 特征 |
| VL Adapter | 随机初始化 | 0.08B | 压缩 Token 并映射到 LLM 空间 |
| LLM | Qwen-7B 中间检查点 | 7.7B | 自回归理解、推理与生成 |
| 总计 |  | 9.6B |  |

### 2.1 Vision Encoder 的 Tensor 流

Patch Stride 为 14。第二阶段输入 448 x 448：

$$
H_p=W_p=448/14=32
$$

$$
N_p=H_pW_p=1024
$$

因此视觉编码器输出可表示为：

$$
F_v\in\mathbb{R}^{B\times1024\times d_v}
$$

相比 224 输入的 256 Patch，448 输入把每个方向的采样密度提高两倍、Token 数提高四倍。收益主要出现在小字、表格、图表和目标位置上，代价是 ViT 全局注意力和后续 LLM 的计算量显著增加。

### 2.2 Position-aware VL Adapter

Adapter 是单层 Cross-Attention，不是完整 Q-Former。它包含 256 个可训练 Query：

$$
Q\in\mathbb{R}^{256\times d_a}
$$

视觉特征提供 Key 和 Value：

$$
K=F_vW_K,\quad V=F_vW_V,\quad \hat Q=QW_Q
$$

$$
A=softmax\left(\frac{\hat QK^T}{\sqrt d}\right)
$$

$$
Z_v=AV\in\mathbb{R}^{B\times256\times d_{llm}}
$$

这一步同时完成：

- `1024 -> 256` 的长度压缩；
- `d_v -> d_llm` 的维度映射；
- 基于内容的区域聚合。

论文还把二维绝对位置编码加入 Cross-Attention 的 Query/Key，使注意力不仅知道“某个 Patch 是什么”，还保留“它位于哪里”的信号。

工程上可以将 256 个 Query 理解为 256 个视觉信息槽。每个槽并不固定对应某个物体，而是通过注意力从全图自适应聚合信息。

### 2.3 为什么是 256 个 Query

附录比较了 64、144、256、400 个 Query：

- Query 较少时，训练初期 Loss 更低，因为需要处理的视觉序列更短；
- 收敛后，过少 Query 会丢失信息；
- Query 过多会增加优化难度和 LLM 计算成本；
- 第二阶段输入有 1024 Patch，因此最终选取 256，压缩比为 4:1。

这个消融说明 Query 数不是越多越好。它是信息容量、优化难度和推理成本之间的折中。

## 3. 图像如何进入 Qwen-7B

图像被表示成一段连续 Embedding：

```text
text tokens
<img>
z_1, z_2, ..., z_256
</img>
text tokens
```

其中 `<img>`、`</img>` 是词表中的特殊 Token；中间的 `z_i` 不是 Token ID，而是 Adapter 输出的连续向量。

简化实现如下：

```python
vision_features = vision_encoder(pixel_values)
visual_embeds = vl_adapter(vision_features)

text_embeds = llm.get_input_embeddings()(input_ids)
text_embeds[image_slots] = visual_embeds

logits = llm(
    inputs_embeds=text_embeds,
    attention_mask=attention_mask,
).logits
```

这种做法带来三个性质：

1. 视觉和文本在 LLM 第一层开始就通过 Self-Attention 交互；
2. 多张图可以自然地在文本中交错出现；
3. 无需修改每层 LLM 结构，部署比 Flamingo 式跨层 Cross-Attention 简单。

## 4. Bounding Box 为什么可以当文本生成

Qwen-VL 把坐标归一化到 `[0, 1000)`：

$$
x_n=\left\lfloor1000x/W\right\rfloor,\qquad
y_n=\left\lfloor1000y/H\right\rfloor
$$

输出形式类似：

```text
<ref>击掌的位置</ref><box>(536,509),(588,602)</box>
```

对应含义：

- `<ref>...</ref>`：语言指代对象；
- `<box>...</box>`：对象区域；
- 坐标数字由普通文本 Token 表达；
- 不增加检测 Head 或独立坐标词表。

因此多个任务被统一成同一个条件语言模型目标：

$$
\mathcal L=-\sum_{t\in answer}\log p(y_t|I,x,y_{<t})
$$

### 4.1 这种统一的收益

- 开放词汇定位：对象名称不受固定检测类别限制；
- 对话中可以一边解释一边给坐标；
- Caption、OCR、VQA、Grounding 共享训练和解码接口；
- 能使用 LLM 的 In-context Learning。

### 4.2 这种统一的代价

- 数字或分隔符错误会让整个框失效；
- 自回归生成不适合密集、低延迟检测；
- 语言概率不直接优化 IoU；
- 归一化量化会带来有限坐标误差；
- 需要额外的格式校验与坐标反变换。

## 5. 三阶段训练如何逐步建立能力

### 5.1 阶段一：大规模图文对齐

数据从约 5B 原始图文对清洗至 1.4B：

- 英文 77.3%；
- 中文 22.7%；
- 来源包括 LAION、DataComp、COYO、CC3M/12M、SBU、COCO 与内部数据。

训练状态：

| 模块 | 是否训练 |
| --- | --- |
| Vision Encoder | 是 |
| VL Adapter | 是 |
| Qwen-7B | 冻结 |

关键超参数：

| 项目 | 值 |
| --- | ---: |
| 图像分辨率 | 224 x 224 |
| ViT 序列长度 | 256 |
| LLM 序列长度 | 512 |
| Global Batch | 30,720 |
| Peak LR | 2e-4 |
| 训练步数 | 50K |
| Warmup | 500 |
| 精度 | bfloat16 |

大 Batch 和海量弱标注数据用于先建立广泛概念对齐。冻结 LLM 避免随机 Adapter 在早期产生的噪声破坏语言能力。

### 5.2 阶段二：多任务预训练

分辨率提升到 448，解冻全模型。七类样本合计约 76.8M：

| 任务 | 样本量 | 学习目标 |
| --- | ---: | --- |
| Caption | 19.7M | 图像到自然语言 |
| VQA | 3.6M | 问题条件下选择视觉证据 |
| Grounding | 3.5M | 名词/短语与区域对齐 |
| Ref Grounding | 8.7M | 描述生成坐标 |
| Grounded Caption | 8.7M | 坐标区域生成描述 |
| OCR | 24.8M | 中英文文字与文档读取 |
| Pure-text AR | 7.8M | 保持 LLM 语言能力 |

关键超参数：

| 项目 | 值 |
| --- | ---: |
| 图像分辨率 | 448 x 448 |
| ViT 序列长度 | 1024 |
| LLM 序列长度 | 2048 |
| Global Batch | 4096 |
| Peak LR | 5e-5 |
| 训练步数 | 19K |
| Warmup | 400 |

这里真正决定模型能力边界的是数据混合。OCR 占比较高，解释了模型在 TextVQA、DocVQA、ChartQA 等任务上的优势；双向 Grounding 任务则让语言与区域可以互相映射。

### 5.3 阶段三：Supervised Fine-tuning

使用约 350K 多模态与纯文本指令数据：

- 冻结 Vision Encoder；
- 训练 Adapter 和 Qwen-7B；
- 图像分辨率保持 448；
- Peak LR 为 1e-5；
- 训练 8K 步，Warmup 3K；
- Global Batch 为 128。

论文只监督 Assistant 答案与相关特殊 Token，不监督用户问题和角色名称。这一点对应现代 Chat SFT 中常见的 Label Mask。

## 6. 实验结果应该怎样读

### 6.1 通用 VQA 与 Caption

论文报告的 Qwen-VL 代表性结果：

| 任务 | Qwen-VL |
| --- | ---: |
| Flickr30K zero-shot CIDEr | 85.8 |
| VQAv2 | 79.5 |
| OKVQA | 58.6 |
| GQA | 59.3 |
| ScienceQA-Img zero-shot | 67.1 |
| VizWiz zero-shot | 35.2 |

这些结果说明大规模图文预训练和 LLM 知识都有效，但不能简单理解为“视觉推理已经解决”：OKVQA、ScienceQA 还会大量依赖语言知识。

### 6.2 OCR 与文档

| 任务 | Qwen-VL |
| --- | ---: |
| TextVQA | 63.8 |
| DocVQA | 65.1 |
| ChartQA | 65.7 |
| AI2D | 62.3 |
| OCR-VQA | 75.7 |

高分辨率和 24.8M OCR 数据是主要因素。这里体现了一个重要规律：VLM 能力常常更受训练数据类型和输入分辨率影响，而不是只受 LLM 参数量影响。

### 6.3 Grounding

Qwen-VL 在 RefCOCO/+/g 和 GRIT 上表现强，说明生成式坐标协议确实可行。但评价以单目标 Referring Expression 为主，不能外推为通用密集检测性能。

### 6.4 Qwen-VL 与 Qwen-VL-Chat

Chat 版本并不在所有基础 Benchmark 上都更高。SFT 优化的是交互、指令遵循和回答风格，可能轻微损伤 Caption 或 VQA 的任务特定分布。

这说明 Base 与 Chat 的目标不同：

```text
Base：最大化预训练任务能力
Chat：最大化用户指令下的可用性
```

## 7. 两个容易忽视的附录结论

### 7.1 Window Attention 当时没有被采用

论文比较了 Global Attention 与 Window Attention：

| 分辨率与注意力 | 训练速度 |
| --- | ---: |
| 448 Global | 10 s/iter |
| 448 Window | 9 s/iter |
| 896 Global | 60 s/iter |
| 896 Window | 25 s/iter |

虽然 Window Attention 在 896 下明显加速，但当时实验中收敛 Loss 更高，448 下速度收益又不大，因此最终仍使用 Global Attention。

这为后续 Qwen2.5-VL 的设计埋下伏笔：当数据、架构和训练方案成熟后，Window Attention 才成为原生高分辨率的正式方案。

### 7.2 纯文本数据确实是能力保护机制

论文在多任务预训练和 SFT 中都混入纯文本数据，并报告 MMLU、CMMLU、C-Eval，说明多模态训练没有明显牺牲文本能力。

现代 VLM 中“视觉能力增强但语言能力下降”仍是核心问题，原始 Qwen-VL 已经通过数据混合显式处理它。

## 8. 与 BLIP-2、LLaVA、Flamingo 的区别

| 模型 | 连接方式 | 对 LLM 的改动 | 视觉 Token |
| --- | --- | --- | --- |
| BLIP-2 | 多层 Q-Former | 较少 | 少量 Query Token |
| LLaVA | Linear/MLP | 很少 | 通常保留 Patch Grid |
| Flamingo | Resampler + 每层 Cross-Attention | 较多 | 固定长度媒体 Token |
| Qwen-VL | 单层位置感知 Cross-Attention | 很少 | 固定 256 |

Qwen-VL 位于 LLaVA 的简单 Projector 和 BLIP-2 的复杂 Q-Former 之间：通过单层 Query Resampler 获得可控长度，同时不深度修改 LLM。

## 9. 论文的真实贡献与不足

### 9.1 真正贡献

1. 给出了可规模化的中英文 LVLM 训练配方；
2. 将 OCR 和 Grounding 纳入通用对话模型；
3. 通过 256 Query 兼顾高分辨率与 LLM 成本；
4. 用统一语言接口处理文本、区域和多图；
5. 清楚展示冻结、全参数、再冻结视觉编码器的阶段性训练。

### 9.2 不足

1. 固定 448 和固定 256 Token 无法按图片复杂度分配计算；
2. 单层压缩可能丢失高密度文档信息；
3. 位置感知主要发生在 Adapter，LLM 内仍缺少原生二维/时间位置；
4. 评测以静态图像为主，视频只是抽帧迁移；
5. 缺少针对视觉幻觉、证据忠实度的强评测；
6. 坐标生成缺乏专用几何损失。

## 10. 复现时最值得做的实验

### 10.1 实验 A：Query 数量

设置 `64/144/256/400`，同时记录：

- Caption/VQA/OCR 得分；
- 每步训练时间；
- LLM KV Cache；
- Attention Map 覆盖区域；
- 遮挡关键区域后的性能变化。

### 10.2 实验 B：连接器对比

保持 Vision Encoder、LLM 和数据不变，比较 Linear、2-layer MLP、Query Resampler。这样才能判断收益来自连接器还是数据。

### 10.3 实验 C：视觉依赖

分别输入正确图、错误图、空白图、裁掉关键目标的图。如果输出基本不变，模型实际上在使用语言先验。

### 10.4 实验 D：坐标协议

比较归一化数字字符串、离散 Location Token、独立 Box Head，并报告格式合法率、IoU、生成长度和延迟。

## 11. 精读结论

原始 Qwen-VL 最重要的意义，是把一个现代通用 VLM 拆成了清楚的四件事：

```text
高质量视觉特征
    + 可控长度的跨模态连接器
    + 统一自回归接口
    + 分阶段、多任务、多语言训练
```

它的架构并不复杂，能力主要来自规模化数据、合适的视觉带宽和任务统一。后续 Qwen2-VL 的动态分辨率、Qwen2.5-VL 的 Window Attention、Qwen3-VL 的 DeepStack，都是在修复这代模型“固定视觉带宽、位置表达不足、只在输入层注入视觉”的局限。

上一篇：[Vision-Language 总览](./00_vision_language_models_intro.md) ｜ 下一篇：[Qwen2-VL 论文精读](./03_qwen2_vl_2024_paper_analysis.md)
