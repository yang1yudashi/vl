# Qwen2-VL（2024）论文精读

> 论文：[Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](../paper/qwen2-vl-2024.pdf)  
> arXiv：[2409.12191](https://arxiv.org/abs/2409.12191)  
> 定位：把 Qwen-VL 从固定分辨率图片模型升级为动态分辨率、原生图片/视频统一模型。

## 1. 为什么需要 Qwen2-VL

原始 Qwen-VL 把所有图片缩放到固定分辨率，再通过 256 Query 压缩成固定视觉 Token。这个方案部署简单，但有三种结构性问题：

1. **固定分辨率破坏信息分配**：小图浪费计算，文档和长图又丢失细节。
2. **固定 Token 数形成瓶颈**：简单图与复杂信息图都只有 256 个视觉槽。
3. **一维位置难以统一图片与视频**：文本是一维，图像是二维，视频是时间加二维空间。

Qwen2-VL 的核心转变是：

> 不再让每张图片适应一个固定网络输入，而是让模型适应图片原有的尺寸和宽高比。

因此计算量从“每张图固定”变为“随视觉信息量动态变化”。

## 2. 整体架构

```text
arbitrary-resolution image / sampled video
    -> ViT with 2D-RoPE
    -> variable-length patch tokens
    -> spatial merge 2 x 2 + MLP
    -> variable-length visual tokens
    -> <vision_start> ... <vision_end>
    -> Qwen2 LLM with M-RoPE
    -> text / box / action
```

模型规模：

| 模型 | Vision Encoder | LLM | 适用场景 |
| --- | ---: | ---: | --- |
| Qwen2-VL-2B | 675M | 约 1.5B | 端侧和低资源 |
| Qwen2-VL-7B | 675M | 约 7.6B | 性价比主力 |
| Qwen2-VL-72B | 675M | 约 72B | 复杂推理和 Agent |

论文有时按总参数量把中间版本描述为约 8B，但开源模型名为 7B。三种规模复用同一 675M ViT，使视觉侧成本不随 LLM 参数量增长。

## 3. Naive Dynamic Resolution

### 3.1 从固定绝对位置到 2D-RoPE

固定 ViT 绝对位置 Embedding 通常只适用于训练时的固定 Patch Grid。输入 Grid 改变时需要插值，极端宽高比下可能产生分布偏移。

Qwen2-VL 去掉原始固定绝对位置表示，在 ViT 中使用 2D-RoPE。每个 Patch 由二维坐标 `(h, w)` 决定旋转位置，而不依赖固定 Grid 大小。

概念上：

$$
q_{h,w}=R_hR_wq,\qquad k_{h,w}=R_hR_wk
$$

这样相对二维位置信息进入注意力内积，ViT 可以处理不同高度和宽度的 Patch 序列。

### 3.2 可变长度视觉序列

输入图片保持宽高比，在像素预算内调整到 Patch Size 可整除的尺寸：

$$
N_{patch}=\frac{H'}{14}\frac{W'}{14}
$$

不同图片会得到不同 `N_patch`。推理时使用 `min_pixels` 与 `max_pixels` 限制最小/最大视觉计算量。

“Naive” 的含义不是随便 Resize，而是避免复杂切片策略：直接把动态尺寸图片转换成一个变长 Patch 序列，并在 Batch 中 Pack。

### 3.3 2 x 2 Spatial Merge

ViT 输出后，把相邻 2 x 2 Patch 合并：

$$
u_{i,j}=[x_{2i,2j};x_{2i+1,2j};x_{2i,2j+1};x_{2i+1,2j+1}]
$$

$$
z_{i,j}=MLP(u_{i,j})
$$

因此进入 LLM 的视觉 Token 数约为：

$$
N_v=\frac{H'}{28}\frac{W'}{28}
$$

这和原始 Qwen-VL 的 Query Resampler 有本质区别：

- Query Resampler：无论输入多复杂，都输出固定 256；
- 2 x 2 Merge：保持二维局部拓扑，输出长度随图片变化。

后者更适合 OCR 和文档，但高分辨率图会增加 LLM 上下文长度。

### 3.4 Token 预算示例

若预处理后的图片为 840 x 560：

$$
840/28=30,\qquad560/28=20
$$

进入 LLM 的视觉 Token 约为：

$$
30\times20=600
$$

因此估算显存时不能只按“图片张数”，必须按每张图片的 Grid 和总视觉 Token。

## 4. M-RoPE：怎样统一文本、图片与视频位置

传统 RoPE 使用单一位置序号：

$$
p=0,1,2,...
$$

Qwen2-VL 将位置拆成三部分：

$$
p=(t,h,w)
$$

### 4.1 文本

文本没有二维空间，设置：

$$
t=h=w=p_{text}
$$

此时等价于普通 1D-RoPE。

### 4.2 图片

同一图片的时间维固定：

$$
t=c,quad h=row,quad w=column
$$

LLM Attention 因此能直接感知视觉 Token 的二维 Grid，而不是只知道它们在序列中的先后次序。

### 4.3 视频

$$
t=frame/group,quad h=row,quad w=column
$$

时间随帧推进，高宽描述帧内空间。文本、图片、视频块之间的位置则从前一模态的最大 Position ID 加一继续编号。

### 4.4 M-RoPE 的另一项收益

图片或视频如果完全使用一维位置，序列位置会迅速增大。M-RoPE 把位置分摊到三个轴，降低单轴最大 Position ID，有助于长度外推。

## 5. 图片与视频的统一表示

Qwen2-VL 不为视频建立独立编码器，而是把视频看成时间维上的图像序列。

关键设计：

- 训练时视频约按 2 FPS 采样；
- 使用时间深度为 2 的 3D Convolution/Temporal Patch；
- 连续两帧形成一个时空 Tube；
- 静态图片复制成两帧，以走同一视觉编码路径；
- 动态调整视频帧分辨率，将单视频视觉 Token 控制在 16384 内。

若原始帧数为 `T`，空间 Patch 数为 `H_p x W_p`，时间合并和 2 x 2 空间合并后大致为：

$$
N_{video}\approx\frac{T}{2}\frac{H_p}{2}\frac{W_p}{2}
$$

这个表达展示了视频成本为什么高：时间、宽度、高度三个维度同时增长。

## 6. 输入输出格式

### 6.1 视觉边界

视觉特征被特殊 Token 包裹：

```text
<vision_start> [variable visual tokens] <vision_end>
```

Chat 阶段继续使用 ChatML：

```text
<im_start>user
<vision_start>...image 1...</vision_end>
<vision_start>...image 2...</vision_end>
What do the two pictures have in common?
<im_end>
<im_start>assistant
...
<im_end>
```

### 6.2 Grounding

Qwen2-VL 继续将 Bounding Box 归一化到 `[0,1000)`，使用对象指代和框边界 Token。这样可以生成开放词汇坐标，也可以把框作为输入条件。

### 6.3 Visual Agent

论文把 UI 操作、机器人控制、游戏、导航统一成序列决策：

```text
observation(image)
 -> reasoning
 -> FUNCTION + ARGS
 -> environment result(image)
 -> next reasoning/action
```

例如点击动作的坐标也归一化到 `[0,1000]`。这使 Grounding 不只是评测能力，而成为 Agent 动作空间的基础。

## 7. 三阶段训练

### 7.1 初始化

- LLM：Qwen2 预训练权重；
- ViT：从 DFN ViT 初始化，但将固定位置 Embedding 替换为 2D-RoPE；
- Vision Merger：跨模态映射模块。

### 7.2 第一阶段：视觉基础对齐

- 约 600B Token；
- 重点训练 ViT；
- 数据包括图文对、OCR 和分类；
- 目标是让视觉编码器适配动态分辨率，并建立基础图文语义。

### 7.3 第二阶段：全参数多模态预训练

- 额外约 800B Token；
- 解冻全部参数；
- 加入交错图文、VQA、视频、知识与纯文本；
- 两个预训练阶段累计约 1.4T Token；
- 只对文本 Token 计算监督 Loss。

这里有一个关键细节：视觉 Token 参与上下文和梯度传播，但不需要目标 Token ID。Loss 仍然是文本 Next-Token Prediction。

### 7.4 第三阶段：指令微调

- 冻结 ViT；
- 使用 ChatML；
- 数据包含图片问答、文档解析、多图比较、视频、流式视频对话与 Agent 交互；
- 重点调整 LLM 如何使用已经学会的视觉表示。

## 8. 训练基础设施为何值得关注

动态视觉长度使分布式训练比文本 LLM 更复杂。论文专门讨论：

- 文本与视觉数据分离存储；
- 视频解码缓存，避免解码成为训练瓶颈；
- DP、TP、PP 三维并行；
- Sequence Parallelism 与 Activation Checkpointing；
- 72B 使用 1F1B Pipeline Parallel；
- ViT 和 LLM 一起做 Tensor Parallel，但小型 Vision Merger 不切分；
- Pipeline 前广播动态序列 Shape。

这说明动态分辨率不仅是模型论文中的算法创新，也改变了 DataLoader、Batch Packing、并行通信和显存规划。

## 9. 实验与消融的关键结论

### 9.1 动态分辨率不是“分辨率越高越好”

Qwen2-VL-7B 的消融：

| 策略 | 平均视觉 Token | InfoVQA | RealWorldQA | OCRBench | MMMU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 固定 64 | 64 | 28.85 | 56.47 | 572 | 53.33 |
| 固定 576 | 576 | 65.72 | 65.88 | 828 | 52.78 |
| 固定 1600 | 1600 | 74.99 | 69.54 | 824 | 52.89 |
| 固定 3136 | 3136 | 77.27 | 70.59 | 786 | 53.44 |
| 动态 | 1924 | 75.89 | 70.07 | 866 | 53.44 |

动态方案以更少平均 Token 达到接近最佳或更好的综合表现。没有一个固定分辨率在所有任务上最优。

特别值得注意：OCRBench 在固定 Token 从 576 增加到 3136 时反而下降。论文认为过度放大小图会偏离训练分布，形成 OOD 输入。

因此动态分辨率的正确理解是“为每个样本选合理预算”，不是“无条件使用最大像素”。

### 9.2 M-RoPE 消融

采用 Qwen2-1.5B + ViT-L 的预训练模型比较 1D-RoPE 与 M-RoPE：

| 指标 | 1D-RoPE | M-RoPE |
| --- | ---: | ---: |
| MathVista | 39.2 | 43.4 |
| MMBench | 58.6 | 60.6 |
| TextVQA | 71.3 | 71.8 |
| PerceptionTest | 46.6 | 47.4 |
| NextQA | 43.9 | 46.0 |
| STAR | 55.5 | 57.9 |

收益在视频任务上更加稳定，符合它显式建模时间/高度/宽度的设计目的。

训练视频最长 16K Token，但借助 M-RoPE，Qwen2-VL-72B 在 Video-MME 上可以外推到约 80K 推理长度。这是位置结构和训练分布共同作用的结果，不意味着任意 80K 视频任务都同样可靠。

### 9.3 模型缩放

随着 LLM 从 2B 到 7B/72B：

- 数学和复杂推理提升明显；
- OCR 等感知任务在小模型上已经较强；
- 说明感知瓶颈更多位于 ViT、分辨率和 OCR 数据，复杂推理更依赖 LLM 规模。

这给部署一个实用结论：文档抽取未必需要最大 LLM；复杂图表推理、数学和 Agent 规划才更受 LLM 参数量影响。

## 10. 相比原始 Qwen-VL 到底改变了什么

| 问题 | Qwen-VL | Qwen2-VL |
| --- | --- | --- |
| 图像尺寸 | 固定 448 | 动态宽高比和像素预算 |
| 视觉长度 | 固定 256 | 随分辨率变化 |
| 连接器 | Query Cross-Attention | 2 x 2 Merge + MLP |
| ViT 位置 | 绝对位置 + Adapter 位置 | 2D-RoPE |
| LLM 位置 | 一维序列 | M-RoPE `(t,h,w)` |
| 视频 | 抽帧式迁移 | 统一时空 Patch |
| LLM 规模 | 7B | 2B/7B/72B |
| Agent | 非重点 | 明确作为序列决策训练 |

核心范式变化可以总结为：

```text
固定视觉瓶颈 -> 按输入信息量分配视觉计算
```

## 11. 局限与后续问题

1. 动态高分辨率仍在 ViT 中使用全局 Attention 时成本高；
2. M-RoPE 的时间仍主要表示帧序号，没有直接表达真实秒数；
3. 2 FPS 对短暂事件可能采样不足；
4. 2 x 2 Merge 是固定局部压缩，不会根据内容选择重要 Patch；
5. 归一化坐标方便统一，但不保留原生像素尺度；
6. 动态序列造成训练负载不均与部署延迟波动；
7. 语言模型仍可能在缺少视觉证据时依赖先验生成。

这些问题直接对应下一代 Qwen2.5-VL 的 Window Attention、动态 FPS、绝对时间 M-RoPE 与原生坐标。

## 12. 复现建议

### 12.1 最小动态分辨率处理器

```python
def visual_token_count(resized_h, resized_w,
                       patch_size=14, merge_size=2):
    unit = patch_size * merge_size
    assert resized_h % unit == 0
    assert resized_w % unit == 0
    return (resized_h // unit) * (resized_w // unit)
```

### 12.2 训练时需要保存的元数据

```text
original_height / original_width
resized_height / resized_width
grid_t / grid_h / grid_w
tokens_per_image
fps / sampled_frame_times
```

缺少这些信息，坐标恢复、M-RoPE Position ID 和多图 Token 替换都可能出错。

### 12.3 最值得做的三个实验

1. 固定 Token 与动态 Token 的性能-延迟曲线；
2. 1D-RoPE、2D-RoPE、M-RoPE 在极端宽高比和视频上的对照；
3. 给同一视频使用不同 FPS，观察事件答案是否稳定。

## 13. 精读结论

Qwen2-VL 的主要贡献不是把 Qwen-VL 做得更大，而是重新定义视觉输入的计算单位：

> 模型不再按“一张图片”分配固定成本，而是按图片产生的有效视觉 Token 分配成本。

2D-RoPE 解决 ViT 的动态空间，M-RoPE 解决 LLM 内文本、图片和视频的位置统一，Temporal Patch 解决视频 Token 爆炸。三者结合，才形成真正的 Any Resolution 图像/视频模型。

上一篇：[Qwen-VL（2023）论文精读](./02_qwen_vl_2023_paper_analysis.md) ｜ 下一篇：[Qwen2.5-VL 论文精读](./04_qwen2_5_vl_2025_paper_analysis.md)
