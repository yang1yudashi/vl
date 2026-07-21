# Qwen2.5-VL（2025）论文精读

> 论文：[Qwen2.5-VL Technical Report](../paper/qwen2.5-vl-2025.pdf)  
> arXiv：[2502.13923](https://arxiv.org/abs/2502.13923)  
> 定位：在 Qwen2-VL 动态分辨率基础上，解决高分辨率计算效率、真实视频时间、文档解析和视觉 Agent 问题。

## 1. 这次升级的研究逻辑

Qwen2-VL 已经支持动态分辨率，但新的瓶颈随之出现：

1. 动态高分辨率产生大量 Patch，全局 ViT Attention 为 $O(N^2)$；
2. 视频位置按帧序号编码，不同 FPS 下同一真实时间不一致；
3. VQA 能力不等于可用的文档解析、坐标定位和 GUI 操作；
4. 大规模预训练之后，还需要高质量后训练才能形成复杂推理和指令遵循。

论文把 Qwen2.5-VL 的贡献归纳为四项：

- ViT 使用 Window Attention 提升高分辨率效率；
- 动态 FPS 把动态分辨率扩展到时间维；
- M-RoPE 时间轴对齐绝对时间；
- 预训练扩展到约 4.1T Token，并强化 SFT 数据治理。

它的目标已经从“支持任意分辨率”转向：

```text
高分辨率可计算
    + 长视频可定位
    + 文档可结构化解析
    + 屏幕可操作
```

## 2. 整体架构

```text
native-resolution image / dynamic-FPS video
    -> redesigned 32-layer ViT
       - patch 14
       - 2D-RoPE
       - mostly window attention
       - RMSNorm + SwiGLU
    -> 2 x 2 spatial merge
    -> 2-layer MLP merger
    -> Qwen2.5 LLM with synchronized M-RoPE
    -> text / JSON / box / point / timestamp / action
```

模型提供 3B、7B、72B 三种规模。三者使用相同视觉编码器，Merger 输出维度分别适配对应 LLM Hidden Size。

## 3. 重新设计的 Vision Transformer

### 3.1 主要配置

| 配置 | 值 |
| --- | ---: |
| Hidden Size | 1280 |
| Layers | 32 |
| Attention Heads | 16 |
| Intermediate Size | 3456 |
| Patch Size | 14 |
| Window Size | 112 x 112 像素 |
| 全局 Attention 层 | 7、15、23、31 |
| Norm | RMSNorm |
| FFN | SwiGLU |

输入高宽被调整为 28 的倍数，因为：

- Patch Size 是 14；
- 后续 2 x 2 Merge；
- 最终一个 LLM 视觉 Token 对应约 28 x 28 输入像素区域。

### 3.2 Window Attention 的计算意义

全局 Attention 的复杂度为：

$$
O(N_v^2d)
$$

如果每个 Window 包含固定 $M$ 个 Token，Window Attention 约为：

$$
O(N_vMd)
$$

在固定 Window 下，它近似随视觉 Token 数线性增长。

Qwen2.5-VL 的 Window Size 为 112 x 112 像素，对 Patch 14 来说是 8 x 8 = 64 个 Patch。大部分层只在 64 Patch 的局部窗口中计算 Attention，四个全局层负责跨窗口信息传播。

这是一种局部-全局交替结构：

```text
局部层：保留文字、边缘、局部布局，控制成本
全局层：交换页面区域、对象与整体语义
```

值得联系原始 Qwen-VL：第一代附录曾尝试 Window Attention，但 448 下速度收益有限、Loss 更差，因此没有采用。Qwen2.5-VL 通过重训 ViT、调整数据和使用周期性全局层，才把它变成正式设计。

### 3.3 为什么使用 RMSNorm 和 SwiGLU

ViT 传统上常用 LayerNorm + GELU；Qwen2.5-VL 改用更接近 Qwen LLM 的 RMSNorm + SwiGLU。

收益不只是算子速度，还包括：

- 视觉与语言主干结构更一致；
- 训练系统更容易复用融合算子；
- 大规模训练中的数值与工程行为更统一。

论文没有证明仅靠这两项就带来多少最终能力，不能把整体提升都归因于组件替换。

## 4. Vision-Language Merger

ViT 输出相邻 2 x 2 Patch 先拼接：

$$
u_{i,j}=[x_{2i,2j};x_{2i+1,2j};x_{2i,2j+1};x_{2i+1,2j+1}]
$$

再经过两层 MLP：

$$
z_{i,j}=W_2\sigma(W_1u_{i,j})
$$

输出维度与对应 LLM Hidden Size 对齐：

| 模型 | Merger 输出/LLM Hidden Size |
| --- | ---: |
| 3B | 2048 |
| 7B | 3584 |
| 72B | 8192 |

这种 Merger 有三个特征：

1. 保持视觉 Token 的 Grid 顺序；
2. 长度仍随原生分辨率变化；
3. 压缩比固定为 4:1，不根据图片内容动态选择区域。

因此它比 Query Resampler 更保真、更适合文档，但不是自适应语义压缩。

## 5. Native Dynamic Resolution

### 5.1 空间维度

图片按原始宽高比动态映射成可变长度 Token。与 Qwen2-VL 相比，一个关键变化是 Grounding 不再主要依赖 `[0,1000]` 归一化坐标，而是输出与送入模型的实际图像尺寸对应的绝对坐标。

```json
{
  "bbox_2d": [x1, y1, x2, y2],
  "label": "target"
}
```

绝对坐标让模型同时学习对象位置和图像尺度，但部署时必须区分三组尺寸：

```text
原图尺寸
-> processor resize 后尺寸
-> 模型输出坐标对应尺寸
```

坐标反变换使用错误尺寸，会产生系统性偏移。

### 5.2 时间维度：动态 FPS

固定 FPS 对所有视频并不合理：

- 静态讲座可低 FPS；
- 快速动作需要高 FPS；
- 长视频若维持高 FPS，Token 会爆炸。

Qwen2.5-VL 训练时动态采样 FPS，让模型看到不同时间密度的数据，并在总帧数和 Token 预算内适配视频时长。

这可视为把二维动态分辨率推广到三维：

$$
visual\ budget=f(T,H,W)
$$

空间复杂度和时间复杂度都需要共享有限 Token 预算。

## 6. 绝对时间对齐的 M-RoPE

### 6.1 Qwen2-VL 的问题

在 Qwen2-VL 中，时间 Position ID 主要随输入帧顺序增加：

```text
frame 0 -> t=0
frame 1 -> t=1
frame 2 -> t=2
```

如果一个视频以 1 FPS 采样、另一个以 4 FPS 采样，相同 `t=4` 分别可能表示 4 秒和 1 秒。模型看到的是帧索引，不是真实时长。

### 6.2 Qwen2.5-VL 的做法

时间轴 ID 与真实时间同步，使 Position ID 间隔编码实际时间间隔。概念上：

$$
t_i=round(timestamp_i\cdot s)
$$

其中 $s$ 是把秒映射到离散 Position ID 的尺度。

这样同一事件即使采用不同 FPS，仍会落在一致的时间坐标系中。

### 6.3 能带来什么

- 理解视频播放速度；
- 回答“第几秒发生了什么”；
- 输出事件开始/结束时间；
- 支持长视频 Dense Caption；
- 降低不同 FPS 带来的时间语义混乱。

### 6.4 仍然存在的问题

绝对时间 ID 在超长视频中会变得很大且稀疏；训练也需要覆盖足够多 FPS 才能学好。这正是 Qwen3-VL 后来改用显式文本时间戳的原因。

## 7. 预训练数据如何构成能力

总预训练规模约 4.1T Token。数据并不是统一混合到底，而是分阶段改变配比。

### 7.1 主要数据类型

| 数据 | 主要能力 |
| --- | --- |
| Image Caption | 通用视觉语义 |
| Interleaved Image-Text | 网页、多图和上下文学习 |
| OCR | 场景文字、多语言识别 |
| Document Parsing | 阅读顺序、表格、公式、版面 |
| Visual Knowledge | 人物、地标、动植物等世界知识 |
| VQA/STEM | 视觉条件推理 |
| Grounding | Box、Point、Counting |
| Video | 描述、问答和时间定位 |
| Agent | 屏幕定位、动作与轨迹推理 |
| Pure Text | 保持 Qwen2.5 语言能力 |

### 7.2 数据工程细节

论文披露了一些能解释能力来源的规模：

- 合成约 1M 图表，覆盖柱状图、关系图、热力图等；
- 处理约 6M 真实表格并过滤低置信、重叠和稀疏表格；
- OCR 扩展到法、德、意、西、葡、阿、俄、日、韩、越等语言；
- Agent 轨迹为每步动作增加“为什么做这个动作”的推理说明；
- 长视频 Caption 对半小时以上视频进行专门构造。

Agent 数据的推理标注尤其重要。只训练 `(screen -> click)` 容易记忆表面位置；加入前后截图、全局任务和动作意图，使模型更容易学习状态变化与规划逻辑。

## 8. 三阶段预训练配方

| 阶段 | Token | 序列长度 | 可训练模块 | 主要数据 |
| --- | ---: | ---: | --- | --- |
| Visual Pre-training | 1.5T | 8192 | ViT | Caption、知识、OCR |
| Multimodal Pre-training | 2T | 8192 | ViT + LLM | 交错图文、VQA、视频、Grounding、Agent、纯文本 |
| Long-context Pre-training | 0.6T | 32768 | ViT + LLM | 长视频、长 Agent、长文档 |

### 8.1 第一阶段

ViT 从头训练，以 DataComp 和内部数据建立视觉初始化。这里所谓“对齐 LLM”并不代表只训练一个 Projector，而是先让视觉编码器获得与语言语义兼容的特征。

### 8.2 第二阶段

全参数联合训练，能力从识别扩展到推理、视频、Agent 和复杂多任务。

### 8.3 第三阶段

序列长度从 8192 提高到 32768，增加长视频、长文档和长 Agent 轨迹，专门学习长距离依赖。

训练时按 LLM 输入长度动态 Packing，使不同 GPU 获得接近的 Token 负载。由于 Window Attention 降低了 ViT 成本，负载平衡重点放在更大的 LLM 上。

## 9. 后训练：SFT + DPO

### 9.1 SFT 数据

约 2M 条：

- 纯文本约 50%；
- 图片/视频多模态约 50%；
- 包含单轮、多轮、单图、多图；
- 覆盖 VQA、Caption、数学、代码、安全、OCR、文档、Grounding、视频和 Agent。

虽然条目数各占一半，多模态样本的视觉 Token 更多，因此实际计算占比显著高于 50%。

### 9.2 两层数据过滤

第一层使用 Qwen2-VL-Instag 将 QA 分成 8 个大类、30 个细类；第二层按领域组合规则过滤和模型评分。

模型评分关注：

- Query 复杂度与相关性；
- Answer 正确性、完整性、清晰度、帮助性；
- Grounded 任务是否真正使用视觉信息；
- 是否存在语言混用、重复和格式问题。

### 9.3 Rejection Sampling

对数学、代码和复杂 VQA 生成多条 CoT，仅保留最终答案与 Ground Truth 一致的样本，再过滤：

- 错误中间视觉解释；
- 代码切换；
- 过长或重复；
- 没有真正引用视觉证据的推理。

论文明确指出：即便最终答案正确，中间 CoT 也可能忽略或误读图像。这是 VLM 推理数据比纯文本 CoT 更难构造的地方。

### 9.4 DPO

SFT 后使用 DPO 做偏好对齐。SFT 与 DPO 均冻结 ViT，只调整语言/跨模态部分：

```text
Pre-training：学习看见和理解
SFT：学习按指令表达与行动
DPO：学习偏好更好的回答
```

## 10. 实验结果说明了什么

### 10.1 通用 VQA

Qwen2.5-VL-72B 代表性结果：

| Benchmark | 结果 |
| --- | ---: |
| MMBench-EN-V1.1 | 88.4 |
| MMStar | 70.8 |
| MME-RealWorld | 63.2 |
| MuirBench 多图 | 70.7 |

3B/7B 版本在感知任务上仍有竞争力，说明新 ViT、分辨率和数据的收益可以跨 LLM 规模迁移。

### 10.2 文档与 OCR

| Benchmark | 72B | 7B | 3B |
| --- | ---: | ---: | ---: |
| TextVQA | 83.5 | 84.9 | 79.3 |
| DocVQA | 96.4 | 95.7 | 93.9 |
| InfoVQA | 87.3 | 82.6 | 77.1 |
| OCRBench | 885 | 864 | 797 |
| OCRBench-v2 EN/ZH | 61.5/63.7 | 56.3/57.2 | 54.3/52.1 |

TextVQA 上 7B 略高于 72B，再次说明感知 Benchmark 不一定随 LLM 参数量单调增长；视觉编码、数据配比、解码和评测噪声都可能主导结果。

### 10.3 Grounding 与 Counting

- ODinW-13：43.1 mAP；
- CountBench：72B 在“先检测再计数”提示下达到 93.6；
- 同时支持 Box Grounding 和 Point Grounding。

Point 能表达按钮、角点或极小目标，而 Box 更适合区域。二者共同构成 GUI Agent 的坐标基础。

### 10.4 视频

论文测试时每个视频最多 768 帧、24576 视频 Token。代表性结果：

| Benchmark | 72B |
| --- | ---: |
| MVBench | 70.4 |
| LVBench | 47.3 |
| EgoSchema | 76.2 |
| MLVU | 74.6 |
| TempCompass | 74.8 |
| Charades-STA mIoU | 50.9 |

Charades-STA 直接评估事件时间区间，50.9 mIoU 是绝对时间 M-RoPE 的关键证据之一。

### 10.5 GUI Agent

| Benchmark | Qwen2-VL-72B | Qwen2.5-VL-72B |
| --- | ---: | ---: |
| ScreenSpot Pro | 1.6 | 43.6 |
| Android Control High EM | 59.1 | 67.36 |
| Android Control Low EM | 59.2 | 93.7 |
| AndroidWorld Success | 6% | 35% |

提升来自精细 Grounding、Agent 轨迹和动作推理的共同作用，不能只归因于 LLM 换成 Qwen2.5。

## 11. 与 Qwen2-VL 的差异

| 维度 | Qwen2-VL | Qwen2.5-VL |
| --- | --- | --- |
| ViT | 动态 ViT 675M | 从头训练 32 层 ViT |
| Attention | 主要全局 | 多数 Window + 4 层全局 |
| ViT FFN/Norm | 常规 ViT | SwiGLU + RMSNorm |
| 视频采样 | 约固定 2 FPS | 动态 FPS |
| 时间位置 | 随帧序号 | 对齐绝对时间 |
| 坐标 | `[0,1000]` 归一化 | 输入尺度绝对坐标 |
| 预训练 | 约 1.4T 报告规模 | 4.1T，含长上下文阶段 |
| 后训练 | 指令微调 | 2M SFT + DPO + Rejection Sampling |
| 应用重点 | 通用理解和初步 Agent | 文档、长视频、Grounding、GUI Agent |

## 12. 局限与批判性阅读

1. Window Attention 虽降低 ViT 成本，但进入 LLM 的视觉 Token 仍可能很多；
2. 2 x 2 Merge 固定压缩，不会按内容重要性选择 Token；
3. 绝对坐标依赖 Processor 尺寸协议，跨框架容易错位；
4. 绝对时间 Position ID 在超长视频中稀疏且数值大；
5. 动态 FPS 仍可能漏掉短时事件；
6. 大量内部数据和过滤模型不可完整复现；
7. Benchmark 提升同时来自架构、数据规模和后训练，论文缺少对每项贡献的完整正交消融；
8. Agent 离线 Grounding 高分不保证长程在线任务成功，OSWorld 仍显示复杂桌面环境很难。

## 13. 复现与实验建议

### 13.1 Window/Global Attention 对照

保持数据和参数相同，比较：

```text
全部 Global
全部 Window
每 4/8 层一个 Global
```

同时测 OCR、全局图表问答、吞吐和峰值显存。局部 OCR 与全局跨区域推理可能呈现不同最优配置。

### 13.2 FPS 稳定性测试

对同一视频用 `0.5/1/2/4 FPS` 输入，检查：

- 内容问答是否稳定；
- 时间戳是否一致；
- 瞬时事件是否被漏采；
- Token 与延迟如何变化。

### 13.3 坐标闭环测试

```text
原图坐标
-> resize
-> 模型坐标
-> inverse resize
-> 原图绘框
```

使用已知合成方框检查误差，避免把预处理 Bug 误判成模型 Grounding 不准。

## 14. 精读结论

Qwen2.5-VL 的主线是把 Qwen2-VL 的“动态视觉输入”变成可大规模训练、可处理真实时间、可执行真实动作的系统：

```text
Window Attention -> 动态高分辨率可计算
Dynamic FPS + synchronized M-RoPE -> 视频时间可理解和定位
Document/Grounding/Agent data -> 感知能力变成可执行能力
SFT + DPO + rejection sampling -> 预训练能力变成稳定交互行为
```

它的能力增长是架构效率、4.1T 数据和后训练共同产生的，不应把结果归结为某一个模块。

上一篇：[Qwen2-VL（2024）论文精读](./03_qwen2_vl_2024_paper_analysis.md) ｜ 下一篇：[Qwen3-VL 论文精读](./05_qwen3_vl_2025_paper_analysis.md)
