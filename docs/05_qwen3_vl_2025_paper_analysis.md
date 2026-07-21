# Qwen3-VL（2025）论文精读

> 论文：[Qwen3-VL Technical Report](../paper/qwen3-vl-2025.pdf)  
> arXiv：[2511.21631](https://arxiv.org/abs/2511.21631)  
> 定位：从“高性能视觉语言模型”进一步发展为支持多层视觉融合、256K 多模态上下文、Thinking、MoE 和工具闭环的多模态基础模型。

## 1. Qwen3-VL 想解决什么

Qwen2.5-VL 已具备强 OCR、文档、长视频与 Agent 能力，但仍有四个模型层面的瓶颈：

1. **视觉只在输入层注入一次**：LLM 后续深层可能逐渐稀释局部视觉信息；
2. **M-RoPE 频率分配不均**：连续切分 `t/h/w` 通道会让不同轴获得不同频率范围；
3. **绝对时间 Position ID 过大、稀疏**：长视频的时间位置难学且数据构造成本高；
4. **多模态能力与文本能力竞争**：长视觉样本、短文本样本对 Loss 的贡献不平衡。

应用层面的目标也提升了：

- 数百页文档与长视频的检索和跨页推理；
- 视觉数学、代码和 STEM 推理；
- 2D/3D Grounding、空间关系和 Embodied Planning；
- GUI Agent、搜索和 Thinking with Images；
- 在加入视觉训练后仍保持甚至提升纯文本能力。

## 2. 模型家族

| 类型 | 模型 |
| --- | --- |
| Dense | 2B、4B、8B、32B |
| MoE | 30B-A3B、235B-A22B |
| 输出模式 | Instruct/Non-thinking、Thinking |

MoE 名称中的 `A3B/A22B` 表示每个 Token 大约激活 3B/22B 参数，总参数仍为 30B/235B。它允许模型容量扩大，而单 Token 计算远低于总参数全部激活。

Thinking 与 Non-thinking 不是简单调高 `max_tokens`：论文在后训练中分别构造普通回答和显式 CoT 数据，并为复杂推理投入更多训练。

## 3. 总体架构

```text
dynamic native-resolution image/video
    -> Qwen3-ViT based on SigLIP-2 architecture
    -> multi-level ViT features
       ├─ final feature -> 2 x 2 MLP merger -> LLM input visual tokens
       └─ intermediate features -> DeepStack mergers
                                 -> residual injection into early LLM layers
    -> Qwen3 Dense/MoE LLM
       - Interleaved M-RoPE
       - explicit text timestamps for video
    -> text / normalized box / point / 3D box / code / action
```

主干仍然是 Vision Encoder + Merger + LLM，但 DeepStack 让“连接器”从一个输入投影扩展为跨层视觉注入系统。

## 4. 视觉编码器：Qwen3-ViT

### 4.1 初始化与规模

论文使用 SigLIP-2 架构和官方预训练权重继续训练：

- 默认使用 SigLIP2-SO-400M；
- 2B/4B 小模型使用约 300M 的 SigLIP2-Large；
- 动态分辨率继续训练；
- 使用 2D-RoPE；
- 根据输入尺寸插值绝对位置 Embedding。

论文在消融中把经过继续训练和数据增强后的视觉编码器称为 Qwen3-ViT。它不是完全抛弃 SigLIP-2，而是以 SigLIP-2 为初始化和架构基础进行强化。

### 4.2 为什么同时使用 2D-RoPE 与绝对位置插值

两者表达的信息并不完全相同：

- 2D-RoPE 直接影响 Attention 中 Query/Key 的相对相位；
- 插值绝对位置给每个 Patch 加入全局位置先验。

结合使用可以同时保留动态 Grid 适应性和绝对布局信息，但也使位置系统更复杂，需要严格保持 Processor Grid 与 Position ID 一致。

### 4.3 视觉编码器消融

论文比较 Qwen3-ViT 与原始 SigLIP-2。在相同约 1.7B Qwen3 LLM、1.5T Token VLM 训练下，代表性指标：

| 指标 | SigLIP-2 | Qwen3-ViT |
| --- | ---: | ---: |
| Omni 视觉知识 | 36.9 | 45.5 |
| OCRBench | 77.2 | 78.7 |
| AI2D | 74.1 | 76.2 |
| RealWorldQA | 58.7 | 66.1 |
| InfoVQA | 65.3 | 67.0 |

标准 ImageNet 类指标变化较小，内部 Omni 和 VLM 下游提升更明显。这说明面向 VLM 的视觉编码器不能只用 ImageNet 分类准确率评价，它还需要 OCR、知识、布局和开放世界能力。

## 5. MLP Merger 与视觉 Token

Qwen3-VL 延续 Qwen2.5-VL 的 2 x 2 Merge：

$$
z_{i,j}=MLP([x_{2i,2j};x_{2i+1,2j};x_{2i,2j+1};x_{2i+1,2j+1}])
$$

最终视觉序列长度仍随输入分辨率变化：

$$
N_v=\frac{H'}{28}\frac{W'}{28}
$$

Merger 负责：

- 视觉长度压缩 4 倍；
- 视觉 Hidden Size 到 LLM Hidden Size 的映射；
- 为最终层视觉特征与 DeepStack 中间特征提供多个专用投影。

## 6. DeepStack：为什么要跨层注入视觉

### 6.1 单次输入注入的问题

普通 VLM 仅使用 ViT 最后一层：

$$
H_0=[E_{text};M(F_{ViT}^{last})]
$$

ViT 最后一层更偏高级语义，但低层边缘、纹理、小文字和局部结构可能已经被抽象或丢失。视觉 Token 再经过很多 LLM 层后，也可能被强语言先验覆盖。

### 6.2 Qwen3-VL 的做法

从 ViT 三个不同层级取特征：

$$
F^{low},F^{mid},F^{high}
$$

经各自 Merger 映射后，直接加到 LLM 前三个对应层的视觉位置 Hidden State：

$$
H_l[V]\leftarrow H_l[V]+M_l(F^{k_l})
$$

不是把更多视觉 Token 拼到输入，因此不增加上下文长度。

### 6.3 它与传统 Cross-Attention 的区别

- Flamingo：LLM 层通过 Cross-Attention 主动读取独立视觉存储；
- DeepStack：视觉特征先投影，再以 Residual Add 注入对应视觉 Token Hidden State；
- 输入序列长度不变，但 LLM 层获得多级视觉刷新。

### 6.4 消融结果

使用内部 15B-A2B LLM、预训练 200B Token，不做后训练：

| 方法 | 平均 | OCRBench | InfoVQA | ChartQA | DocVQA | MMMU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 74.7 | 81.0 | 71.9 | 81.5 | 89.5 | 52.9 |
| DeepStack | 76.0 | 83.6 | 74.2 | 83.3 | 91.1 | 54.1 |

TextVQA 从 80.6 轻微变为 80.5，并非所有任务都提升；总体收益主要出现在细粒度视觉和文档任务，符合设计目的。

### 6.5 代价

- 需要保留多个 ViT 中间层特征；
- 增加多个 Merger 计算与显存；
- LLM 层必须知道视觉 Token 在序列中的位置；
- 多图片与动态长度下的索引实现更复杂；
- 对推理框架的标准模型兼容性提出更高要求。

## 7. Interleaved M-RoPE

### 7.1 原始 M-RoPE 的频谱问题

Qwen2/2.5-VL 把 Head Dimension 连续切成三段：

```text
[ t t t t ... | h h h h ... | w w w w ... ]
```

RoPE 不同通道使用从高频到低频的一组频率。如果 `t/h/w` 各占连续区段，它们得到的频率范围不同：某个轴可能主要获得高频，另一个轴主要获得低频。

这会造成空间/时间轴表达能力不均，尤其影响长视频时间位置。

### 7.2 交错分配

Qwen3-VL 将三个轴交错放入 Head Dimension：

```text
[ t h w t h w t h w ... ]
```

于是每个轴都同时覆盖高频和低频：

- 高频适合局部位置差异；
- 低频适合长距离关系；
- 时间、高度、宽度获得更均衡频谱。

它改变的是 RoPE 频率与坐标轴的映射方式，而不是增加新的 Position Embedding 参数。

## 8. 视频时间：从 Position ID 回到文本

### 8.1 为什么放弃 Qwen2.5 的绝对时间 M-RoPE

Qwen2.5-VL 把绝对时间编码到 `t` Position ID，有两个问题：

1. 长视频产生很大的稀疏时间 ID；
2. 为了学会连续时间，需要构造覆盖大量 FPS 的训练数据。

### 8.2 显式时间戳

Qwen3-VL 在每个视频时间块前插入文本：

```text
<3.0 seconds> [frame-group visual tokens]
<00:01:25> [frame-group visual tokens]
```

训练同时使用秒数和 `HH:MM:SS` 格式。

优点：

- 时间语义显式且人类可读；
- LLM 已具备数字和时间文本能力；
- 不需要超大时间 Position ID；
- 模型可以直接复制或计算时间戳；
- 适合 Temporal Grounding 与 Dense Caption。

代价：

- 增加少量文本 Token；
- 时间精度受采样和字符串量化影响；
- 仍需要把帧组与正确时间戳严格对齐。

这一变化很有启发：更“数学化”的位置编码不一定永远优于显式语言接口。只要 LLM 强大且接口清楚，文本时间戳可能更简单稳健。

## 9. 坐标为何重新归一化

Qwen2.5-VL 使用与输入尺寸对应的绝对坐标；Qwen3-VL 又采用 `[0,1000]` 归一化坐标。

论文动机：

- 提高不同分辨率和宽高比下的鲁棒性；
- 简化后处理；
- 让同一坐标协议适用于图片、GUI 和多种数据来源。

两种方式的权衡：

| 坐标 | 优点 | 缺点 |
| --- | --- | --- |
| 绝对像素 | 保留输入尺度，表达直观 | 强依赖 Resize 协议和分辨率分布 |
| `[0,1000]` | 跨分辨率统一，易融合数据 | 有量化误差，仍需反变换 |

版本回退说明这不是单向技术演进，而是数据统一和部署稳定性优先级发生变化。

## 10. 四阶段预训练

| 阶段 | 可训练模块 | Token 预算 | 长度 | 目标 |
| --- | --- | ---: | ---: | --- |
| S0 | 仅 Merger | 67B | 8192 | VL Alignment |
| S1 | 全参数 | 约 1T | 8192 | 通用多模态预训练 |
| S2 | 全参数 | 约 1T | 32768 | 长上下文预训练 |
| S3 | 全参数 | 100B | 262144 | 超长文档和视频适配 |

### 10.1 S0：只训练 Merger

Vision Encoder 与 LLM 都冻结，仅让随机 Merger 学会把两种空间接起来。数据包括高质量 Caption、视觉知识和 OCR。

相比 Qwen2.5-VL 第一阶段直接训练 ViT，这里更强调先保护两侧强预训练模型，再建立稳定桥梁。

### 10.2 S1：全参数 8K

加入交错图文、Grounding、VQA、STEM、少量视频和纯文本。此阶段建立通用能力。

### 10.3 S2：全参数 32K

增加文本长上下文比例，并显著加入视频和 Agent 指令轨迹。目标不只是延长窗口，还要让训练样本真正需要长程依赖。

### 10.4 S3：256K 适配

使用 100B 专门长样本，聚焦长视频与长文档。只有改变 RoPE 最大长度而没有长样本训练，模型通常无法可靠利用超长上下文。

## 11. 平方根重加权 Loss

长多模态样本可能包含数万视觉 Token，却只有有限监督文本；短纯文本样本的长度分布又完全不同。按样本平均会让每个样本权重相同，按 Token 平均则可能让长文本样本占据过多梯度。

论文从 Per-sample Loss 改为 Square-root-normalized Per-token Loss。核心思想是用长度的平方根作为中间尺度：

```text
完全按样本平均：长短样本贡献接近
完全按 Token 平均：长样本贡献近似随长度线性增加
平方根归一化：贡献随长度次线性增加
```

这样既不忽略长样本，也避免长多模态序列完全主导 Batch。论文没有在正文给出完整公式和独立消融，因此实现时应以官方训练代码为准，不能仅凭描述猜测所有归一化细节。

## 12. 数据体系的扩展

### 12.1 Caption 与交错图文

- 使用专门微调的 Qwen2.5-VL-32B 重写 Caption；
- Caption 不只写物体名称，还描述属性、空间布局和上下文；
- 根据重写后的文本语义去重，尽量保留视觉多样性；
- 对视觉 Embedding 稀疏区域做有针对性的长尾补充；
- 网页数据过滤广告、促销和低价值内容；
- 多页书籍合并成最高 256K 的自然顺序交错序列。

### 12.2 OCR 与文档

- 约 30M 内部真实 OCR 样本；
- 在 Qwen2.5-VL 的语言基础上增加约 29 种语言；
- 约 30M 合成多语言 OCR；
- 约 3M Common Crawl PDF，覆盖 10 类文档；
- 约 4M 内部文档；
- 输出 QwenVL-HTML 与 QwenVL-Markdown 两种格式；
- 构造跨页、多图表、多区域的 Long-document VQA。

### 12.3 Grounding、Counting 与 3D

- Box 与 Point 两种 Grounding；
- Direct/Box/Point 三种 Counting；
- 空间关系、Affordance 和 Action-conditioned Query；
- 单目图像到 9-DoF 3D Box 的结构化输出；
- 数据结合公开检测集、Grounding DINO、Qwen2.5-VL 伪标和过滤。

### 12.4 多模态代码

包括：

- Screenshot to HTML/CSS；
- Image to SVG；
- 流程图到代码；
- 公式到 LaTeX；
- 带图片的编程问答。

这让视觉理解与可执行表示建立联系，是“多模态代码智能”而不只是普通代码补全。

### 12.5 Agent 与搜索

数据覆盖 GUI、游戏、Embodied Agent 和搜索轨迹。对于长尾实体，模型学习判断自己不知道，再调用图片搜索或文本搜索，而不是直接幻觉回答。

## 13. 后训练体系

后训练分为三阶段：SFT、Strong-to-Weak Distillation、RL。

### 13.1 SFT

约 1.2M 样本：

- 约三分之一纯文本；
- 约三分之二图片/视频；
- 中文、英文和多语言；
- 单图、多图、交错图文、工具增强任务。

先训练 32K 一个 Epoch，再训练 256K 第二个 Epoch，并在第二阶段混入 32K 样本，避免模型只适应超长数据。

Thinking 版本使用 Long-CoT Cold Start 数据，VL 与纯文本约 1:1。一个关键过滤规则是：如果文本模型不看图也能答对视觉数学题，就剔除该样本，确保问题真正需要视觉。

### 13.2 Strong-to-Weak Distillation

用于小模型：

- Off-policy：使用强教师生成答案进行 Response Distillation；
- On-policy：学生自己生成序列，再让学生 Logits 对齐教师 Logits，最小化 KL。

值得注意：论文说明蒸馏使用纯文本数据微调 LLM Backbone，却能同时提升文本和多模态推理。这表明 VLM 的高级推理仍大量复用 LLM 核心能力。

### 13.3 Reasoning RL

任务包括数学、代码、逻辑、Grounding 和视觉 Puzzle，奖励尽量使用规则或代码执行器验证。

- 约 30K RL Query；
- 先让强模型每题采样 16 个回答；
- 全错问题被剔除，避免难度过高；
- 正式训练时再采样 16 个回答；
- Pass Rate > 90% 的简单问题被过滤；
- 使用 SAPO 策略梯度算法；
- 对输出语言与输入语言不一致施加惩罚。

### 13.4 General RL

覆盖 VQA、Caption、OCR、文档、Grounding、时钟识别和指令遵循：

- Rule Reward：格式、精确答案、可验证约束；
- Model Reward：由 Qwen2.5-VL-72B-Instruct 或 Qwen3 Judge 评价开放答案；
- 定向加入反直觉计数、复杂时钟等任务，纠正 SFT 中形成的错误先验；
- 专门采集语言混用、重复和格式错误 Prompt，进行高频定向惩罚。

## 14. Thinking with Images

这里不是让模型在文字 CoT 中“想象图片”，而是让模型在推理过程中调用视觉工具，拿到新的图像反馈再继续。

### 14.1 两阶段数据构造

1. 用约 10K Grounding 样本训练 Qwen2.5-VL-32B 学会：`think -> act -> feedback -> answer`，再做多轮工具 RL；
2. 用该视觉 Agent 蒸馏约 120K 更丰富的多轮交互，再训练 Qwen3-VL。

### 14.2 三种奖励

- Answer Accuracy：最终答案是否正确；
- Multi-turn Reasoning：是否正确理解工具反馈并继续推理；
- Tool-calling Reward：工具调用次数是否符合任务复杂度。

论文观察到，如果只奖励最终答案和推理质量，模型会倾向只调用一次工具以投机。因此额外奖励适当调用次数。这是典型 Reward Hacking 案例：奖励设计必须覆盖“过程是否足够探索”。

## 15. 实验如何解读

### 15.1 通用能力

论文报告：

- 235B-A22B-Thinking 在 MMStar 达到 78.7；
- 235B-A22B-Instruct 在 MMBench EN/CN 为 89.3/88.9，RealWorldQA 为 79.2；
- 32B-Thinking 在 MMBench EN/CN 为 89.5/89.5，RealWorldQA 为 79.4。

Thinking 并非每项都更高，例如部分感知任务 Instruct 可以持平或更好。复杂推理才是额外思考 Token 的主要价值。

### 15.2 DeepStack 消融

前文表格显示平均提升 1.3，InfoVQA、DocVQA、OCRBench 提升清晰，说明多层视觉特征更有利于细粒度任务。

### 15.3 长上下文 Needle 测试

论文构造视频 Needle-in-a-Haystack：在长视频不同位置插入关键帧，再要求定位并回答。

- 1 FPS；
- 动态调整帧分辨率以保持 Token 预算；
- 30 分钟/256K 内报告 100%；
- 通过 YaRN 外推到约 1M Token/2 小时，报告 99.5%。

这证明模型在合成检索式测试中有很强长程定位能力，但不能直接等同于两小时真实视频的复杂叙事推理。Needle 测试主要评估“能否找到关键证据”，而不是跨全视频整合因果关系。

## 16. 与 Qwen2.5-VL 的关键差异

| 维度 | Qwen2.5-VL | Qwen3-VL |
| --- | --- | --- |
| Vision Encoder | 从头训练 ViT | SigLIP-2 初始化的 Qwen3-ViT |
| 视觉注入 | 输入层最终特征 | 输入层 + DeepStack 跨层特征 |
| M-RoPE | `t/h/w` 连续分段 | `t/h/w` 频率交错 |
| 视频时间 | 绝对时间 Position ID | 显式文本时间戳 |
| 坐标 | 绝对坐标 | `[0,1000]` 归一化 |
| 上下文 | 32K 重点 | 原生 256K，YaRN 外推 |
| 模型结构 | Dense 3B/7B/72B | Dense + MoE |
| 回答模式 | Instruct | Instruct + Thinking |
| 后训练 | SFT + DPO | SFT + 蒸馏 + Reasoning/General RL |
| 视觉工具 | GUI Agent 为主 | Thinking with Images 闭环 |

## 17. 局限与批判性阅读

1. DeepStack 增加推理实现与中间特征显存复杂度；
2. 256K 上下文不代表所有信息都能同等可靠利用；
3. 1M Token 结果依赖 YaRN 且主要是 Needle 测试；
4. 显式时间戳简单，但占用 Token，精度仍受帧采样限制；
5. 大量数据由上一代 Qwen 模型、检测器和内部流水线伪标，错误可能被继承；
6. Judge Model Reward 可能把 Judge 偏好传给 Policy；
7. Tool-call 次数奖励若设计不当，也可能鼓励无意义的多次调用；
8. 复杂升级同时发生，除 Vision Encoder 和 DeepStack 外，许多组件缺少独立定量消融；
9. 纯文本能力提升可能主要来自 Qwen3 Backbone、蒸馏和数据，而不是视觉架构本身。

## 18. 最值得复现的实验

### 18.1 DeepStack 层选择

比较：

```text
仅最后一层
低层 + 最后一层
低/中/高三层
不同 LLM 注入层
```

分别测 OCR、纹理、小目标、Caption、MMMU 和推理显存。

### 18.2 M-RoPE 频率可视化

画出连续切分和交错切分时 `t/h/w` 获得的 RoPE 波长分布，测试极端长视频和极端宽高比。

### 18.3 时间表示对比

在相同视频和采样下比较：

- 帧序号；
- 绝对时间 M-RoPE；
- 文本时间戳；
- 两者结合。

评估秒级定位误差、长视频 QA、Token 开销和跨 FPS 稳定性。

### 18.4 多模态必要性过滤

让纯文本模型、遮图模型和正确图模型分别作答，只保留真正依赖视觉的问题。这是构建视觉 CoT 和 RL 数据最重要的质量控制之一。

## 19. 精读结论

Qwen3-VL 的核心不是单纯扩大模型，而是同时增强三种“深度”：

```text
网络深度：DeepStack 把多级视觉信息注入 LLM 多层
上下文深度：8K -> 32K -> 256K 的分阶段预训练
推理深度：SFT -> 蒸馏 -> RL -> 视觉工具闭环
```

Interleaved M-RoPE 修复空间/时间频谱分配，文本时间戳简化长视频时间表示，Square-root Reweighting 平衡文本与多模态训练，Dense/MoE 和 Thinking/Non-thinking 则覆盖不同部署需求。

从整个系列看，Qwen3-VL 代表 VLM 从“图像作为 LLM 输入”走向“视觉证据在模型层间、长上下文和行动循环中持续参与推理”。

上一篇：[Qwen2.5-VL（2025）论文精读](./04_qwen2_5_vl_2025_paper_analysis.md) ｜ 下一篇：[VL 实验路线](./06_vl_experiment_roadmap.md)
