# VL 实验路线：从 Qwen-VL 推理到组件复现

> 目标：把论文中的动态分辨率、视觉依赖、Grounding、视频时间和跨模态连接器变成可测量的实验，而不是停留在模型调用示例。

## 1. 实验原则

每个实验都必须保留四类产物：

```text
可重复运行的代码
固定测试数据
机器可读指标
包含失败案例的实验报告
```

不要只展示几个成功 Demo。所有模型和参数比较必须使用同一测试集、同一 Prompt 模板和固定随机种子。

## 2. 推荐项目结构

```text
vl/
├── docs/
├── paper/
├── experiments/
│   ├── 01_dynamic_resolution/
│   ├── 02_visual_dependency/
│   ├── 03_document_ocr/
│   ├── 04_grounding/
│   ├── 05_multi_image/
│   ├── 06_video_temporal/
│   ├── 07_lora_sft/
│   └── 08_mini_vlm/
├── datasets/
└── reports/
```

## 3. 实验一：动态分辨率与视觉 Token

### 3.1 研究问题

- 图片分辨率怎样决定视觉 Token 数？
- 更多 Token 是否总能提升准确率？
- 自然图、OCR 和文档的最优预算是否不同？

### 3.2 实验变量

选择自然图片、文档、网页长截图和极端宽高比图片，改变 `min_pixels` 与 `max_pixels`。

记录：

| 字段 | 含义 |
| --- | --- |
| 原始/Resize 尺寸 | 检查预处理行为 |
| `grid_h/grid_w` | 视觉 Patch Grid |
| Visual Tokens | LLM 的视觉序列长度 |
| Peak VRAM | 峰值显存 |
| Prefill Latency | 视觉与 Prompt 编码时间 |
| Task Score | OCR/VQA/文档准确率 |

Qwen2/2.5/3-VL 的 2 x 2 Merge 下可估算：

$$
N_v=\frac{H'}{28}\frac{W'}{28}
$$

### 3.3 验收标准

输出一张 `任务得分 - Token 数 - 延迟` 曲线，并解释至少一个“增加分辨率但性能下降”的案例。

## 4. 实验二：视觉依赖与幻觉

### 4.1 对照组

对同一问题依次输入：

1. 正确图片；
2. 错误图片；
3. 空白图片；
4. 遮挡关键区域；
5. 只保留关键区域；
6. 不输入图片。

### 4.2 指标

定义视觉依赖率：

$$
VDR=\frac{\text{视觉证据改变后，答案发生合理变化的样本数}}{\text{总样本数}}
$$

同时统计：

- 正确图准确率；
- 错图拒答率；
- 空白图幻觉率；
- 关键区域遮挡后的性能下降；
- 不看图也能答对的题目比例。

### 4.3 验收标准

建立不少于 50 个样本的 Counterfactual Test Set，并保存所有失败案例，而不是只保存均值。

## 5. 实验三：OCR 与文档理解

### 5.1 数据

准备 50-100 张：

- 发票和收据；
- 表格和图表；
- 网页截图；
- 论文页面；
- 手写体；
- 中英文混排；
- 旋转、模糊和反光文字。

### 5.2 三种任务

1. 逐字转录；
2. 指定字段抽取为 JSON；
3. 基于页面内容问答。

### 5.3 指标

- CER/WER；
- 字段 Exact Match；
- JSON 合法率；
- 文档问答准确率；
- 不同视觉 Token 预算下的性能。

## 6. 实验四：Grounding 与坐标闭环

### 6.1 合成数据

用程序生成带已知 Ground Truth 的矩形、圆形、文字、UI 按钮和重叠目标。

测试：

- Referring Expression -> Box；
- Referring Expression -> Point；
- Box -> Region Description；
- 检测后计数。

### 6.2 指标

$$
IoU=\frac{|B_{pred}\cap B_{gt}|}{|B_{pred}\cup B_{gt}|}
$$

记录 Box 格式合法率、Mean IoU、`IoU > 0.5` 准确率和 Point 像素距离。

### 6.3 必做检查

验证完整坐标链路：

```text
原图坐标 -> Processor Resize -> 模型坐标
         -> Inverse Transform -> 原图绘制
```

先用已知合成框确认反变换正确，再评判模型定位能力。

## 7. 实验五：多图与顺序敏感性

构造产品对比、UI 修改前后、多页文档和图片排序任务。

对照：

- 正常顺序；
- 交换顺序；
- 删除一张图；
- 插入无关图片；
- 增加图片数量。

检查模型是否混淆“图 1/图 2”，以及视觉 Token 增加后文本上下文和准确率如何变化。

## 8. 实验六：视频 FPS 与时间定位

### 8.1 变量

同一视频分别使用 `0.5/1/2/4 FPS`，测试：

- 视频总结；
- 动作顺序；
- 瞬时事件；
- 事件开始/结束时间；
- 长视频关键帧检索。

### 8.2 指标

| 指标 | 说明 |
| --- | --- |
| Event Recall | 是否看到关键事件 |
| Timestamp MAE | 预测时间的平均绝对误差 |
| Temporal IoU | 预测与真实时间区间 IoU |
| Visual Tokens | 时间与空间总预算 |
| Latency | Prefill 与总生成时间 |

### 8.3 版本比较

- Qwen2-VL：帧序号式 M-RoPE；
- Qwen2.5-VL：绝对时间同步 M-RoPE；
- Qwen3-VL：显式文本时间戳。

使用同一视频集对比，才能验证时间表示变化的真实收益。

## 9. 实验七：领域 LoRA/SFT

选择一个明确领域：发票抽取、UI 问答、图表问答或工业缺陷描述。

### 9.1 数据规模消融

| 组别 | 数据量 |
| --- | ---: |
| Base | 0 |
| LoRA-S | 500 |
| LoRA-M | 2000 |

### 9.2 评测

- 领域测试集；
- 通用 VQA 测试集；
- 纯文本测试集；
- 错图和空白图对照；
- 格式合法率。

目标是判断领域能力提升是否来自真正视觉学习，以及是否发生通用能力遗忘。

## 10. 实验八：Mini-VLM 组件复现

搭建：

```text
CLIP/SigLIP Vision Encoder
    -> Connector
    -> small causal LLM
```

比较三个 Connector：

1. Linear Projector；
2. 2-layer MLP；
3. Learnable Query Cross-Attention Resampler。

再比较 `16/32/64/128/256` 个视觉 Token，记录 Caption Loss、VQA/OCR、显存与延迟。

这一步用于验证原始 Qwen-VL 的核心结论：视觉压缩过强会丢失细节，Token 过多则提高优化和计算成本。

## 11. 推荐执行顺序

| 周次 | 实验 | 是否训练 |
| ---: | --- | --- |
| 1 | 动态分辨率、视觉依赖 | 否 |
| 2 | OCR、Grounding | 否 |
| 3 | 多图、视频 FPS | 否 |
| 4 | 领域 LoRA/SFT | 是 |
| 5-6 | Mini-VLM Connector 消融 | 是 |

如果算力有限，优先完成实验一、二、三、四。这四个实验无需训练，但能覆盖视觉 Token、幻觉、文档和 Grounding 四个核心问题。

## 12. 实验报告模板

每次实验报告固定包含：

```text
1. Research Question
2. Hypothesis
3. Model and Environment
4. Dataset and Split
5. Controlled Variables
6. Metrics
7. Results
8. Failure Cases
9. Interpretation
10. Next Experiment
```

上一篇：[Qwen3-VL（2025）论文精读](./05_qwen3_vl_2025_paper_analysis.md) ｜ 返回：[文档导航](./README.md)
