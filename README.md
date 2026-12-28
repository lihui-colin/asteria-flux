# ASTERIA Flux

**Fewer Bits. A Universe of Intelligence.**  
**方寸比特，浩瀚星辰。**

## 在有限比特中延续智能

星光穿越漫长的宇宙，能量逐渐衰减，却依然携带着恒星诞生时的信息。

当神经网络从高精度走向低精度，我们希望寻找那些能够穿越数值损失、依然得以延续的智能。

> 以有限的比特，承载浩瀚的星辰。

## 项目介绍

ASTERIA（仓库名：`asteria-flux`）是一个围绕大语言模型低比特量化、能力恢复与评测开展的研究项目。我们关注模型压缩后的实际表现：在减少权重存储开销的同时，如何保留推理、代码生成、指令遵循和工具调用能力。

当前目标是面向 NPU 复现**三值混合量化与 QAD**：三值权重采用逐元素 `{-1, 0, +1}` 编码与分组 scale，以 Bonsai 2 27B 的 g128、FP16 scale 和 BF16/F32 辅助参数保留策略为参考。目标部署路径不使用向量码本查表。技术路线见[三值混合量化方案](docs/ternary_mixed_quantization.md)。

Intelligence Preservation and Recovery under Low-Precision Computing
低精度计算下的智能保真与能力恢复研究,研究范围可以自然覆盖：

- 低比特量化与离散优化
- 量化损伤诊断与因果归因
- 模型重建与误差补偿
- QAT、QAD、强化学习
- 推理行为与任务能力恢复
- AI 芯片软硬件协同优化

## 安装与开发

依赖统一在 `pyproject.toml` 中维护。使用现有 conda 环境 `py312`，在仓库根目录执行：

```bash
conda activate py312
python -m pip install -e '.[dev]'
python -m pytest -q
```

仅运行模型时使用 `python -m pip install -e .`；`dev` 额外安装测试所需的
Transformers 和 pytest。模型核心不依赖 Transformers 类。
PyTorch 支持已验证的 2.15/2.16 版本；CPU/CUDA 构建由环境选择，安装时会复用满足要求的已有版本。

安装包只包含 `asteria_flux` 核心代码及模型许可证。`examples`、`tools`、测试和本地权重
留在仓库中；示例和验证命令在仓库根目录运行。

## 当前阶段

目前已实现**独立的 PyTorch Qwen3.8 文本模型及 GGUF / HF 权重加载器**，不导入或继承 Transformers 的模型类，保持文本模型参数名称和形状一致。支持 meta 结构构造、GGUF 反量化加载、无缓存前向和反向传播，以及与 llama.cpp 的逐 token logits 对比。使用方法见[权重加载](docs/weight_loading.md)、[模型构造说明](docs/model_construction.md)和[GGUF 加载与验证](docs/gguf_loading.md)。

[Loyal 6GB 三值复现实验](experiments/loyal_6gb/independent.md)从 Qwen3.8-27B BF16 独立生成 GGUF 布局、旋转、三值码和尺度。先重排前馈层的中间通道，再对 400 个投影做激活校准和全词表 QAD，使用 Loyal 归档逐题结果作对照。H1024 通用 128 步版[通过四项](experiments/loyal_6gb/results/independent/h1024-balanced-expanded-q128/board.html)，When2Call 比双向验收上限多通过 8 题，整体验收仍未通过。另附[各版对照表](experiments/loyal_6gb/results/independent/trials.html)和[工具能力恢复分析](experiments/loyal_6gb/results/independent/h1024-balanced-expanded-q128/recovery/board.html)。

将 `BASE` 设为 Qwen3.8-27B 的 BF16 目录，从仓库根目录执行 `TEACHER_SCOPE=scheduled bash tools/loyal/from_bf16.sh plan q128` 可查看[从浮点模型到验收的复跑命令](experiments/loyal_6gb/reproduce.md#独立路线)。将 `plan` 改成 `train` 可运行，该入口限定物理 GPU 2、3。GPU 训练与数据处理依赖通过 `python -m pip install -e '.[dev,loyal]'` 安装。Bonsai 的 g128 配置、IQ 重量化、混合精度搜索和 NPU 导出仍是独立工作。

已提供基于加载权重的 [generate 推理脚本](docs/generation.md)，支持聊天模板、流式输出和采样参数；在仓库根目录使用 `conda run --no-capture-output -n py312 python -m examples.qwen3_5.generate --prompt "你好"` 运行。

阶段一计划围绕以下方向展开：

- **基线与对照**：比较浮点模型、未校准量化模型、外部参考模型及不同校准方案。
- **量化与校准**：实现三值离散分配及 scale 优化、Bonsai 参考的固定模块精度分配，再评估 QAD 与 scale/Norm 校准。
- **能力评测**：计划使用 MATH-500、LiveCodeBench V6、IFEval 和 BFCL v4，覆盖数学推理、代码生成、指令遵循与工具调用。
- **推理行为分析**：分别观察答案正确性、推理是否闭合，以及逐题推理 token 数与运行成本的变化。
- **部署一致性**：验证目标 NPU 表示的序列化、重新加载、实际执行及任务表现。

当前量化目标与实施边界见[三值混合量化方案](docs/ternary_mixed_quantization.md)。[早期阶段一实验设计](docs/phase_1.md)保留评测参考，其中 IQ 编码冻结和 GGUF 写回路线已被替代。

## 目录结构

当前目录结构如下（省略 Git 元数据）：

```text
asteria-flux/
├── README.md
├── asteria_flux/      # 模型、GGUF 加载与通用生成函数
│   ├── quantization/  # 三值编码、校准与训练层
│   └── models/
│       └── qwen3_5/   # 按架构划分的模型核心
├── examples/          # 按模型架构组织的运行示例
│   └── qwen3_5/
│       └── generate.py  # Qwen3.5/Qwen3.8 文本生成
├── configs/
├── experiments/loyal_6gb/  # 方案、运行方法和实验数据
├── tests/
├── tools/loyal/       # BF16 到 TQ1_0 的训练、导出和评测
├── tools/qwen3_5/     # GGUF 验证与诊断工具
└── docs/
```

模型代码的职责划分与扩展约定见 [models 目录说明](asteria_flux/models/README.md)。

阶段一文档中还规划了 `experiments/phase_1/<run_id>/` 实验产物目录，用于保存配置、指标、逐样本输出和报告；该目录尚未创建。

## 重点参考项目

- **[LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant)**（[项目主页](https://lookatmyquant.com/)）：重点研究量化敏感度评估、存储预算约束下的分配、任务感知校准，以及编译与运行时的衔接。其量化格式与部署内核需按本项目 NPU 能力评估；ASTERIA Flux 继续采用无向量码本的三值混合量化目标。
- **[Bonsai 2 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf)**：参考三值 g128、FP16 scale、敏感参数精度保留与旋转配置，详见[量化方案](docs/ternary_mixed_quantization.md)。

参考项目列入研究范围，不表示已经集成或完成复现；具体借鉴项与验证边界见[参考项目说明](docs/reference_projects.md)。

## 阅读入口

从[三值混合量化方案](docs/ternary_mixed_quantization.md)开始，了解当前目标与实施顺序。

任务感知 QAD

SteerDistill

On-Policy QAD

Quantization-Aware RL
