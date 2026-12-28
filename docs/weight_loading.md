# 权重加载

Qwen3.5/Qwen3.8 文本模型通过统一接口加载两类本地权重，均使用仓库独立 PyTorch 模型：

```python
import torch
from asteria_flux.models.qwen3_5 import load_model

# GGUF 默认从元数据构造配置，无需外部 config.json。
model, audit = load_model(
    "path/to/model.gguf",
    device="cpu", dtype=torch.float32,
)

# Transformers save_pretrained 格式目录，默认读取目录中的 config.json。
model, audit = load_model(
    "path/to/hf-checkpoint", device="cpu", dtype=torch.float32,
)
```

`format="auto"` 根据 `.gguf` 后缀选择 GGUF，否则视为本地 HF 目录；也可显式指定
`format="gguf"` 或 `format="hf"`。返回模型处于 eval 状态，参数保留梯度能力。

HF 支持 `model.safetensors`、`pytorch_model.bin`，以及各自的 `.index.json` 分片索引。
优先选择 safetensors。模型在 meta 上构造，逐文件加载并严格校验名称、形状、浮点类型、
有限值及索引完整性；`.bin` 使用 `torch.load(weights_only=True)`，一次驻留一个分片。
safetensors 按张量读取。FP32 向量参数保留 FP32，其余转换为指定 dtype，与 GGUF 策略一致。

支持纯文本检查点的 `model.*` 参数，以及完整检查点的 `model.language_model.*` 文本参数。
完整检查点的 `model.visual.*` 参数被跳过并记入 audit。当文本配置声明了 MTP 层时，同样跳过并记录 `mtp.*`。其他未知参数会报错。
共享词嵌入按配置恢复，RoPE 非持久化缓冲区重新构造。模型核心不调用 Transformers 类。

当前 HF 路径只加载未量化的 Qwen3.5/Qwen3.8 浮点文本主干。GPTQ/AWQ/bitsandbytes、adapter-only 和 MTP 推理不在此路径内。加载器只读本地文件。

## 推理

在仓库根目录，使用 `py312` 环境：

```bash
conda run --no-capture-output -n py312 python -m examples.qwen3_5.generate \
  --hf /path/to/hf-checkpoint \
  --prompt '你好' --max-new-tokens 16
```

HF 推理目录还需 `tokenizer.json`；聊天模式需要 `chat_template.jinja` 或
`tokenizer_config.json` 中的单一字符串聊天模板。直接用 tokenizers 加载，不使用
Transformers tokenizer 类。`--raw-prompt` 可绕过聊天模板。
`--hf` 与 `--gguf` 互斥；不指定时保留原来的本地 GGUF 默认值。

测试使用 Transformers 创建并保存的小模型，验证多种存储形式的 logits、梯度、
参数校验及 CLI 生成。[Loyal 格式复现实验](../experiments/loyal_6gb/README.md)还实测了完整 27B BF16 检查点，文本主干加载 851 个张量，跳过 333 个视觉张量和 15 个 MTP 张量。

## 从 GGUF 单独生成配置

```python
import json
from pathlib import Path
from asteria_flux.models.qwen3_5 import Qwen3_5TextConfig

config = Qwen3_5TextConfig.from_gguf("path/to/model.gguf")
Path("config.json").write_text(
    json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
```

配置恢复只读取 GGUF 元数据和张量头，不反量化完整模型。层类型优先使用
`attention.recurrent_layers`，否则根据 `full_attention_interval` 构造；词表大小取自
embedding 张量形状，并与存在的 tokenizer 词表核对。上下文长度、RoPE、注意力和
SSM 维度必须存在且满足架构约束。

这是可供独立模型使用的文本配置，不是原始多模态 `config.json` 的逐字段复原。
SiLU 输出门控、无 attention bias 等来自已支持的 `qwen35` 计算规则；GGUF 中没有的
训练初始化信息采用本地配置默认值。BOS/EOS/PAD 采用 GGUF 中的值，可能与 HF 快照不同。
不支持的 RoPE scaling 或缺失必要元数据会报错。

仍可显式传 `config_path`（CLI 使用 `--config`）沿用外部配置及原有 GGUF 一致性校验。
默认路径不会读取 `configs/qwen3.8-27b/config.json`。
