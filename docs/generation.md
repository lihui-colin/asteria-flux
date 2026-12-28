# GGUF / HF 模型的文本生成

在仓库根目录使用 conda 环境 `py312` 执行以下命令。
示例按模型架构放在 `examples/<model_type>/`，当前 `qwen3_5` 对应 Qwen3.5/Qwen3.8 文本模型。

入口：`python -m examples.qwen3_5.generate`。
使用本仓库独立 PyTorch 模型执行每一步前向，不调用 Transformers 的模型或生成类。
GGUF 的 tokenizer 从权重元数据重建；HF 目录直接读取 `tokenizer.json` 和聊天模板。
使用 `--hf /path/to/checkpoint` 加载 Transformers 格式权重，详见 [权重加载](weight_loading.md)。

## 命令行

默认使用本地 `Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf`，模型配置直接从 GGUF 元数据读取：

```bash
conda run --no-capture-output -n py312 python -m examples.qwen3_5.generate \
  --prompt '请用一句话解释什么是量化。' \
  --max-new-tokens 32 \
  --output output/generation.json
```

默认行为：聊天模板、关闭 thinking、贪心解码（temperature=0）、流式输出、CPU FP32。
可通过 `--gguf` 和 `--config` 指定其他受支持的文件。

需要原始文本续写时：

```bash
conda run --no-capture-output -n py312 python -m examples.qwen3_5.generate \
  --raw-prompt --prompt 'The capital of France is' \
  --max-new-tokens 8
```

采样和系统提示词示例：

```bash
conda run --no-capture-output -n py312 python -m examples.qwen3_5.generate \
  --system '用简洁的中文回答。' \
  --prompt '写一句关于星空的诗。' \
  --temperature 0.7 --top-p 0.9 --top-k 40 \
  --repetition-penalty 1.05 --seed 42 \
  --max-new-tokens 32
```

其他选项：

| 参数 | 含义 |
| --- | --- |
| `--prompt-file prompt.txt` | 从 UTF-8 文件读取输入，与 `--prompt` 互斥 |
| `--thinking --reasoning-effort low` | 通过原 GGUF 模板开启 thinking，支持 low/medium/xhigh |
| `--no-stream` | 生成完后一次性输出文本 |
| `--eos-token-id ID` | 覆盖默认停止 ID，可以重复指定多个 |
| `--dtype bfloat16` | 减少权重内存，但增加舍入误差 |
| `--device cuda:0` | 需要环境中的 PyTorch 支持 CUDA，且设备显存充足 |
| `--threads 16` | CPU 线程数 |

简短问答示例（默认使用 gguf-py 加载权重）：

```bash
conda run --no-capture-output -n py312 python -m examples.qwen3_5.generate \
  --prompt '只回答城市名：法国的首都是哪里？' \
  --max-new-tokens 4
```

权重加载说明见 [GGUF 加载与验证](gguf_loading.md)。

## 对已经加载的模型调用 generate

```python
import torch
from asteria_flux.generate import generate
from asteria_flux.models.qwen3_5.tokenization_gguf import GGUFTokenizer

# model 已通过 load_gguf_model(...) 加载，可重复生成，无需每次重新加载权重。
tokenizer = GGUFTokenizer.from_gguf(gguf_path)
prompt = tokenizer.render_chat('你好', enable_thinking=False)
input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
result = generate(
    model, input_ids,
    max_new_tokens=32,
    eos_token_ids=tokenizer.eos_token_ids,
    temperature=0.0,
)
print(tokenizer.decode(result.generated_token_ids))
print(result.finish_reason)  # eos 或 length
```

Python API 接收一条序列（`[1, sequence_length]`），自动将输入放到模型所在设备。
它暂时切换到 eval/inference mode，并在结束或异常时恢复模型原来的 train/eval 状态。
EOS 本身保留在生成 token IDs 中；文本解码默认跳过 special tokens。

## 输出与限制

标准输出仅包含生成文本；加载进度、结束原因和 tokens/s 写到标准错误。
`--output` 保存 JSON，包括输入/生成 IDs、模板后的 prompt、生成文本、结束原因、参数、
加载耗时和生成耗时。`length` 仅表示达到 token 上限，不代表答案已完整。
采样随机种子控制同设备、同版本下的采样序列，不保证不同硬件间 bitwise 相同。

当前模型没有 KV cache 或 GatedDeltaNet 状态缓存，每一步都重算完整前缀。
生成时只计算最后一个位置的 LM head logits，避免重复产生全词表输出，但仍然不是高性能
推理引擎。建议先用很小的 `max_new_tokens` 验证，再考虑缓存优化。

27B 的 FP32 权重约需 108 GB 内存，BF16 约需 54 GB，另需中间张量内存。
这不是直接执行 8.4 GB packed GGUF 的内存占用；其数值差异见
[GGUF 实测结果](gguf_validation_results.md)。本阶段仍限文本，不支持图像、视频或工具执行。

## 实测

本地真实 IQ2_XS 模型、CPU FP32、贪心解码、关闭 thinking：

- 输入：`只回答城市名：法国的首都是哪里？`
- 输出：`巴黎`
- 新生成 2 个 tokens（含 EOS），结束原因 `eos`，没有触及设置的 4-token 上限。
- 原始记录：`output/generation_smoke.json`；38 项测试通过（包含可选 C 解码器测试）。

这是生成流程的短输入验证，不是任务能力或吞吐基准。
