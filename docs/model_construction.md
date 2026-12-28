# 阶段一：独立构造 Qwen3.8 文本模型

实现位置：`asteria_flux/models/qwen3_5/modeling_qwen3_5.py`。
模型、配置解析、前向计算全部使用 Python/PyTorch，不导入 Transformers，也不继承其类。
Transformers 5.27.1 仅用于测试时的结构和数值对照。

`configs/qwen3.8-27b/config.json` 是从
https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/config.json
取得的配置快照。Qwen3.8-27B 的架构类型为 `qwen3_5`，文本类型为 `qwen3_5_text`。
本地 GGUF 的 `configuration.json` 只是框架描述，不能用来构造网络。

## 实现范围

- `Qwen3_5ForCausalLM`、文本骨干、decoder layers、embedding 和 LM head。
- GatedDeltaNet：因果深度卷积、分组 Q/K、FP32 gated delta recurrence、输出 RMSNorm 门控。
- 全注意力：Q/K RMSNorm、部分旋转 RoPE、GQA、因果掩码及 sigmoid 输出门。
- SwiGLU MLP 和使用 `1 + weight` 的零中心 RMSNorm。
- 无缓存训练前向、shifted cross entropy（忽略标签 `-100`）、PyTorch autograd。
- 二维 padding mask，二维文本 position IDs 或三轴 position IDs；不支持 packed 独立序列。

参数名称和形状对应 Transformers 的 **文本独立模型**。完整多模态 checkpoint 的
`model.language_model.*` 前缀与这里的 `model.*` 不同，不能直接严格加载。
模型类名相同不表示支持 Transformers 全部 API。

`output_gate_type` 显式控制 **GatedDeltaNet 输出门**：`swish` 和 `silu` 均为 SiLU，
也支持 `sigmoid`；未知类型在构造时失败。全注意力的输出门保持 sigmoid，不受此字段影响。
当前 Qwen3.8-27B 的 `swish` 与 Transformers 固定的 SiLU 一致。

GGUF 权重解析见 [GGUF 加载与验证](gguf_loading.md)，无缓存文本生成见 [generate 推理脚本](generation.md)。暂不包含视觉、MTP、KV/递归状态缓存或 QAD 训练循环。
`use_cache=True` 和 `text_only=False` 会明确报错。默认不使用缓存，即使原 JSON 中
`use_cache` 为 true。当前 delta rule 按 token 循环，是数值验证实现；长序列正式训练
仍需要高效内核与内存优化。

## 使用

在仓库根目录执行：

```bash
conda activate py312
python -m pip install -e .
conda run --no-capture-output -n py312 python -m examples.qwen3_5.build_model
```

默认在 `meta` 设备构造 26,895,998,464 个参数，不分配实际权重存储。
`output/architecture.json` 记录模块、配置、张量形状和 PyTorch 版本。
不下载或加载权重；meta 模型不能直接前向，也不是可用的权重 checkpoint。

```python
import torch
from asteria_flux.models.qwen3_5 import build_model

model = build_model("configs/qwen3.8-27b")  # meta，仅构造结构
# 在小配置上测试真实前向；27B 的真实初始化需要足够内存。
small_model = build_model("path/to/small-config", device="cpu", dtype=torch.float32)
output = small_model(input_ids=tokens, labels=labels, use_cache=False)
output.loss.backward()
```

`build_model` 在真实设备上产生随机权重。已有浮点 state dict 可通过 PyTorch
`load_state_dict(..., strict=True)` 加载到已分配的模型。GGUF 使用独立的
`load_gguf_model` 接口；也支持 HF 单文件及分片 checkpoint，见 [权重加载](weight_loading.md)。

## 验证

```bash
conda run -n py312 python -m pip install -e ".[dev]"
conda run --no-capture-output -n py312 python -m pytest -q
```

测试覆盖真实 27B 的全部 state dict 名称及形状；缩小模型加载相同权重后，对照
Transformers 的 logits、loss 和所有参数梯度，包括左/右 padding、非零位置偏移、
超过 64 token 的序列及 BF16 前向。还验证因果性、门控选择，以及禁止导入
Transformers 的独立进程内构造。数值对比采用容差，不保证不同 kernel 的逐 bit 一致性。

数学和命名参考 Transformers Qwen3.5 实现；来源与许可证见实现目录下的
`NOTICE` 和 `LICENSE`。
