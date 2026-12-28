# GGUF 加载与输出验证

`gguf_loading.py` 将 **little-endian、qwen35** 的文本 GGUF 载入独立的
`Qwen3_5ForCausalLM`。支持 GSQ-RCO 的常规布局和 Loyal 的 explicit-post 折叠投影。若只有 NextN 声明而没有预测层张量，文本层数取 `block_count - nextn_predict_layers`。多余权重、缺失张量和未知旋转都会报错。

当前 llama.cpp 转换的无旋转浮点 GGUF 会把共用输入的矩阵沿输出行拼接。
加载器按配置宽度拆分 `attn_qkv_gate`（QKV、门）与 `ssm_beta_alpha`（β、α），再恢复 V 头顺序。
报告的 `physical_tensor_count` 是磁盘张量数，`tensor_count` 是拆分后的参数张量数。
旋转三值模型沿用独立投影，并逐项检查折叠投影的元数据。

已有 GSQ-RCO 的 [GGUF 实测结果](gguf_validation_results.md) 和 [Loyal 独立复现记录](../experiments/loyal_6gb/README.md)。两组实验分别核验解码到 F32 后的计算和原始打包运行时。

## 加载

默认从 GGUF 元数据直接构造文本配置，不需要外部 `config.json`。
仍可通过可选的第二个参数 `config_path` 显式提供配置。单独导出 JSON 的方法见
[权重加载说明](weight_loading.md#从-gguf-单独生成配置)。

```python
import torch
from asteria_flux.models.qwen3_5.gguf_loading import load_gguf_model

model, audit = load_gguf_model(
    "data/models/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf",
    device="cpu",
    dtype=torch.float32,
)
# 使用与 GGUF tokenizer 对应的 token IDs；不要用不同 tokenizer 分别编码后比较。
with torch.inference_mode():
    output = model(input_ids=token_ids, use_cache=False)
```

默认 FP32 用于数值验证：27B 权重约需 108 GB RAM，另有解析/解码临时内存。
BF16 约需 54 GB 权重内存，但会增加舍入误差。两者都不是原始低比特推理的内存占用。
原有 F32 一维参数保留 FP32；卷积和矩阵权重使用指定 dtype。

加载从 meta 模型开始，逐张量解码和赋值；RoPE 非持久 buffer 在目标设备重建。
模型默认 `eval()`，参数仍允许求导。需要训练时显式调用 `model.train()`。
默认路径将折叠投影恢复为普通稠密矩阵。对于旋转名单恰好覆盖全部 TQ1_0 的学生，可以传入 `trainable_scales=True`。此时仅每组的 `log_scale` 可训练，三值用 int8 保存在内存中，前向按部署语义把缩放值舍入至 FP16。所有非三值权重冻结。需要使用配套的本地源 GGUF 和缩放快照导出，单独的缩放快照不能用于推理。

显式后置符号的存储矩阵为 W H D，按最后一维分块。稠密加载先乘 D，再乘 H。训练路径在三值编码上抵消 D，只旋转输入激活。声明 `gdn_v_grouped=true` 时，`ssm_out` 的列已按组排列，其他 V 投影输出行仍需从 tiled 转成 grouped。

不加载权重时，可先做元数据、完整映射和形状检查：

```bash
conda run --no-capture-output -n py312 python -m tools.qwen3_5.verify_gguf \
  --gguf data/models/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf \
  --audit-only
```

## 映射规则

| GGUF 内容 | 独立模型表示 |
| --- | --- |
| `token_embd.weight` / `output.weight` | `model.embed_tokens.weight` / `lm_head.weight` |
| 层输入、输出、Q/K RMSNorm gain | 从 GGUF 实际 gain 减 1，恢复 `1 + weight` 参数化 |
| `ssm_norm.weight` | 普通 gain，直接加载，不能减 1 |
| `ssm_a` | `log(-ssm_a)` 恢复 `A_log` |
| `ssm_conv1d.weight` | 恢复 `[channels, 1, kernel]` 维度 |
| GatedDeltaNet V heads | 从 GGML tiled 顺序 `[repeat, K, D]` 恢复 grouped 顺序 `[K, repeat, D]` |

V-head 逆排列同时作用于 QKV 的 V 部分、Z gate、alpha/beta、A/dt、卷积 V 通道以及
输出投影的输入列。完整注意力 Q/G 的每 head 拼接布局保持不变。
GGUF shape 按反向维度解释，但不对所有矩阵盲目转置。

映射规则依据 llama.cpp 的 `conversion/qwen.py` 与 `src/models/qwen35.cpp`，
本次参考版本为 `8142a9c76663bf117b3583eea5c25f170f9e47f6`。

## 构建独立参考程序（可选）

运行依赖统一声明在 `pyproject.toml` 中，使用 `python -m pip install -e .` 安装。
下面的程序用于原始 GGUF 的运行时验证：

```bash
mkdir -p output
git clone https://github.com/ggml-org/llama.cpp.git output/llama.cpp
git -C output/llama.cpp checkout 8142a9c76663bf117b3583eea5c25f170f9e47f6
bash tools/build_llama_reference.sh output/llama.cpp output/llama-reference
```

`llama_reference` 使用 llama.cpp 的 C API，CPU 推理、F32 KV cache、关闭 flash attention
和额外权重重排 buffer。它直接从原 GGUF tokenizer 得到 token IDs，输出：

- `<prefix>.tokens.json`：共同输入 token IDs，不自动添加 BOS 或 chat template。
- `<prefix>.logits.bin`：两个 little-endian int32（token 数、词表大小），随后为 FP32 logits。
- `<prefix>.metadata.json`：原始 GGUF 路径/字节数、prompt、llama.cpp revision 和运行设置。

```bash
mkdir -p output/gguf_validation
output/llama-reference/llama_reference \
  data/models/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf \
  'The capital of France is' output/gguf_validation/english 16

output/llama-reference/llama_reference \
  data/models/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf \
  '请用一句话解释什么是量化。' output/gguf_validation/chinese 16

conda run --no-capture-output -n py312 python -m tools.qwen3_5.verify_gguf \
  --gguf data/models/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf \
  --reference output/gguf_validation/english \
  --reference output/gguf_validation/chinese \
  --output output/gguf_validation/report.json
```

上述命令使用 gguf-py 解码并加载权重，不执行与 ggml C 解码器的抽样比较。
模型前向始终由本仓库独立 PyTorch 实现执行。

报告记录 SHA-256、逐张量映射、加载耗时、同 token 输入的全词表 logits 误差、
每 token 前向 KL、top-1 一致率和运行时元数据。默认判定门槛在运行前固定为：
最大绝对误差 <= 0.5、整体 RMSE <= 0.05、每 token KL <= 0.005；解码抽样误差 <= 1e-6。
超限时保留报告并返回非零退出码，不能仅凭生成答案相同宣称数值一致。

原始 GGUF 的低比特乘法可能同时对激活进行内部量化；反量化 FP32 矩阵乘法的数值路径
不同。因此运行时输出验证采用误差容限，不要求逐 bit 相等。短输入通过不等于长上下文、
完整任务或所有量化档位均已验证；BF16 的实际 27B 输出也需单独验证。

## 区分权重映射错误与运行时量化误差

如果 packed GGUF 对比超限，不应直接放宽门槛。可构造一个**仅用于诊断**的 F32 GGUF：
保留原始 GGUF 张量名和布局，只解码权重，不经过本项目的模型映射逻辑。该文件约需
108 GB 临时磁盘空间，不是训练产物的 GGUF 写回流程，也不会修改原文件。

```bash
conda run --no-capture-output -n py312 python -m tools.qwen3_5.export_float_reference \
  --gguf data/models/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf \
  --output output/gguf_validation/dequantized-f32.gguf

output/llama-reference/llama_reference \
  output/gguf_validation/dequantized-f32.gguf \
  'The capital of France is' output/gguf_validation/english-f32 16
output/llama-reference/llama_reference \
  output/gguf_validation/dequantized-f32.gguf \
  '请用一句话解释什么是量化。' output/gguf_validation/chinese-f32 16

conda run --no-capture-output -n py312 python -m tools.qwen3_5.compare_float_reference \
  --load-report output/gguf_validation/report.json \
  --reference output/gguf_validation/english-f32 \
  --reference output/gguf_validation/chinese-f32
```

首次验证会保留 `*.model-float32.npy`，这一步无需再加载 PyTorch 权重。
比较器核对相同 token IDs 和源 GGUF SHA-256，并使用更严格的浮点门槛：
最大误差 <= 0.001、RMSE <= 0.0001、每 token KL <= 1e-6。
F32 参考通过不能覆盖 packed 参考的失败，两种结果分别保留。
验证完成后可以删除临时 `dequantized-f32.gguf`，保留其 `.source.json` 和小型输出报告。

## 自动测试

```bash
conda run --no-capture-output -n py312 python -m pytest -q
```

小模型 fixture 验证完整 GGUF 读取、逆排列、norm/decay 转换、前向和梯度；
同时覆盖缺失/多余张量、元数据不匹配、分块解码和参考 logits 文件格式。
实际 27B 的运行报告保存在 `output/gguf_validation/`，该目录不提交大型产物。
