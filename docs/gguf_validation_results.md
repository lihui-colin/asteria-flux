# GGUF 实测结果

已完成 851 个张量的严格加载，以及独立模型对 llama.cpp 的两级输出验证。
**反量化后的 FP32 权重映射和前向计算通过严格一致性验证；原始 packed 运行时未通过
预先设定的 logits 容限，不能宣称与其逐数值一致。**

## 输入与环境

- 文件：`Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf`，8,422,841,472 字节。
- SHA-256：`f0ae5006da0ce6225935339e4e989369f94de95d2263cf969519f8420c9ae02c`。
- llama.cpp：`8142a9c76663bf117b3583eea5c25f170f9e47f6`。
- 独立模型：PyTorch 2.16.0+cpu，FP32，CPU，16 threads；gguf-py 0.19.0。
- 参考运行时：CPU，F32 KV cache，关闭 flash attention，逐位置输出全部 248,320 个 logits。
- 输入：`The capital of France is` 与 `请用一句话解释什么是量化。`；双方共用 GGUF tokenizer 的 token IDs。

## 结果

| 参考 | 输入 | 最大绝对误差 | RMSE | 最大逐 token KL | Top-1 一致率 | 容限判定 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 原始低比特 GGUF | 英文（5 tokens） | 0.42913961 | 0.069193689 | 0.0027995671 | 100% | 未通过 |
| 原始低比特 GGUF | 中文（6 tokens） | 1.0158573 | 0.12201538 | 0.029310749 | 100% | 未通过 |
| 同权重 F32 GGUF | 英文（5 tokens） | 1.1920929e-05 | 1.673764e-06 | 3.90691e-12 | 100% | 通过 |
| 同权重 F32 GGUF | 中文（6 tokens） | 1.7166138e-05 | 2.1301136e-06 | 5.4558067e-12 | 100% | 通过 |

门槛在比较前确定：原始 packed 为最大误差 0.5、RMSE 0.05、逐 token KL 0.005；
F32 参考为最大误差 0.001、RMSE 0.0001、逐 token KL 1e-6。未为通过验证调整门槛。

同权重 F32 参考通过直接解码原 GGUF 生成，保留原始 GGUF 布局，**不经过本项目的模型
权重映射**，再由独立的 llama.cpp 执行。两条路径最终误差在 1e-5 量级，支持本次输入上的
norm 转换、A_log 转换、V-head 逆排列及模型前向实现正确。

原始 packed 路径则使用 IQ × Q8_K 等 CPU dot-product 内核，会对输入激活做额外量化；
当前 PyTorch 学生执行反量化权重的 FP32 矩阵乘法。上述 F32 对照和内核代码核对将显著
误差定位到了运行时量化计算路径，不能将 packed 的误差解释为已经数值一致。

12 种实际存储类型（F32、BF16、IQ1_S、IQ1_M、IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、
IQ3_S、IQ4_XS、Q2_K、Q4_K）的解码抽样，与 ggml C 解码器最大误差均为 0。
每种类型选择一个实际张量，在开头、中间、末尾最多各取 1024 个 blocks；并非逐元素穷举。
24 项自动测试通过，包含 C bridge、加载前后前向/梯度、head 排列、异常输入和参考导出。

## 产物与范围

- `output/gguf_validation/report.json`：完整加载审计、SHA、packed 比较和解码抽样结果。
- `output/gguf_validation/float_comparison.json`：严格 F32 比较和来源证明。
- `*.tokens.json`、`*.logits.bin`、`*.model-float32.npy`：可重新计算的小型原始输出。
- `*.metadata.json`、`dequantized-f32.gguf.source.json`：运行版本和源文件追踪。

约 108 GB 的临时 F32 GGUF 在比较完成后删除，保留来源 sidecar 和全部数值输出。
原始低比特 GGUF 未修改。复现命令见 [GGUF 加载与验证](gguf_loading.md)。

本次只验证一个量化档位、两条短输入，共 11 个位置。尚未验证真实 27B 的 BF16 输出、
长上下文、任务能力或多模态；当前加载结果是稠密浮点参数，尚非可训练 scale 的量化表示。
