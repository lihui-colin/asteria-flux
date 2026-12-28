# 面向 NPU 的三值混合量化

本仓库当前目标是复现不依赖向量码本查表的三值混合量化，并在此表示上开展 QAD。
目标 NPU 不支持码本量化；模型权重表示和部署路径必须满足这一约束。
本文取代早期“固定 IQ 编码并校准后写回 GGUF”的技术路线。[Loyal 6GB 复现](../experiments/loyal_6gb/README.md)已实现另一种分配下的 g256 三值量化、激活校准、QAD 和 GGUF 导出。NPU 导出待验证。

## 权重表示

三值张量在量化基底中采用逐元素离散值与分组 scale；Bonsai 参考使用旋转基底：

```text
Q[i] ∈ {-1, 0, +1}
W_hat[i] = scale[group(i)] * Q[i]
```

每个元素的三值选择独立，不通过多维向量码本索引表示。具体存储可以是 sign/mask，
也可以是整数编码；最终打包布局取决于 NPU 的接口与计算内核。训练中的 sign/mask logits
是优化变量，不是最终推理所需参数。

## Bonsai 参考配置

按当前 Qwen3.8-27B 架构，选择官方 `prism-ml/Ternary-Bonsai-2-27B-gguf` 作为参考。
固定 revision：`839bd57023c1558945afea70a74fa83c054f35f9`，文件
`Ternary-Bonsai-2-27B-PQ2_0.gguf`。本次读取其元数据和全部 851 个张量头，未下载完整权重。

参考配置保存于 [bonsai2_27b_ternary_g128.json](../configs/quantization/bonsai2_27b_ternary_g128.json)。
它是后续实现的配置约定，目前训练与加载代码尚未消费该文件。

| 项目 | 采用的参考配置 |
| --- | --- |
| 三值 | `{-1, 0, +1}`，对称量化，零点为 0 |
| 分组 | 每组 128 个权重，沿矩阵输入维度 |
| scale 存储 | 每组一个 FP16 scale |
| 低位宽矩阵 | Embedding、LM head、attention 大投影、MLP、GatedDeltaNet QKV/Z/out 投影，共 402 个 |
| BF16 保留 | `linear_attn.in_proj_a.weight`、`linear_attn.in_proj_b.weight`，共 96 个 |
| F32 保留 | Norm、SSM A_log/dt_bias、conv1d，共 353 个 |
| 码本 | 不使用多维向量码本 |

依据：官方[模型说明](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/blob/839bd57023c1558945afea70a74fa83c054f35f9/README.md)
以及上述固定版本 GGUF 的逐张量类型头。类型编号 142 为 PQ2_0、30 为 BF16、0 为 F32；
Prism 格式定义见 [ggml.h](https://github.com/PrismML-Eng/llama.cpp/blob/prism/ggml/include/ggml.h)。

这是一份“三值 + BF16 + F32”的固定模块分配基线。当前不额外引入 INT4/INT8 候选搜索。
FP16 scale 的存储类型不代表全部辅助参数都用 FP16，也不规定训练主参数和激活精度。
未命中白名单的参数应报错，不静默转成三值。

### 旋转与 NPU 边界

参考权重声明 block-1024 的 normalized Sylvester/Walsh Hadamard 旋转，使用固定显式 ±1 signs。
元数据列出了 401 个 folded 权重和 1 个 inverse embedding；推理必须执行配套变换。
这是线性变换，不是向量码本查表。是否能在目标 NPU 上高效执行仍需验证。
当前 GGUF 加载器支持 Loyal 使用的 explicit-post 和 GDN grouped 输入。Bonsai 另含 inverse embedding 和 Prism 私有张量类型，现有加载器会拒绝该布局。

如后续选择取消旋转，应作为新的三值量化实验重新校准，不能声称等价复现 Bonsai。

### 存储与精度预算

PQ2_0 每 128 个权重占 34 字节（32 字节二位编码 + 2 字节 scale），为 2.125 bit/参数。
PTQ1_0 每组 28 字节（26 字节三进制打包 + 2 字节 scale），为 1.75 bit/参数。
二者承载同样的三值取值集合；不是两种不同的模型量化精度。
定义见 [ggml-common.h](https://github.com/PrismML-Eng/llama.cpp/blob/prism/ggml/src/ggml-common.h)。

以上为三值张量的块存储开销，全模型需加上 BF16/F32 保留参数及元数据。
NPU 最终打包布局、计算类型与激活精度仍待确定；不能将理论 log2(3) 直接当作实际占用。

## 现有权重加载的作用

- HF 浮点权重：原始教师及三值量化的初始化来源。
- IQ GGUF 权重：保留加载能力，用于既有量化基线、输出对照，或反量化后的初始化实验。
- GGUF 反量化结果：普通浮点参数，不是三值量化参数。

IQ1 的固定向量码本、偏移和 scale 与独立三值表示不同。转换需要重新量化和校准，
不能保留原码本索引作为三值编码，也不能保证转换前后输出一致。
从 IQ GGUF 初始化的实验应单独标明，以区别从原始浮点权重开始量化的实验。
不要求写回 GGUF，部署产物以 NPU 支持的三值/整数/浮点表示为准。

## 复现顺序

1. 按参考白名单实现三值 g128、FP16 scale 存储语义及 BF16/F32 保留；实现并验证所需旋转。
2. 可采用 GSQ 风格的 sign/mask logits 与 scale 优化，验证硬化后的效果；这属于本项目训练路线，不能仅凭权重配置认定为 Bonsai 原始训练配方。
3. 先验证 Bonsai 参考的固定模块精度分配。额外混合精度搜索作为后续实验，需有硬件支持和独立验收；本阶段不默认要求复现 RCO。
4. 在三值混合表示上开展 QAD。先将固定离散值、训练 scale/Norm 作为基线，
   再独立评估是否需要更新离散值或精度分配。
5. 验证硬化、序列化、重新加载和 NPU 实际执行后的数值与任务表现。

训练量化参数与部署权重编码应明确分开。导出后的类型、位宽分配、分组方式、scale 精度、
实际字节数和 NPU 内核配置均需要记录；浮点解码前向仅用于功能验证，不能代替部署验证。

## 重点参考项目

[LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant) 已列为重点参考项目之一，
用于研究量化敏感度、实际字节预算分配、任务感知校准和编译/运行时一致性。
参考范围与当前三值 NPU 路线的边界见[参考项目说明](reference_projects.md)。
