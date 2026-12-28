# ASTERIA Flux 重点参考项目

## LookAtMyQuant

- 源码：https://github.com/ShinMegamiBoson/lookatmyquant
- 项目与研究材料：https://lookatmyquant.com/
- 定位：ASTERIA Flux 的重点参考项目之一。
- 状态：已列入研究路线，尚未集成或完成源码级复现。项目说明核对日期：2026-12-19。

官方项目将量化编译与运行时结合，通过输出分布的 KL 差异评估压缩损伤，
在大小预算内选择表示，并提供面向任务准确率的校准与分配流程。
来源：[官方 README](https://github.com/ShinMegamiBoson/lookatmyquant)。

本仓库优先研究以下方向：

1. 量化敏感度的测量方式，以及局部重构误差、输出 KL 与实际任务准确率之间的差异。
2. 按实际字节数约束的精度分配，包括 scale、保留参数和打包开销的预算核算。
3. 任务感知校准数据、校准样本权重及独立留出评测的组织方式。
4. 训练表示、部署表示、编译产物和执行内核之间的一致性验证。

当前 NPU 目标仍为无向量码本的三值混合量化。参考其优化与工程方法时，候选表示必须满足
本项目硬件约束；不据此引入 trellis/向量码本运行时或替换当前 Bonsai 固定分配基线。
后续源码研究应记录具体 commit，并将方法借鉴、实际实现和验证结果分开记录。

## Bonsai 2 27B

- 官方发布：https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf
- 定位：三值量化表示与固定模块精度分配的重点参考。
- 已核对内容：g128、FP16 scale、402 个三值张量、96 个 BF16 张量、353 个 F32 张量，
  以及 block-1024 Hadamard 旋转元数据。
- 参考配置：[bonsai2_27b_ternary_g128.json](../configs/quantization/bonsai2_27b_ternary_g128.json)。
- 实施范围与限制：[三值混合量化方案](ternary_mixed_quantization.md)。

LookAtMyQuant 侧重优化流程与部署工程研究，Bonsai 侧重当前三值表示的参考配置。
两者的原始训练配方、量化格式和性能结论不应混为同一套已复现方案。
