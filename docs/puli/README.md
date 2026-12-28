# Loyal Puli 30B / Puli 1.5 30B 深度技术调研与 Asteria-Flux 对标报告

> 更新时间：2026-12-28 · 基线工作树 `HEAD = a8e8a36`（含本地未提交的 `asteria_flux/`、`tools/loyal/` 与 `experiments/loyal_6gb/`）。本轮仅做源码核验、远端张量抽样与本地 CPU 受控实验，未修改主训练/推理代码。

## 核心结论速览

Asteria-Flux 现有的主实验线（`experiments/loyal_6gb`）对标的是 **Loyal 第一代 6.16 GB 三值方案**（基于 Qwen3.8-27B：`TQ1_0` g256 FP16 Scale、固定每组 172/256 非零、H1024 + `explicit-post` 后置符号、QAD 阶段冻结三值码字）。本周连续发布的 **Puli 30B** 与 **Puli 1.5 30B** 代表了 **Loyal 第二代三值量化体系（`glimmer-ternary` / GGUF `TQ1_G`）**。

通过逐行审查两代公开源码、采样 HuggingFace 真实权重，并在本地 Qwen3.8-27B 6 个代表切片及缓存的 BF16 激活二阶矩（Hessian $\Sigma_X = \mathbb{E}[x^T x]$）上完成 **12 组受控消融**（见 [probe.py](probe.py)、[probe.txt](probe.txt)），确认四项最核心的技术突破与收益排序：

1. **Gain（`2-bit / 16` 局部幅度增益）+ Scale（`Log8 / 128 + 行 FP16`）**：在固定 `top-172` 三值码字下，权重重建误差从 `20.76%` 降至 `19.54%`；解耦实验（`g256 FP16 + Gain` = `19.57%`）证明 **97.5% 的误差下降来自 `g16 Gain`**，而将 `1×FP16/256` 换为 `2×Log8/256` 在不增加块内字节（均为 2 B/256）的前提下免费获得了 `g128` 分组粒度。配合激活二阶矩重拟合后，激活输出误差从 `7.34%` 降至 `6.39%`（相对下降 **13.0%**）。
2. **动态非零度 + `(trit, Gain)` 联合量化**：取消固定 `172/256`（零占比 32.8%）硬约束后，联合 L2 量化将权重重建误差大幅压降至 **`16.90%`**（比 Gain 单项收益再翻一倍以上），激活输出误差进一步降至 **`5.54%`**（相对下降 **24.5%**），且自然收敛出 **`43.99%` 的零占比**，与 Puli 1.0 / 1.5 真实权重的零占比（**`43.30%` / `43.16%`**）高度吻合。此外，Puli 1.0 的 `pack.json` 证实其 `sustain` 训练阶段**仍在离散更新三值码字**（4 个 pass 翻转约 304 万个三值位），而非全程冻结码字。
3. **前置非正交通道缩放 `d` + H512 旋转**：Asteria 现有的 `explicit-post`（$W H S$）因符号在 Hadamard 之后可完全吸收进三值符号，**实质等价于无随机符号的纯 Hadamard，无法消除相干离群通道建设性干涉**。跨层抽样 Puli 1.0/1.5 发现：同输入组（如 Q/K/V/Gate 或 FFN Gate/Up）的 `d` **100% 共享随机正负号，但各自拥有独立且强相关的非单位幅度（相关系数 0.60–0.99）**，符合 Cauchy-Schwarz 最优缩放 $d_j = \pm\sqrt{\text{RMS}(W_{:,j})/\text{RMS}(X_j)}$。在本地加入该前置缩放后，激活输出误差从 `5.55%` 再降至 **`4.33%`**（相对 Asteria `7.34%` 基线累计下降 **41.0%**）。
4. **面向 Asteria-Flux / NPU 的更优工程折中（输入组共享 `d_shared`）**：Puli 为每个投影独立存 `d`，导致每层必须重复执行 **8 次** FWHT-512。本地实验证明，改用**按输入激活组共享**的 $d_{\text{shared}} = \pm\text{RMS}(X_j)^{-1/2}$ 时，激活输出误差为 **`4.35%`**（与逐矩阵 `d_CS` 的 `4.33%` 仅差 `0.022` 个百分点），却可将每层 FWHT 减半为 **4 次**，并直接融合进前置 `RMSNorm` 权重（在 Qwen3.8-27B 的 400 个三值矩阵中，320 个可实现**零额外输入缩放算子开销**）。

---

## 一、Loyal 三代三值模型演进与版本证据边界

| 维度 | Loyal Gen-1（Asteria `loyal_6gb` 对照基线） | [Loyal Puli 30B](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/README.md) | [Loyal Puli 1.5 30B](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/README.md) |
|---|---|---|---|
| 浮点底座 | Qwen3.8-27B（64 层，48 GDN + 16 Full-Attn） | Meta Muse Glimmer 30B（52 层纯文本，27.85B） | Meta Muse Glimmer 1.5 30B（52 层纯文本，27.85B） |
| HF 创建时间 / 版本标识 | 历史归档 GGUF（6.16 GB） | 2026-12-22 · `glimmer-ternary-v2`（`sustain_0072`） | 2026-12-24 · `glimmer-ternary-v1`（`sustain_0006`） |
| 三值矩阵数量与参数量 | 400 个矩阵，24.33B 三值权重（占比 90.45%） | 312 个矩阵，24.99B 三值权重（占比 89.73%） | 312 个矩阵，24.99B 三值权重（占比 89.73%） |
| 三值 Scale 机制 | `FP16 / 256`（直接线性存储） | `Log8 (U8) / 128` + `FP16 / 行` 参考尺度 `r` | `Log8 (U8) / 128` + `FP16 / 行` 参考尺度 `r` |
| 三值 Gain 机制 | **无** | `2-bit / 16`（四档常量 `{0.62, 0.86, 1.12, 1.48}`） | `2-bit / 16`（四档常量 `{0.62, 0.86, 1.12, 1.48}`） |
| 非零数量约束 | **固定 172 / 256**（零占比固定 32.81%） | **动态分布**（L0 Q 实测零占比 43.30%，P5–P95: 131–160/256） | **动态分布**（L0 Q 实测零占比 43.16%，P5–P95: 131–160/256） |
| Rotation 旋转变换 | `H1024` + **后置**纯符号 `S ∈ {±1}`（`explicit-post`） | **前置**逐矩阵非单位通道缩放 `d`（FP16）+ `H512` | **前置**逐矩阵非单位通道缩放 `d`（FP16）+ `H512` |
| K / V 投影精度 | Full-Attn K/V 与 GDN 合并 QKV **全部三值** | K/V 为 `4-bit`（g64），**18 个敏感层 V 保护为 `INT8`（g64）** | 全部 52 层 K/V 统一为 **`4-bit`（g64，无 INT8 保护层）** |
| Embedding / LM Head | `Q2_K` / `Q3_K` | `3-bit`（g64 + H512 + `d`）/ `4-bit`（g64 + H512 + `d`） | `3-bit`（g64 + H512 + `d`）/ `4-bit`（g64 + H512 + `d`）（GGUF 转为 `Q4_1`） |
| 原生权重字节 / GGUF | 6.16 GB（`TQ1_0`，1.6875 bpw 块） | 6,969,237,368 B（6.99 GB，无官方 GGUF） | 6,953,901,944 B（6.98 GB）；官方 [`TQ1_G` GGUF](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF) 7.6 GB（1.8125 bpw 块） |

### Puli 1.0 → Puli 1.5 的真实差异辨析（区分事实与推断）

- **代码与张量可证实的差异**：
  1. **底座升级**：从 `Muse-Glimmer-30B` 升级到 `Muse-Glimmer-1.5-30B`（评测基准同步随底座大幅跃升，例如底座自身在多工具并发 Underdog Tool Bench 上从 `43.0` 升至 `92.0`，Puli 随之从 `64.0` 升至 `91.0`；IFEval 从 `84.3/92.4` 升至 `88.2/93.7`；HumanEval+ 从 `76.2/90.9` 升至 `82.9/93.9`）。**因此不能把 1.0 → 1.5 的榜单涨幅归因于三值编码格式变化——两版的三值解码公式完全相同。**
  2. **取消 18 层 V 投影 INT8 保护**：初版 [`pack.json`](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/pack.json) 将第 `20–22, 24–25, 28–32, 44–51` 共 18 个层的 `v_proj` 保留为有符号 INT8（g64），[`_codec.py`](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/codec.py) 与 [`_packed_ops.py`](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/packed_ops.py) 专门保留了 `code.dtype == torch.int8` 分支；1.5 版全部 K/V 统一采用无符号 4-bit（`code - 7.5`），删去了 INT8 分支，总权重减少 `15,335,424 B`（正好对应 18 个 `256 × 6656` 矩阵从 8-bit 降为 4-bit 的 `18 × 256 × 3328 = 15,335,424 B`）。
  3. **内部格式版本号倒置与可选低秩残差钩子**：初版标记为 `glimmer-ternary-v2`（`sustain_0072`），1.5 版由于全 4-bit K/V 无需 v2 的混合 INT8 元数据，退回更简洁的 `glimmer-ternary-v1`（`sustain_0006`）。两版 `codec.py` 第 45 行均保留了 `if k+'.A' in d: w.addmm_(d[k+'.B'].float(), d[k+'.A'].float())` 低秩残差接口，但 `puli_mlx.py` 第 153 行通过 `assert not any(k.endswith((".A", ".B")) for k in d)` 确认公开发行权重**未使用低秩分支**。
  4. **首发生态扩展**：1.5 首次公开了 [`Loyal-Puli-1.5-30B-GGUF`](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF) 及 [`llama.cpp-puli-tq1g.patch`](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF/blob/1942c4667ec1ac4ba2c64513739f3b99390ab983/llama.cpp-puli-tq1g.patch)（基于 `b13449`），而 1.0 额外集成了 DFlash2 投机解码脚本 `dflash_mlx.py`。
- **训练黑盒的间接证据**：
  - 初版 `pack.json` 暴露了离散训练审计字段：`"stage": "sustain_0072", "training": {"stage": "full", "parent": "sustain_0068", "changes": 3043059, "by_layer": [59617, 59225, ...], "protected_changes": 5977162}`。
  - 52 层 `by_layer` 之和恰等于 `3,043,059`（平均每层翻转约 `58,520` 个三值码，占全网 24.99B 三值参数的 `0.0122%`）。这**直接证实 Loyal 的训练流水线在后期（`sustain` 阶段）并未冻结离散三值码字与非三值整数码字**，而是持续发生小比例离散码字翻转；具体优化器（STE、GSQ 软掩码退火或坐标搜索）及训练语料未公开。

---

## 二、四大核心机制深度拆解与 Asteria-Flux 逐项对标

### 1. Scale 与 Gain：双层分块幅度表示

依据 [`codec.py`](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/codec.py)、[`packed_ops.py`](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/packed_ops.py) 与 `llama.cpp-puli-tq1g.patch`，设矩阵行数为 $M$、输入列数为 $K$（$K$ 为 512 倍数），旋转域中第 $i$ 行第 $j$ 列的三值重建权重为：

$$
B_{i,j} = q_{i,j} \cdot \underbrace{2^{(s_{i,\lfloor j/128 \rfloor} - 128)/24}}_{\text{g128 对数微尺度}} \cdot \underbrace{G_{g_{i,\lfloor j/16 \rfloor}}}_{\text{g16 二比特增益}}, \qquad
\widehat{W} = \operatorname{diag}(r)\, B\, H_{512}\, \operatorname{diag}(d)
$$

其中：
- $q_{i,j} \in \{-1, 0, +1\}$：基础三值码；
- $r_i \in \text{FP16}$：每输出行 1 个参考尺度（`out_scale`），可在矩阵乘点积完成后**后置逐行相乘**；
- $s_{i,b} \in \{0, \dots, 255\}$（`uint8`）：每 128 个连续列共享 1 个以 $2^{1/24}$ 为步长的对数编码；
  - 相邻两档比率为 $2^{1/24} \approx 1.029302$（相对步长 **2.93%**，就近取整最大相对量化误差仅 **$\pm 1.45\%$**）；
  - 动态范围覆盖 $2^{-128/24} \approx 0.02480$ 至 $2^{127/24} \approx 39.170$，跨度约 **1,579 倍**（72 dB），配合行参考值 $r_i$ 完全避免下溢或饱和（实测第 0 层 Q 投影 $s \in [117, 163]$，仅用满量程的 18%，余量极充裕）；
  - 推理侧无需实时计算 `exp2`：`llama.cpp` 直接用 256 项 `float` 常量查找表 `tq1_g_scale_tab[256]`（仅 1 KB，常驻 L1/常量缓存），MLX 在加载时预解码为 FP16。
- $G_m \in \{0.62, 0.86, 1.12, 1.48\}$（$m \in \{0,1,2,3\}$，每字节打包 4 个 `2-bit` 索引）：每 **16** 个连续列共享 1 个局部增益，即每个 128 权重 Scale 组内含 **8 个独立 Gain 子块**。
  - 四档相邻比值分别为 $0.86/0.62 = 1.387$、$1.12/0.86 = 1.302$、$1.48/1.12 = 1.321$（近似几何级数，公比 $\approx 1.337 \approx 2^{10/24}$，总跨度 $2.387\times$，几何均值 $\approx 0.969$）。
  - 第 0 层 Q 投影实测四档分布为 **`[7.44%, 35.97%, 43.49%, 13.10%]`**（近似以 $0.86$–$1.12$ 为中心的钟形分布，证明这是对子块样本标准差涨落的真实统计拟合，而非退化编码）。
  - **关键机制辨析**：
    - 当三值码字固定时，Gain 仅调节每 16 项子块的整体幅度，每个 16 项子块内部仍保持严格三值结构 $\{-a, 0, +a\}$（因此**先做 16 项三值加减法部分和，再乘一次标量 Gain**，不破坏三值无乘法内层循环！）；
    - 当三值码字与 Gain **联合搜索**时（如 `quantize_row_tq1_g_ref` 中枚举 $g \in \{0,1,2,3\}$ 并计算 $\operatorname{clip}(\operatorname{round}(w/(s G_g)), -1, 1)$），Gain 同时调节了该 16 项子块的**零值截断阈值 $\frac{1}{2} s G_g$**，使高能量子块与低能量子块自适应调整局部稀疏度。

| 对比项 | Asteria-Flux 当前实现（[ternary.py](../../asteria_flux/quantization/ternary.py) / [student.py](../../asteria_flux/quantization/student.py)） | Loyal Puli / Puli 1.5 | 技术差距与借鉴价值 |
|---|---|---|---|
| Scale 粒度与编码 | 每 256 项 1 个 `FP16`（2 B / 256） | 每 128 项 1 个 `Log8`（2 B / 256）+ 每行 `FP16` | `2×U8` 与 `1×FP16` 占用**完全相同的块内 2 字节**，免费将分组粒度从 256 缩至 128，且规避 FP16 小尺度精度损失 |
| 子块 Gain | **无** | 每 16 项 1 个 `2-bit` 索引（4 B / 256） | **最高性价比改进**：仅增 0.125 bpw，兼容 16 项整数部分和累加，显著补偿块内方差波动 |
| 训练参数化 | 码字冻结，`log_scale`（FP32）直通近似 `.exp().half()` | 离散码字、Gain 索引、Log8 尺度与 `r, d` 协同产出 | Asteria 的 `_ScaleLinear` 反向重算框架可无缝扩展为学习 `log_scale`（g128）并在校准阶段固化或软选择 `g16 Gain` |

---

### 2. Rotation：从「后置纯符号」到「前置非单位通道缩放 + Hadamard」

这是两代架构在数学本质上最容易被忽略、但对激活输出误差影响最大的差异：

- **Asteria-Flux 当前 `explicit-post`（[rotation.py](../../asteria_flux/models/qwen3_5/rotation.py) / [calibrate.py](../../tools/loyal/calibrate.py)）**：
  - 折叠公式：$W_{\text{fold}} = W H_{1024} S$（$S = \operatorname{diag}(\pm 1)$ 在 Hadamard **之后**）。
  - **数学退化性**：由于对称三值集合 $\{-1, 0, +1\}$ 对正负号翻转完全不变，后置符号 $S$ 在校准和训练中被直接吸收进三值码字 $q \leftarrow q \cdot S$（见 `calibrate.py` 第 86、106 行）。这意味着 Hadamard 变换**之前没有任何随机符号打散**——若原始权重或激活中存在两个符号相干的强离群通道，它们会在 Sylvester Walsh 基上发生建设性叠加，形成旋转后依然突出的局部峰值。
- **Puli 1.0 / 1.5 前置通道缩放（`chat.py` / `muse-glimmer.cpp`）**：
  - 推理路径：$z = (x \odot d)\, H_{512}$，$y = (z B^T) \odot r$。
  - 权重目标基底：$W_{\text{rot}} = (W \operatorname{diag}(d)^{-1})\, H_{512}$，对应激活二阶矩变换为 $\Sigma_{\text{rot}} = H_{512} \operatorname{diag}(d)\, \Sigma_X \operatorname{diag}(d)\, H_{512}$。
  - **跨层实测三大发现**（见 [sample.py](sample.py) 与 [sample.txt](sample.txt)，抽样第 0、25、51 层全部 8 个投影的 `.d` 张量）：
    1. **同输入组 100% 共享随机正负号**：在两代模型的第 0、25、51 层中，`q_proj / k_proj / v_proj / self_attn.gate_proj` 之间的 `sign(d)` 一致率均为 **`1.0000`**，`mlp.gate_proj` 与 `mlp.up_proj` 的 `sign(d)` 一致率也均为 **`1.0000`**。前置随机符号承担了 QuIP# / SpinQuant 式的非相干化（Incoherence Processing）作用。
    2. **逐投影独立但高度相关的非单位幅度**：同输入组不同矩阵的 `|d|` 并不相等（`q vs k equal = False`），但相关系数高达 **`0.60–0.99`**（`ffn_gate` vs `ffn_up` 达 `0.93–0.97`）。由旋转域各向同性量化噪声下的激活输出误差界：
       $$
       \mathbb{E}\big[\|(W - \widehat{W})x\|_2^2\big] \propto \|W D^{-1}\|_F^2 \cdot \operatorname{Tr}(D \Sigma_X D) = \left(\sum_{j=1}^K \frac{\|W_{:,j}\|_2^2}{d_j^2}\right)\left(\sum_{j=1}^K d_j^2 \Sigma_{X,jj}\right) \ge \left(\sum_{j=1}^K \|W_{:,j}\|_2 \sqrt{\Sigma_{X,jj}}\right)^2
       $$
       根据 **Cauchy-Schwarz 不等式**，理论最优幅度恰为 $|d_j|^* \propto \sqrt{\text{RMS}(W_{:,j}) / \text{RMS}(X_j)}$：共享分母 $\text{RMS}(X_j)^{-1/2}$ 压制激活离群通道并解释了兄弟投影间的强相关性，分子 $\text{RMS}(W_{:,j})^{1/2}$ 均衡权重列范数并解释了逐矩阵差异。
    3. **Puli 1.5 并未将 `|d|` 硬截断在 2.0**：仅看第 0 层 `q_proj` 会看到 $\max|d|$ 从初版 `23.156` 变为 1.5 版 `2.002`，但跨投影核验表明 Puli 1.5 第 0 层 `mlp.down_proj` 的 $\max|d|$ 达 **`11.297`**，第 25、51 层 `self_attn.o_proj` 分别达 **`6.141`** 和 **`7.578`**。变化源于 Muse Glimmer 1.0 → 1.5 底座自身离群通道位置迁移，而非截断阈值设为 2。
- **Asteria-Flux 独有优势与融合机会**：
  - Asteria 已在 [calibrate.py](../../tools/loyal/calibrate.py) 中实现了 **`REORDER=balanced` SwiGLU 中间通道均衡重排**（按激活均方排序后交错分配到不同 Hadamard 块，零推理开销），而 Puli 未做通道重排、完全依赖 `down_proj.d`（$\max|d|=11.3$）硬抗 SwiGLU 离群值。
  - Puli 因逐矩阵 `d` 不同，每层必须做 **8 次** `d` 乘法与 **8 次** `H512`；若 Asteria 采用**按输入组共享的 $d_{\text{shared}} = \pm \text{RMS}(X_j)^{-1/2}$**，不仅每层只需 **4 次** FWHT，还能把 `attn` 组和 `mlp` 组的 $|d|$（乃至符号，或仅保留幅度进 RMSNorm、符号走前置 FWHT）直接融合进 `input_layernorm`、`post_attention_layernorm` 与 GDN `ssm_norm` 中。

---

### 3. Kernel 与存储布局：三端实现剖析与 NPU 启示

#### （1）四种存储布局位宽精确对比

| 存储格式 | 块大小 | 三值码区 | 幅度/增益元数据 | 块内有效位宽 | 矩阵级附加参数 |
|---|---:|---|---|---:|---|
| **Asteria / GGML `TQ1_0`** | 256 | `qs[48] + qh[4]` = 52 B | `FP16 d` = 2 B | **1.6875 bpw**（54 B） | GGUF Header 共享宽度符号表 |
| **Prism `PTQ1_0`**（Bonsai 参考） | 128 | 26 B 三进制打包 | `FP16 d` = 2 B | **1.7500 bpw**（28 B） | Header 符号表 |
| **Puli 原生 `.st`** | 矩阵连续 | `ceil(M*K / 5)` B（5 trits/B） | `U8 s` (2 B/256) + `2b g` (4 B/256) | **1.7875 bpw**（渐近） | 每矩阵 `r` (`FP16[M]`) + `d` (`FP16[K]`) |
| **Puli GGUF `TQ1_G`（type 144）** | 256 | `qs[48] + qh[4]` = **52 B（与 `TQ1_0` 完全同序）** | `g[4]` (4 B) + `s[2]` (2 B) = 6 B | **1.8125 bpw**（58 B） | 每矩阵 `in_scale` (`F32/F16[K]`), `out_scale` (`[M]`), 每层 `hadamard` (`[512,512]`) |
| **Puli MLX 运行时常驻内存** | 256 | `uint32[16]` = 64 B（2-bit IEEE-754 位掩码重编码） | 预解码 `FP16 s[2]` (4 B) + `g[4]` (4 B) | **2.2500 bpw**（72 B） | 常驻 `FP32 r[M]` + `FP32 d[K]` |

**迁移至 Qwen3.8-27B 的精确体积账本**：
本地 `output/loyal6/student.gguf`（`6,163,839,520 B` $\approx 6.16\text{ GB}$）包含 400 个 `TQ1_0` 张量，共 `24,326,963,200` 个三值权重（`95,027,200` 个 256 块，块数据 `5,131,468,800 B`）：
- 若仅将 `1×FP16/256` 替换为 `2×Log8/256`：块数据字节 **0 增长**，仅新增每矩阵 `out_scale`（FP16 约 **4.95 MB**）；
- 若全面升级为 `TQ1_G`（新增 `4 B / 256` 的 Gain）：块数据增加 `95,027,200 × 4 = 380,108,800 B`（**+380.11 MB**）；若每矩阵独立存 FP16 `in_scale` + `out_scale` 再增 **13.60 MB**（若按输入组共享 `in_scale` 则仅增 **8.55 MB**），总文件约 **6.56 GB**（比 BF16 53.81 GB 仍压缩 **87.8%**）。

#### （2）四套推理内核核心技巧对比

| 内核路径 | 短序列 / 解码（Mat-Vec）设计 | 预填充 / 批处理（Mat-Mat）策略 | 关键指令技巧与局限 |
|---|---|---|---|
| **Asteria 现用 `llama.cpp` CUDA `TQ1_0`**（`llama-cpp-explicit-post.patch`） | `ne11 <= 8` 时走专用 `mul_mat_vec_tq1_0`：每 warp 32 lane 无空闲，每 lane 负责块内 8 个三值（`((uint16_t)(b * 3^n) * 3) >> 8` 无除法解三进制），单次加载激活复用于 `rpw`（1 或 2）行 | `ne11 > 8` 时调用 `dequantize_block_tq1_0` 展开后交由 **cuBLAS**（实测 A100 在并发 8→12 路时总吞吐从 `103.6` 跌至 `60.2 tok/s`） | 已验证 CUDA 高效解码；若改 `TQ1_G`，需将每 lane 跨 `32n+lane` 的累加改为按 16 项子块归约或先乘寄存器查表 Gain |
| **Puli CUDA Triton**（[`packed_ops.py`](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/packed_ops.py)） | 仅当 `x.numel() == K`（**严格单 token `batch=1`**）走 `_mv`：每输出行 1 个 program，512 项一轮，现场整数整除 `/1,/3,/9,/27,/81`、`tl.exp2` 与三元选择 `tl.where` | **只要 token 数 > 1**，立即走 `_expand` 将整张矩阵展开为 BF16/FP16（峰值多占单矩阵显存）再调 `F.linear`；`x * d` 与稠密 `@ had(512)` 在 PyTorch 侧独立执行 | 原型极其精简（47 行），但 `batch=2..8` 即退化为整矩阵展开，且未做 FWHT 融合，**不适合直接作为生产内核** |
| **Puli MLX / Apple Metal**（[`puli_mlx.py`](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/puli_mlx.py)） | **极具借鉴价值**：① 加载时将 5-trit 字节转为 2-bit 重编码；② `W <= 8` token 时，`rot512` 单内核用 **3 级 Radix-8（$8^3=512$）共享内存蝶形变换**融合 `x*d`、FWHT、$1/\sqrt{512}$ 缩放与奇偶重排；③ `tern_fast` 用 **`uint2(w<<2k, w<<(2k+2)) & 0xC000C000u`** 直接按位重解释为 IEEE-754 `half4` 的 **`{0.0h, +2.0h, -2.0h}`**，零类型转换指令完成点积，末尾 `r[row] * 0.5f` 消去因子 2 | `W > 8` token 时逐层按需调用 `tern_ex` 展开单矩阵至 FP16 后执行 GEMM，每层结束 `mx.eval` 立即释放，M5 Max 峰值内存仅 9.6 GB，生成 54 tok/s | **`0xC000` FP16 符号+最高指数位直映技巧**与 **3×Radix-8 融合 FWHT+重排**非常精妙，可直接启发 GPU/NPU Vector 单元无查表解码 |
| **Puli `llama.cpp` `TQ1_G` 补丁**（`llama.cpp-puli-tq1g.patch`） | **CPU AVX2 (`ggml_vec_dot_tq1_g_q8_K`)**：沿用 `TQ1_0` 的 `_mm256_avg_epu8` 无乘法解出 `trit+1 ∈ {0,1,2}`，与 `Q8_K` 做 `_mm256_maddubs_epi16` + `_mm256_hadd_epi32` 得到 **16 个 16-weight 整数部分和**，直接减去 `Q8_K.bsums[16]` 消去 `+1` 偏移，再用 `_mm256_permutevar8x32_ps` 从单个寄存器 `gain4` 选出四档 Gain 相乘！<br>**Metal `mul_mv`**：每 threadgroup 预建 2.5 KB 共享内存 `256 -> half4 + half` 三值查表，8 线程协作处理 1 个 256 块 | Metal 提供 `dequantize_tq1_g` 接入通用 `mul_mm` 分块矩阵乘；**注意补丁未实现 CUDA 版 `TQ1_G` 内核**，且旋转图仅写在 `muse-glimmer.cpp` 中 | **AVX2 的 `Q8_K.bsums[16]` 对齐设计堪称教科书级**：`Q8_K` 原本就每 16 个激活存一个 `int16 bsum`，与 Puli 每 16 个权重一个 Gain **天然完美对齐**！ |

#### （3）对 Asteria-Flux 目标 NPU 的硬件协同评估

Asteria-Flux 的核心约束是**目标 NPU 不支持多维向量码本查表（如 `IQ1_S/M`），要求逐元素独立三值 + 规则分组缩放**（见 [ternary_mixed_quantization.md](../ternary_mixed_quantization.md)）：
1. **Puli 的 `TQ1_G` 完全满足「无向量码本」约束**：`q ∈ {-1, 0, +1}` 逐元素独立；推理时 `Log8` 可在加载阶段一次性转为 `FP16[M, K/128]`（与 `PTQ1_0` 完全同构，仅多占 2 B/256 常驻内存），而 `Gain` 并非多维向量码本，只是每 **16 个连续元素**共享的 4 选 1 标量乘子。
2. **NPU Cube / Vector 流水匹配度**：
   - 在 NPU 上，`16` 恰好是常见 INT8/FP16 SIMD 向量宽度（16×FP16 = 256-bit / 32B）与矩阵分块（如 16×16 fractal tile）的基础粒度！
   - 若 NPU 走「Vector/Load 单元在线反量化 → Cube FP16/INT8 GEMM」路径：可在加载/DMA 或 Vector 预处理中用 MLX 同款 `0xC000` 位掩码将 2-bit 三值直接映射为 FP16 `{0, ±2}`，每 16 个元素乘一次预融合的 `FP16 subblock_scale = r_i * exp2((s-128)/24) * Gain[g] * 0.5`（加载时即可将 `r, s, g` 三者离线合并为一个 `FP16 / 16` 有效子块尺度，或寄存器内 4 选 1 选择指令合成！）。
   - **重要推论**：哪怕 NPU 内核不想在运行时做 `Log8` 查表与 `2-bit Gain` 4 选 1，**磁盘/权重传输存 `TQ1_G`（1.8125 bpw），NPU 算子内部按 16 元素子块还原有效 FP16 尺度**，完全不需要任何多维码本随机访存（Gather/LUT）！

---

## 三、本地 Qwen3.8-27B 受控消融实验（权重误差 + 激活 Hessian 输出误差）

为了在同一底座上严格剥离每个组件的真实贡献，使用 [probe.py](probe.py) 读取本地 `output/loyal6/bf16.gguf` 的 6 个跨层代表矩阵（前 256 行：`blk.0.attn_qkv_gate` [GDN 线性注意力]、`blk.0.ffn_up`、`blk.0.ffn_down`、`blk.3.attn_q` [全注意力]、`blk.31.attn_q`、`blk.63.ffn_down`）以及 `output/loyal6/moments/` 中缓存的真实 BF16 校准激活二阶矩 $\Sigma_X$，同时评测：
- **归一化权重平方误差（Weight MSE）**：$100 \times \|W - \widehat{W}\|_F^2 / \|W\|_F^2$
- **激活感知输出平方误差（Act Hessian MSE）**：$100 \times \operatorname{Tr}((W - \widehat{W})\Sigma_X(W - \widehat{W})^T) / \operatorname{Tr}(W\Sigma_X W^T)$

完整原始输出见 [probe.txt](probe.txt)，6 个矩阵等权平均结果如下：

| 序号 | 量化与旋转方案 | 有效块位宽 | H1024 权重 MSE ↓ | H1024 激活输出 MSE ↓ | H512 权重 MSE ↓ | H512 激活输出 MSE ↓ | 关键对照结论 |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `g256 FP16`（固定 top-172，Asteria 初值基线） | 1.6875 bpw | 20.7634% | 29.9906% | 20.7716% | 29.5814% | 当前未校准起点（`blk.3.attn_q` 受激活离群通道拖累达 124.5%） |
| 2 | **`g256 FP16 + g16 Gain`**（固定 top-172） | 1.8125 bpw | **19.5720%** | 28.1443% | **19.5782%** | 27.2110% | **单独加 Gain 即降 1.1914 pp，占 `g128+Gain` 总降幅的 97.5%** |
| 3 | `g128 FP16`（固定 top-172，Bonsai 粒度） | 1.7500 bpw | 20.6524% | 29.7802% | 20.6607% | 29.3072% | 单纯将 Scale 从 256 缩至 128 仅降 0.1110 pp |
| 4 | `g128 Log8 + 行 FP16`（固定 top-172） | ~1.69 bpw | 20.6579% | 29.7457% | 20.6662% | 29.3476% | `Log8` 相对 `FP16` 损失仅 **0.0055 pp**，块内字节与 g256 持平 |
| 5 | `g128 FP16 + g16 Gain`（固定 top-172） | 1.8750 bpw | 19.5360% | 28.7623% | 19.5431% | 26.9802% | FP16 上界对照 |
| 6 | **`g128 Log8 + g16 Gain`**（固定 top-172，Puli 块） | 1.8125 bpw | **19.5416%** | 28.7791% | **19.5487%** | 27.0060% | 固定码字下权重误差相对下降 **5.88%** |
| 7 | `g256 FP16 + Hessian 尺度重拟合`（Asteria `fixed_topk`） | 1.6875 bpw | 24.1631% | **7.3436%** | 24.2532% | **7.5660%** | Asteria 现有固定码字激活校准基线 |
| 8 | **`g128 Log8 + Gain + Hessian 重拟合`**（固定 top-172） | 1.8125 bpw | 22.9044% | **6.3887%** | 22.9145% | **6.4956%** | 在激活校准下，Gain+Log8 使输出误差相对再降 **13.0%** |
| 9 | **`g128 Log8 + Gain + 动态非零联合量化`** | 1.8125 bpw | **16.8983%** | 24.7606% | **16.9078%** | 25.9206% | **权重误差骤降 2.64 pp（总相对降幅 18.6%）**，零占比自然收敛至 **43.99%** |
| 10 | **`g128 Log8 + Gain + 动态非零 + Hessian 重拟合`** | 1.8125 bpw | 19.7165% | **5.5409%** | 19.8025% | **5.5491%** | 激活输出误差相对方案 7 下降 **24.5%** |
| 11 | **`共享前置 d_shared + H512 + 动态 TQ1_G`** | 1.8125 bpw | — | — | 20.2303% | **6.2422%** | **无需矩阵求逆**，仅靠 $d_j=\pm\text{RMS}(X_j)^{-1/2}$ 即把输出误差从 25.92% 压至 6.24%（`blk.3.attn_q` 从 112.0% 降至 8.26%） |
| 12a | **`共享前置 d_shared + H512 + 动态 TQ1_G + Hessian 重拟合`** | 1.8125 bpw | — | — | 23.2582% | **4.3532%** | **推荐工程路线**：每层仅 4 次 FWHT、可融合进 RMSNorm，输出误差总降 **40.7%** |
| 12b | **`逐矩阵 d_CS + H512 + 动态 TQ1_G + Hessian 重拟合`** | 1.8125 bpw | — | — | 23.2326% | **4.3307%** | Puli 式逐矩阵 `d`（每层 8 次 FWHT），相对共享 `d_shared` 仅多降 **0.0225 pp** |

---

## 四、Asteria-Flux 代码级差距矩阵与落地路线建议

### 1. 现有模块兼容性与改造边界

| Asteria-Flux 模块 | 现有能力 | 引入 Puli 设计时的改造点与注意事项 |
|---|---|---|
| [asteria_flux/quantization/ternary.py](../../asteria_flux/quantization/ternary.py) | `GROUP=256, ACTIVE=172`；`pack_tq1 / unpack_tq1` 54 B 编解码 | **52 字节三值打包区 (`qs[48]+qh[4]`) 与 `TQ1_G` 100% 逐字节兼容**！只需新增 `pack_tq1_g / unpack_tq1_g`（尾部拼 `g[4] + s[2]` 共 58 B）及动态阈值联合搜索编码器 |
| [asteria_flux/quantization/calibration.py](../../asteria_flux/quantization/calibration.py) | ADMM 固定基数 `active=172` 投影 + `_refit` 跨组二阶矩岭回归求 `g256` Scale | ① 将 `_projection` 从硬 `topk(172)` 升级为软阈值 / 枚举四档 Gain 的近端算子（proximal operator minimizing $\frac{\rho}{2}\|u - a t\|_2^2$ over $g \in \{0..3\}, t \in \{-1,0,1\}^{16}$——**每 16 项子块枚举 4 档仅需 $O(4 \times 16)$ 精确全局最优，无需启发式！**）；② `_refit` 基向量从 `q` 换成 `q * Gain`，未知数从 `K/256` 变为 `K/128`（矩阵维度最大 `136×136`，Cholesky 耗时仍可忽略） |
| [asteria_flux/quantization/student.py](../../asteria_flux/quantization/student.py) | `TernaryLinear` + `_ScaleLinear`：冻结 `codes`，训练 FP32 `log_scale`，前向 `.exp().half()`，反向重算省 49 GB 显存 | **极易扩展**：保留重算骨架，将 `codes`（或 `codes * gain_lut[g]`）存为紧凑 buffer，训练 `g128` `log_scale` + 行参考 `log_ref`，前向模拟 `Log8` 量化 `round(24 * log2(s/r))`（STE 直通梯度）。注意 GDN `v_columns` 分组列映射需保证 16 项 Gain 子块与 128 项 Scale 组同属一个 V 头（`linear_value_head_dim = 128`，天然整除 128 和 16！） |
| [asteria_flux/models/qwen3_5/rotation.py](../../asteria_flux/models/qwen3_5/rotation.py) & [calibrate.py](../../tools/loyal/calibrate.py) | `PostRotation`（`W H S`）+ SwiGLU `REORDER=balanced` | **保留 `REORDER=balanced`**（零运行时成本压制 `down_proj` 离群值），将 `explicit-post` 升级为**前置按输入组共享 `d_shared` + Hadamard**。`attn`、`mlp` 与 48 层 GDN `ssm_out` 的幅度 $|d|$ 可直接乘入前置 `RMSNorm` 权重，仅需在前置 Hadamard 前乘一次共享 `±1` 符号 |
| [tools/loyal/export.py](../../tools/loyal/export.py) | 400 个投影全走 `TQ1_0`，`token_embd` `Q2_K`，`output` `Q3_K` | Qwen3.8-27B 仅有 **16 个全注意力层**含独立 `attn_k / attn_v`（每个 `1024 × 5120`，共 32 个小矩阵、仅 0.168B 参数！）。将其从三值提至 `Q4_0 / Q4_1` **仅增加约 58 MB**，即可复现 Puli 1.5 的全注意力 K/V 4-bit 保护，且无需拆分 48 层 GDN 合并 QKV |

### 2. 分阶段实验路线（按 ROI 与控制变量严格排序）

| 优先级 | 实验阶段 | 具体改动 | 预期收益与验收指标 |
|---|---|---|---|
| **P0（最高优先）** | **在 ADMM + QAD 主线引入 `g128 Log8 + g16 Gain` + 动态非零度** | 保持现有 `H1024` 与 `REORDER=balanced` 不变：① 在 ADMM 近端步用 4 档精确枚举替代 `top-172` 硬截断；② 在 `TernaryLinear` 中用 STE 训练 `g128 Log8` 尺度（先在 PyTorch 假量化下验证，无需立刻改 C++ 运行时） | 隔离测量块表示升级的纯精度收益：对比校准后 PPL、128 步 QAD 开发集 KL 及五项任务（IFEval / BFCL / Agent / GSM8K / When2Call）配对得分，预算仅 +380 MB |
| **P1（高优先）** | **前置组共享通道缩放 `d_shared` + 全注意力 16 层 K/V 4-bit 保护** | ① 将 `explicit-post` 改为前置随机符号 + RMSNorm 融合幅度缩放 $d_{\text{shared}} = \pm\text{RMS}(X_j)^{-1/2}$（仅 16 个全注意力 `o_proj` 与 64 个 `down_proj` 保留显式 `in_scale` 或仅用 `REORDER=balanced`）；② 独立对比 16 层 Full-Attn K/V 升为 4-bit（+58 MB）的长上下文与多轮工具稳定性 | 重点观测 `blk.3` 等含强激活离群通道层的输出误差下降，以及多轮 Agent 状态保持率与 IFEval 严格通过率 |
| **P1（探索项）** | **QAD 后期允许小比例离散码字 / Gain 翻转（对标 Puli `sustain`）** | 在 QAD 收敛后（如最后 32–64 步），基于累积权重伪梯度 $\sum \nabla_W \mathcal{L}$ 定期允许每块重选最优 Gain 档位与边界 1–2% 的三值码字 | 验证能否突破纯尺度蒸馏平台期（参考 Puli `sustain_0068 → 0072` 约 0.012% 码字翻转行为） |
| **P2（部署落地）** | **目标 NPU & CUDA `TQ1_G` 内核验证** | ① CUDA 侧在 `mul_mat_vec_tq1_0` 基础上扩展 16 项子块 Gain 乘子；② NPU 侧优先测试「磁盘 `TQ1_G` → 加载/Vector 阶段用 `0xC000` 位掩码 + 16 项融合 FP16 子块尺度 → Cube 计算」，并实测 `H512`（3×Radix-8）与 `H1024` 在 NPU Vector/Cube 上的真实延迟 | 只有 P0/P1 任务收益确立后才锁定二进制格式；以端到端逐位置 KL < 0.002、单路解码延迟与峰值内存完成最终部署签收 |

---

## 五、复现命令清单

在仓库根目录执行：

```bash
# 1. 远端 HTTP Range 抽样核验 Puli 30B 与 Puli 1.5 30B 第 0 层 Q 投影及第 0/25/51 层全部 .d 缩放（需联网，仅拉取约 12.5 MB 字节区间）
.venv/bin/python docs/puli/sample.py

# 2. 本地 Qwen3.8-27B BF16 权重 + 缓存激活二阶矩的 12 组受控消融（纯 CPU，约 65 秒）
OMP_NUM_THREADS=8 .venv/bin/python -m docs.puli.probe output/loyal6/bf16.gguf output/loyal6/moments

# 3. 回归现有旋转、校准、重排、学生重载与导出单元测试
OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q -rs tests/test_loyal.py -k 'post_rotation or independent_rotation or calibrated_tq1 or permuted_storage or student_reload or distilled_export'
```
