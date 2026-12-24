# Justin Classifier2 复现：统一报告

分支 `claude/fervent-allen-2jp1ct`。数据只用 `v1.8-relabeled`，Twinned 排除，Confidence 不使用，Split B 与 seed 专属 manifest 不变，88 reference / 56 test 理想图，确认 seed 430–461 **没有碰**。
Justin 的代码：`ymeng3/Quantum` commit `bc19e167586da25ac314b5aa7c116e8d48141723`（`upstream/` 与该 commit 逐字节一致）。
所有数字都能从 `results/` 下的原始 JSON 重算：`verify_numbers.py` → `results/verify_numbers.txt`（我已核对，和各汇总表一致）。

---

## 0. 做了什么 / 没做什么 / 估计 / 推断（先读这一节）

**已完成（实测）**
1. frozen classifier 的 convergence 研究（dev seed，只用训练量）：epoch 30/100/200/300/400。
2. 收敛修正后的 frozen classifier（300 epoch）A/B/C，32 个 discovery seed。
3. CPU 端到端 benchmark（A，dev seed 42，3 epoch；frozen+live augmentation，3 epoch）。
4. augmentation-bank（K=32）与 live augmentation 的对照（dev seed 42/79/123，**只做了 30 epoch**）。
5. 正式 active learning（300 epoch）：5 种策略（Random×5 重复、Uncertainty、Core-set、Cluster-Margin、Fisher D-optimal）× single-shot 与 sequential × 6 个 checkpoint（10–60）× 32 个 discovery seed，共 608 个 cell，全部通过结构检查。

**没有做**
- 端到端（encoder 一起训练）的 A/B/C：CPU 成本太高（见 §4），**还没有任何端到端结果**；Colab 脚本 `COLAB_END_TO_END.md` 已准备好，等你去 GPU 跑。
- 300 epoch 下的 live-augmentation 对照（太贵，见 §5）。
- SimCLR 预训练数据与本研究数据的重叠：**未知**（按你的要求没有调查）。

**估计（没有实测）**
- 端到端 32 seed 的 Colab 时间：见 `COLAB_END_TO_END.md`，是估计。
- 我之前推测"4 个单线程进程比 1 个 4 线程进程多 1.27× 吞吐"：未实测，不要引用。

**推断（不是实验结论）**
- 300 epoch 下每个缓存 view 被重复使用的次数是 30 epoch 的约 10 倍（这是算术：样本数 150,000 vs 15,000），所以 K=32 近似在 300 epoch 下可能比在 30 epoch 下更不准。**这没有被测**。

---

## 1. Justin 原版（30 epoch）frozen classifier 结果（32 个 discovery seed）

| 条件 | ideal-image accuracy | preference AUC |
|---|---|---|
| A（全部人工 pairwise） | 0.674 | 0.918 |
| B（无人工 pairwise，sampler 回落到约 85/15） | 0.772 | 0.881 |
| C（label 在 type 内打乱） | 0.539 | 0.841 |

同一 split 上的参照：SimCLR+logreg 0.891，ImageNet ResNet-18+logreg 0.947，fine-tuned SimCLR 0.805，fine-tuned ImageNet 0.940（均为 ideal accuracy 均值）。
两个额外对照（已记录）：
- B147（B 且每 epoch 147 个样本，只与 A 的 ideal-anchor 样本数相同；更新数 300，bad 样本约 22/epoch 对 A 的约 75）：acc 0.698 / AUC 0.875。它**没有**解决 A 与 B 的采样分布差异这个混淆。
- 100 epoch：A 0.746/0.936，B 0.766/0.887，C 0.582/0.871。100 epoch 同时改变了 cosine 周期（T_max=100）和更新数（3200）。

---

## 2. Convergence 研究（dev seed 42/79/123，只用训练 loss，没用任何测试指标）

判据在跑之前写在 `CONVERGENCE_CRITERION.md`：固定训练诊断样本（每个 label set 1500 个，来自 Justin 自己的 sampler，固定 RNG）；C1 = 相对下一档 epoch 的平均改善 <2%，C2 = 每个标注预算档 <4%；成本上限 E ≤ 300。

固定样本加权 loss（0.60 pairwise / 0.25 ideal / 0.15 bad），3 个 seed 平均：

| label set | E=30 | 100 | 200 | 300 | 400 |
|---|---|---|---|---|---|
| 0（只有初始） | .3116 | .2601 | .2330 | .2173 | .2072 |
| +10 | .3107 | .2630 | .2404 | .2260 | .2160 |
| +30 | .3416 | .2962 | .2727 | .2605 | .2535 |
| +60 | .3299 | .2808 | .2606 | .2509 | .2439 |
| 全 pool | .3409 | .3012 | .2823 | .2726 | .2663 |

对下一档的平均改善：30→100 14.3%，100→200 8.1%，200→300 4.9%，300→400 3.4%。**没有任何一档满足 C1/C2。**
- 每个 run 内最后 10% epoch 的 loss 变化只有 0.02–0.07%：每个 run 的"平台"其实是 lr→0 造成的，并不代表收敛；更长的 schedule 仍能继续降 loss。
- 分来源：pairwise 与 ideal loss 随 epoch 持续下降，**bad loss 反而略升**（0.447→0.465），说明几个目标之间有 trade-off。
- 梯度范数均值约 3–5，几乎每次更新都被 clip（max_norm 1.0）。

**按预先定的规则 + 成本上限，选 300 epoch**，并明确标注为"**在成本上限内没有收敛**"。它与 Justin 原版的**唯一差别**是 epoch 数（30→300），因此 cosine 周期和更新数（960→9600）也随之改变；其余全部不变。所有采集策略用同一个配方。

---

## 3. 收敛修正后的 frozen classifier（300 epoch，32 个 discovery seed）

| 条件 | ideal acc（30 ep → 100 → 300） | preference AUC（30 → 100 → 300） |
|---|---|---|
| A | .674 → .746 → **.743** | .918 → .936 → **.944** |
| B | .772 → .766 → **.789** | .881 → .887 → **.871** |
| C | .539 → .582 → **.650** | .841 → .871 → **.858** |

300 epoch 减 30 epoch（配对，bootstrap 95% CI，百分点）：A acc +6.9 [+5.0,+8.7]，AUC +2.6 [+2.1,+3.1]；B acc +1.7 [+0.1,+3.4]，AUC −1.0 [−2.0,−0.1]；C acc +11.2 [+9.2,+13.2]，AUC +1.7 [+0.2,+3.4]。

300 epoch 下的配对对比（`results/discovery_bank_300ep_summary.md`）：
- A−B：accuracy −4.6 [−5.8,−3.6]（A 在 0/29 个有差异的 seed 上更好；其余 3 个 seed 持平），AUC +7.3 [+6.0,+8.6]。
- A−C：accuracy +9.3 [+7.2,+11.3]，AUC +8.6 [+6.5,+10.7]。
- B−C：accuracy +13.9，AUC +1.3 [−0.3,+2.9]（不显著）。
- 每类准确率（A）：1×1 .56，c(6×2) .94，√13 .65，HTR .85；B：.70/.94/.67/.87；C：.56/.95/.27/.84。混淆矩阵见 summary 文件。
- 与其他分类器（ideal accuracy，配对）：A 比 SimCLR+logreg 低 14.8，比 ImageNet+logreg 低 20.4，比 fine-tuned ImageNet 低 19.7；与 fine-tuned SimCLR 无显著差（−6.2 [−12.5,+1.2]）。

**需要一直记住的限制**：B 与 A 的采样分布不同（B 没有 pairwise 池，sampler 回落到约 85/15 的 ideal/bad），B147 并没有消除这个混淆；所以 "A 的 accuracy 低于 B" 不能解释成"人工偏好标签有害"，也不能解释成因果。AUC 上 A>B 更清楚，但同样有这个混淆。C 低于 A，说明在这个配方下 label 内容确实有信息（accuracy +9.3，AUC +8.6）。

---

## 4. CPU 端到端 benchmark（实测，`results/cpu_benchmark/cpu_benchmark.json`）

机器：4 vCPU Intel Xeon 2.8 GHz，16 GB RAM（可用约 15 GB），无 GPU，torch 2.16 CPU。

| | 端到端 A | frozen + live augmentation |
|---|---|---|
| 每次更新 | 1.62 s | 0.77 s |
| 每 epoch | 51.7 s | 24.6 s |
| 30 epoch 一个 run | 25.9 分钟 | 12.3 分钟 |
| 32 seed 只跑 A | 13.9 小时 | 6.6 小时 |
| 32 seed 跑 A/B/C | 41.6 小时 | 19.9 小时 |
| 峰值内存 | 2.0 GB | 2.0 GB |
| CPU 利用率 | 3.9 核 | 3.9 核 |

- 数据读取每个 batch 0.097 s，约占端到端一步的 6%：**不是瓶颈**，瓶颈是 ResNet 前向+反向。
- 线程数：端到端每次更新 5.12 / 2.66 / 1.65 s（1/2/4 线程）；frozen+live 1.56 / 0.87 / 0.76 s。
- 只做了数学上不变的工程优化（缓存字符串查找），改前改后 30 epoch 的 loss 逐位一致。没有缩小图片、减少增强、减少样本、冻结层或改架构。
- **结论**：端到端在 CPU 上：只跑 A 约 13.9 小时，A/B/C 约 41.6 小时（两者都是由 3 epoch 实测外推到 30 epoch/32 seed 的估计），会和 frozen/AL 实验争抢 CPU，所以**不在 CPU 上做**，留给 Colab。

---

## 5. augmentation-bank（K=32）与 live augmentation 对照（`results/bank_validation_summary.md`）

设置：dev seed 42/79/123，条件 A 的训练行，frozen encoder（BatchNorm 全程 eval），Justin 原版 30 epoch 配方；bank 与 live 各用两个训练 seed（s 与 s+1000）训练，这样可以把 bank-vs-live 的差别和"同一方法换训练 seed"的波动放在一起比。
- **encoder 完全没变**：live 的每个 run 里，整个 encoder（含 BatchNorm running stats）与 checkpoint 的最大绝对差 = 0.0。
- 结果（bank − live，3 个 seed 平均，括号为各 seed 范围；对比项是同一方法换训练 seed 的平均绝对差）：

| 指标 | bank−live | 同一方法换 seed 的波动 |
|---|---|---|
| ideal accuracy | 0.0000（−0.0089…+0.0089） | 0.0238 |
| preference AUC | +0.0033（0…+0.0091） | 0.0106 |
| 训练 loss（最后 5 epoch） | −0.0016（−0.0051…+0.0051） | 0.0071 |
| 固定诊断样本 loss | +0.0031（−0.0052…+0.0139） | 0.0081 |

- 56 张测试图预测一致率：bank vs live 0.911–1.000；bank vs bank（两个训练 seed）0.821–1.000；live vs live 0.875–1.000。
- **这不是等价性证明**：只有 3 个 seed、只测了 30 epoch、没有做等价性检验；其中一个指标（seed 79 的固定样本 loss 差 +0.0139）超过了对应的训练 seed 波动（0.0024–0.0061）。所能说的只是：在这 3 个 seed 上，没看到 bank 与 live 之间有大于训练 seed 波动的系统差别。
- **未测**：300 epoch 下的差别（见 §0 推断）；discovery seed 上的对照（live 30 epoch 一个 run 约 50 分钟，32 seed×A 已不划算）。

---

## 6. 最后一轮 active learning（300 epoch，frozen encoder）

正式运行前的检查（都在 300 epoch 配方下重做）：
- `al_preflight.py consistency`：vendored 文件与 commit 一致；适配器调用的是未修改的 `U.train`；bank 的 clean 特征与框架 encoder、Justin encoder 的特征最大差 0.0，权重完全相同；dropout 0.1、AdamW/cosine/clip/batch 常量都在训练源码里。
- candidate-label masking：72/72 通过（打乱/翻转所有未揭示 pool 判断的结果后，4 种策略的选择不变；正控：翻转已揭示标签会改变 Uncertainty/Fisher/Cluster-Margin 的选择，Core-set 不依赖标签故不变）。
- leakage（路径+SHA-256，35 个 seed）：`results/leakage_audit_all_seeds.md`；SHA 重复的训练判断在所有策略中统一剔除，split 不变。
- cell 检查（32 个 seed 全部）：budget 数、选择不重复且在 pool 内、sequential 嵌套、n_training = 初始+budget、更新数 = 9600、初始/pool 大小与 manifest 一致：**无问题**；32 个 manifest 与 30 epoch 运行的 manifest 完全一致（split/初始集/pool 相同）。
- 每个 fit 都从头训练；Random 5 个重复；judgment 级别采集；6 个 checkpoint 10–60；统计与原来一致（按 seed 配对、bootstrap 95% CI、Holm 校正 4 个策略）。
- 实际耗时：每个 fit 约 64–67 s（4 个进程并行时），每个 seed 约 2.2–2.3 小时（7936–8358 s），4 个进程并行，从 20:57 到 14:12，总共约 17 小时。

"AUBC" 在这里 = 6 个 checkpoint 数值**算术平均**的差（不是梯形面积）。下表为相对 Random（5 个重复的均值）的预算平均差，百分点，[95% CI]（Holm p）：

**sequential，ideal-image accuracy**

| 策略 | 30 epoch（原版） | 300 epoch（修正后） |
|---|---|---|
| Uncertainty | −3.7 [−4.9,−2.6] (<0.001) | −2.3 [−3.4,−1.3] (0.001) |
| Core-set | −1.1 [−1.9,−0.4] (0.017) | +0.0 [−0.9,+0.9] (1.000) |
| Cluster-Margin | −2.3 [−3.5,−1.2] (0.002) | −1.5 [−2.6,−0.4] (0.045) |
| Fisher D-opt | +0.4 [−0.6,+1.5] (0.429) | +0.0 [−0.8,+0.8] (1.000) |

**single-shot，ideal-image accuracy**

| 策略 | 30 epoch | 300 epoch |
|---|---|---|
| Uncertainty | −4.3 [−5.5,−3.2] (<0.001) | −3.1 [−4.4,−1.8] (<0.001) |
| Core-set | −1.2 [−2.4,−0.2] (0.078) | −0.1 [−1.0,+0.8] (0.883) |
| Cluster-Margin | −4.2 [−5.2,−3.2] (<0.001) | −2.9 [−4.0,−1.9] (<0.001) |
| Fisher D-opt | +0.5 [−0.4,+1.6] (0.316) | +0.5 [−0.2,+1.3] (0.407) |

**preference AUC（decisive test pairs）**

| 策略 | sequential 30 ep | sequential 300 ep | single 30 ep | single 300 ep |
|---|---|---|---|---|
| Uncertainty | −0.6 (0.393) | −1.3 [−2.2,−0.5] (0.015) | −0.4 (0.457) | −2.0 [−3.0,−1.2] (0.001) |
| Core-set | +0.4 (0.393) | +0.4 (0.813) | +0.5 (0.367) | +0.1 (0.844) |
| Cluster-Margin | +0.5 (0.087) | −0.4 (0.813) | +0.3 (0.457) | −0.8 (0.099) |
| Fisher D-opt | +0.1 (0.488) | +0.2 (0.813) | +0.4 (0.206) | +0.4 (0.261) |

绝对水平（均值，32 seed）：Random ideal accuracy 在 10 → 60 个 budget：30 epoch 0.648 → 0.664（sequential）/ 0.641 → 0.670（single）；300 epoch 0.721 → 0.732 / 0.722 → 0.732。仅初始集：30 epoch 0.641，300 epoch 0.725。
完整表（含各 checkpoint、labels-saved）：`results/al_recipe_comparison.md`，以及 `code/active_learning_studies/pair_disjoint_not_image_disjoint/results/relabeled_v18_justin_frozen_al_300ep/analysis_{sequential,single}/`。

读法（只陈述数据）：
- 没有任何策略在 ideal accuracy 上显著优于 Random；Uncertainty 和 Cluster-Margin 在两种配方下都显著**低于** Random；Core-set 在 30 epoch 下略低，300 epoch 下与 Random 无差别；Fisher 在两种配方下都与 Random 无差别。
- 配方改为 300 epoch 后，Random 的绝对水平明显升高（ideal accuracy +7 个点左右），但策略相对 Random 的差别基本是"变小或不变"，没有出现哪个策略翻身。
- Uncertainty 在 AUC 上，300 epoch 下比 30 epoch 下更差（差距变大了）。
- 300 epoch 的固定集训练 loss 随 budget 增加会略升（0.232 → 0.256，最后 5 epoch 平均）：同时 pairwise 部分的 loss 也从 0.170 升到 0.221；我的推断是 budget 越大、pairwise 判断越多，这部分越难压低，但没有专门检验。

---

## 7. 端到端 classifier A/B/C

**没有结果。** CPU 估计成本过高（§4），按你的要求不在 CPU 上做。Colab 版本已准备好、可断点续跑、每次存到 Google Drive：`COLAB_END_TO_END.md`。（按你的说明，不需要把所有 AL 策略都用端到端重跑。）

---

## 8. 剩余的限制与未决问题

1. **300 epoch 在成本上限内没有收敛**（300→400 仍有 3.4% 的改善；bad loss 反向变差）。这是封顶选择，不是收敛证明。
2. K=32 augmentation bank 是近似：30 epoch 下在 3 个 dev seed 上没看到超出训练 seed 波动的差异，但这不是等价性证明，且 **300 epoch 下没有对照**。
3. 端到端没有结果（需要你的 Colab）。
4. SimCLR 预训练数据与本研究数据的重叠：**未知**。
5. A 与 B 的采样分布不同、B147 不能解决这个混淆：所有 A vs B 的比较都不能解释成因果。
6. 更早的非 Justin frozen-head 研究（35 个 seed 里 13 个）存在 ≤4 个判断的 SHA 重复泄漏、≤2 张 bad 图与 held-out pair 重叠；那些研究**没有**重跑，也没有量化它们的影响。Justin 的运行已经过滤。
7. 确认 seed 430–461 没有使用；如果之后要用，需要你明确授权。
8. `justin_style_check.py`（我早期的重新实现）已被取代，从未产出结果。

## 9. 文件

- 汇总：`results/discovery_bank_summary.md`（30 ep）、`discovery_bank_100ep_summary.md`、`discovery_bank_300ep_summary.md`、`classifier_recipe_comparison.md`、`extra_controls_comparison.md`
- 收敛：`CONVERGENCE_CRITERION.md`、`results/convergence_decision_through_400.md`、`results/convergence_dev/`
- CPU：`results/cpu_benchmark/cpu_benchmark.json`
- bank 对照：`results/bank_validation_dev/`、`results/bank_validation_summary.md`
- AL：`JUSTIN_AL_ANALYSIS_PLAN.md`（正式运行前写定）、`results/al_recipe_comparison.md`、`launch_al300.sh`、`verify_numbers.py`
