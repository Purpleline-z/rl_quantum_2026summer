# Status of this protocol on the relabeled data (updated after the runs)

This section supersedes the data-intake and stage text below where they differ. Results: `paper/results_overview.md`.

| Stage | What was done | Where |
|---|---|---|
| 0 Data freeze | `v1.8-relabeled` (80 changed outcomes, `paper/data_notes.md`); SHA-256 identity audit for seeds 42, 79, 123, 202, 303, 400-461 (all passed) | `results/relabeled_v18/data_freeze/` |
| 1 Statistics | 521 judgments, 168 pair groups, 284 images; answers 1/2/tie/n-a = 113/135/107/166 | `paper/data_notes.md` |
| 2 Convergence (before any comparison) | Training-loss rule, development seeds 42/79/123: lr 3e-3, 3000 full-batch steps for all strategies and budgets; re-checked for ImageNet features | `convergence_check.py`, `results/relabeled_v18_convergence`, `results/imagenet_convergence` |
| 3 Endpoint check | anchors only / initial only / all pool / shuffled labels, per seed, both endpoints | `relabeled_main_study.py` (`RELABELED_CONDITIONS=1`) |
| 4 Hyper-parameters | none tuned on held-out data; no validation set (88 reference / 56 test ideal images) | `results/relabeled_v18/schedule.json` |
| 5 Strategy checks | 266 unit tests pass; Random replicate 1 vs 0; composition of selected judgments | `analysis/summary.md`, `selected_judgments_composition.csv` |
| 6 Freeze | recipe committed before the main run; confirmation hypotheses committed before the confirmation seeds | `paper/relabeled_v18_confirmation_preregistration.md` |
| 7 Main | judgment unit, sequential rounds of 10, budgets 10..60, split B, strategies Random(x2), Uncertainty, Core-set, Cluster-Margin, Fisher D-optimal; discovery seeds 202, 303, 400-429; confirmation seeds 430-461 | `results/relabeled_v18_main`, `..._confirm`, `..._pooled` |
| 7b Secondary | single-shot acquisition (in progress when written; see overview), ImageNet-feature repeat (16 seeds) | `results/relabeled_v18_single`, `..._imagenet` |
| 9 Baselines | frozen features (SimCLR, ImageNet ResNet-18/50, ViT-B/16, random ResNet, pixels, peak profile) x (1-NN, 5-NN, logistic regression, prototype) on 32 seeds; fine-tuning ResNet-18 (ImageNet / SimCLR / random init) on 32 seeds and ViT-B/16 on 4 seeds | `classification_baselines/results/relabeled_v18_*` |
| 8 Analysis | paired by seed, Holm, bootstrap CIs, area under the budget curve | `analyze_relabeled.py` |

Deviations from the text below: no validation images (Justin's pipeline as recorded has none; Kottke et al. 2017 argue a tuning hold-out is invalid unless its labels count in the budget); single-shot was run after the sequential main study; ViT-B/16 fine-tuning only on 4 of 32 seeds (CPU time).

---

# 实验协议:重标数据上的主动学习策略比较

状态:草案(第二版)。新数据尚未入库,未预注册,尚未运行任何东西。
旧实验全部作废,不做新旧对比。Twinned(2×1) 继续排除。
"仓库现状"只对我读过的文件负责,标"未核对"的是没读过的。

## 0. 主线

一次实验是一次测量。"策略 A 比 B 好"要成立,须依次满足四个条件,前一个不成立,后面的结果没有意义:

| 条件 | 含义 | 阶段 |
|---|---|---|
| I. 仪器有效 | 数据和终点指标测的是想测的东西 | S1–S4 |
| II. 噪声小于效应 | 训练已收敛,结果的不确定性已知 | S5, S7 |
| III. 比较受控 | 各策略数据、训练协议、调参预算对等;实现正确 | S6, S8 |
| IV. 推断事先规定 | 假设、检验、多重校正、停止规则在看结果前固定;测试集只开一次 | S9–S11 |

阶段之间是关卡,顺序为 S2→S3→S4→S5→S6→S8→冻结→S9→S10。
S2–S8 用开发 seed,S9–S10 用确认 seed,两组互不相交。

**single-shot 是基本单元**:用初始 10 个 pair group 训出 acquisition 模型,一次性选满预算 B,再训 final 模型。收敛检查(S5)、调参(S6)、主比较(S9)都先在 single-shot 下做。序贯(多轮重训)是次要条件,有算力余量再做。

## S1. 研究问题与估计量

- 问:single-shot、固定标签预算 B 下,策略 s 相对 Random 在 held-out 终点指标上的配对差异 Δ_s(B) 是多少?
- 推断总体:同一批图像和 pair 的重采样划分,不是新的生长实验。论文里要这样写。
- 主终点、次终点、预算集合、策略集合,在看新数据结果之前定下来。
- 依据:Bouthillier et al. 2021 把数据划分、初始化、超参选择都列为方差来源,总体须说明随机化了哪些。
- 注意:旧探索中 ideal 图类型准确率被 reference anchor 饱和,是否仍如此要在 S4 在新数据上重新判定,不沿用。

## S2. 新数据描述性审计

只看新文件本身,不引用旧标签。
1. 行数、labeler 分布、各类型行数、`Winner` 分布(含 `not_apply`、`tie` 占比)、`Confidence` 分布。
2. 重复行:同一 (image1, image2, type) 出现多次时,是否标签冲突;冲突率可作为标注噪声的粗略上限。没有重复就不做。
3. 数据哈希入档(freeze manifest)。
- 通过标准:审计表归档;此后数据处理选择不得依赖任何 test 结果。
- 仓库现状:没有这个脚本。需要新写,量很小。

## S3. 划分与泄漏控制

- 对每张图算 SHA-256;每个唯一 ideal 身份只归 reference、validation、outer-test 之一;含 outer-test 身份的 pair 行、trajectory 行、negative anchor 全部剔除;以 pair group 为划分单位;outer test 封存。
- 通过标准:所有 overlap 审计字段为 0,否则该 run 失败。
- 仓库现状:已实现(`pairwise_active_learning_pipeline.py`、`generate_data_freeze_manifest.py`)。若新数据只改标签不改图像,划分逻辑复用,但要在新数据上重跑 manifest。

## S4. 终点资格与基线

在新数据上、用开发 seed:
1. 平凡基线:类先验 / 多数类。
2. 零 pair 标签(仅 anchor)、仅 pair、两者合用。
3. 标签置换零检验:打乱训练标签,指标应回到随机水平;没回去说明流水线有泄漏。
4. 全池(用全部候选 pair)作为学习曲线上界。
- 终点资格准则(事先定):全池表现减零标签表现,须大于 k 倍 seed 间标准差(k 在预注册时取定),否则该终点不能当主终点。
- 仓库现状:anchor-only 与 pair-only 的做法在旧代码里有;冻结 SimCLR 的 1-NN 基线脚本有(`compute_frozen_encoder_nearest_neighbour_baseline.py`);置换零检验与全池上界未核对。

## S5. 训练协议有效性(在 single-shot 下做)

- 固定训练集 = 初始 10 个 group + 一个与策略无关的 Random 批次(大小为 B),训练一次。
1. 过拟合小集:极小训练集上训练 loss 须能降到接近 0,降不下去说明实现有问题。这是通用调试做法,我没有为它核实具体出处。
2. 训练长度用优化器更新步数参数化,不用 epoch。按 epoch 时,更新步数随数据量变化,预算越大训得越多。
3. 对每个预算 B、每个开发 seed、多个初始化:逐步记录训练 loss 与 validation 指标,定义平台期(验证指标滑动平均的相对变化小于 ε 且持续 k 次检查,训练 loss 同样)。
4. 取首次达到平台期的步数乘以安全系数作为该预算的训练长度,所有策略共用。
- 依据:Google Tuning Playbook 区分"非算力受限"与"算力受限"两种情形;非算力受限时目标是训到继续训练收益很小为止([Playbook](https://github.com/google-research/tuning_playbook))。这里数据极小,属于前者。
- 通过标准:每个 (B, seed, 初始化) 在选定步数前已到平台;初始化间标准差已报告。
- 仓库现状:`resumable_model_training.py` 存逐 epoch 训练 loss 和验证准确率;`train()` 返回全程平均 loss,不是末段 loss;没有平台期判据;`max_optimizer_updates` 参数已存在,可直接用于固定更新步数(`pairwise_active_learning_pipeline.py:403`)。

## S6. 超参选择

- 对 (学习率, 步数) 做网格;只用 validation 指标选;所有策略用同一网格、同一选择规则;选择用的 seed 与最终评估的 seed 不相交。
- 依据:比较的是策略,不是谁调得更好。Dodge et al. 2019 指出不报告调参预算,模型排名可能随预算反转([Show Your Work](https://arxiv.org/abs/1909.03004));Bouthillier et al. 2021 估计超参优化引入的方差与权重初始化相当([Accounting for Variance](https://arxiv.org/abs/2103.03098))。
- 做法:调参用与策略无关的 Random 批次(即 S5 的训练集);另用第二组 (学习率, 步数) 重跑主比较,报告结论是否改变。
- 取舍:Munjal et al. 2022 对每个 AL 轮次重新调参([论文](https://arxiv.org/abs/2002.09564))。这里数据太小、算力有限,采用"策略无关调参加敏感性分析",要写进局限。

## S7. 算力预算与 seed 数

不做先验功效分析。seed 数由算力决定,而不是由效应量反推。

**已知约束**:Colab GPU 和云端 CPU 都有约 5 小时的额度。

**可参考的耗时记录**(旧仓库,未在新数据上重测):
- 冻结 head 的 judgment-unit 研究:约 5.5 分钟 / seed / 划分,单线程(`JUDGMENT_UNIT_RETUNED_RESULTS.md`)。
- 端到端微调:60 个 cell 约 30–50 分钟 / 每个 Colab 账号(`COLAB_FIXED_3_VS_30_EPOCH_SINGLE_SHOT_COMMANDS.md`)。
- 本机:4 核、15 GB 内存。

**规则**(事先固定,避免按结果停止):
1. 先在新数据上实测一个 seed 的耗时,再据此定 n_max,写入预注册。
2. seed 按固定顺序编号。seed 优先调度:先跑完 seed 1 的全部策略和预算,再跑 seed 2。额度随时用完,已完成的 seed 仍是完整的配对区块。
3. 每个 cell 一个 JSON,可续跑(沿用仓库现有的断点续跑方式)。
4. 停止由算力决定,不由显著性决定。分析时只用"所有策略都已完成"的 seed,并如实报告 n。
5. 优先级:S5→S6→S8→S9(single-shot,冻结 head)→稳健性→序贯→端到端微调。额度不够就从后往前砍。
6. 事后敏感性陈述(不改变运行):用观测到的配对标准差,报告当前 n 下置信区间的半宽,即"这个 n 能区分多大的差异"。论文里照实写,不夸大。
7. seed 重采样的是同一批数据,seed 增多只能让划分方差估得更准,不能替代新数据。

## S8. 策略实现验证

在看任何策略比较结果之前完成,用来回答"实现有没有 bug"。
1. 单元性质:每个策略的定义性质(Uncertainty 选预测接近 0.5 的,Core-set 选覆盖最远的)。
2. Random 对 Random(不同选择种子):配对差异应在 0 附近,不显著。
3. 满池恒等:B 等于整个候选池时,所有策略训练数据完全相同,指标必须一致。
4. 合成数据:在真值已知的 Bradley–Terry 合成基准上,有信息量的策略应优于 Random。
5. 人工抽查:导出各策略选中的 pair ID,逐个策略看。
- 仓库现状:`code_behavior_tests/` 有 `test_new_pair_strategies.py`、`test_selection_benchmark.py`、`test_graph_strategies.py` 等;`synthetic_bt_benchmark.py`、`analyze_selected_pairs.py` 存在。它们具体覆盖了上面哪几条我没有逐个核对。

## S9. 主比较(确认阶段,single-shot)

- 设计:按 seed 配对(同划分、同初始集、同候选池、同训练协议);因子为 策略 × 预算。序贯条件作为次要。
- 公平性:预算以 judgment 计数;另设"固定更新步数"对照,把"选得好"与"训得多"分开。
  固定:测试集与各分区、初始集、候选池、辅助数据(reference、bad image)、超参。
  允许变:被选中的 pair(这是被比较的变量)。
- 主指标:事先指定一个汇总量(例如预算曲线下面积),以限制检验个数。
- 检验:配对 Wilcoxon 或配对 t;多个策略对比 Random 用 Holm 校正。多重比较依据 Demšar 2006([论文](https://www.jmlr.org/papers/v7/demsar06a.html))。
- 报告:所有策略、所有预算的效应量及 bootstrap 置信区间,不只报显著的。

## S10. 一次性测试评估与稳健性

- outer test 只在 S6 冻结后解封一次。
- 稳健性:第二组训练协议;(算力允许时)序贯条件;端到端微调作次要实验且固定更新步数。
- 局限:AL 文献反复报告相对 Random 的收益依赖训练细节、模型和任务,不稳定。见 Lowell et al. 2019([论文](https://arxiv.org/abs/1807.04801))、Mittal et al. 2019([论文](https://arxiv.org/abs/1912.05361))、Munjal et al. 2022。本文结论只对这份数据、这个编码器、这个训练协议成立。

## S11. 记录

- 按 Dodge 2019 的清单记录:搜索空间、选择准则、试验次数、seed、算力。
- 偏离日志:与预注册不一致的每一处及原因。
- 每个论文数字对应一个保存的产物。

## 开放问题

1. 新数据是否新增图像(新增则 S3 要重跑身份划分)。数据到手后我直接看文件判断。
2. 论文 venue、页数格式和截止日期(只影响实验量上限)。
