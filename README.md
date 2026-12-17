# rayfield-optimization

**Multiscale directional sensing, surrogate optimization, and budgeted tail exploration: mathematical foundations, negative results, and reproducible experiments.**

中文定位：**多尺度方向感知、代理优化与预算受限尾部探索**。仓库研究有限方向射线能看见什么、能稳定重建什么、在固定查询预算下应怎样分配近远场信息，以及稀有成功如何通过可控损失和路线复用来形成长期价值。

“一般模式／冒险模式”是应用层解释，不是理论核心。核心是五块数学的组合：

1. 方向集 \(D\subset S^{d-1}\) 的球面覆盖与盲区；
2. 方向框架对梯度、曲率等方向喷流的可辨识性与条件数；
3. 有限预算下近场精细、远场粗采样的多尺度逼近；
4. 路线代理优化的 oracle gap 分解；
5. 低命中率、负单次均值下的尾部期权、硬损失预算与复用价值。

## Current status

This repository is a research snapshot at **v0.1**, containing theory notes,
literature maps, two completed negative studies, and two new mathematical
mechanism experiments.

已完成：

- **Phase I refresh study**：14,400 次封存运行，否定残差刷新作为通用局部优化核心。
- **MRDS-R exploration study**：100 张全新隐藏分叉地图、7,000 次闭环运行和 24,000 条固定状态记录，否定“旋转刚性方向架比固定方向显著发现更多真实路线”。
- **Directional frame experiment**：量化方向数、条件数、带噪梯度估计 MSE 与球面覆盖半径之间的分离。
- **Tail-option experiment**：从闭环稀有收益分布出发，分析第 \(K\) 次尝试至少命中一次的概率和路线复用后的盈亏转折。

尚未进入确认性实验：

- 路线走廊表示与两阶段长时域确认；
- 余量、硬风险预算与真实回退下的机会门控；
- 真正保留知识的跨任务复用实验；
- Transformer 双模式推理与成功轨迹蒸馏。

## Main findings

### 1. Refresh is not the primary bottleneck

在静态、仅函数值、500 次查询的 Phase I 中：

| Algorithm | Mean normalized gap |
|---|---:|
| CMA-ES | **0.0632** |
| Event-triggered refresh | 0.1054 |
| Periodic refresh | 0.1186 |
| No refresh | 0.1369 |
| COBYQA | 0.1582 |
| Matched local search | 0.1866 |

事件刷新对周期刷新的均值有所改善，但优势只集中在 1/4 函数族；旧缓存直接产生移动的次数为 0。详情见 [`studies/phase1_etmrds/REPORT.md`](studies/phase1_etmrds/REPORT.md)。

### 2. Rare opportunities exist, but rotation is not the missing ingredient

在 100 张全新隐藏分叉地图上，固定状态的真实改进机会率约为 3.6%–4.8%：

- 固定方向加密/重复的真实覆盖约 4.75%；
- 旋转方向架约 4.325%；
- 配对差为负，95% 区间排除零。

闭环里旋转探索的平均总代价约 66.52，而纯局部跟踪为 60.87。详情见 [`studies/mrds_r/REPORT.md`](studies/mrds_r/REPORT.md)。

### 3. Coverage and gradient conditioning are different

新增方向框架实验显示：

- \(d=20,N=40\) 的高斯随机方向：中位框架条件数约 19.0，带噪梯度 MSE 约 20.08；
- 同为 40 个方向的正交正负框架：条件数 1，MSE \(d/2=10\)；
- 某些随机方向集的球面覆盖半径可以接近结构化方案，但梯度估计风险仍高得多。

这把“方向够不够均匀”和“方向框架是否稳定”拆成了两个可计算量。

### 4. Negative one-shot mean can coexist with a valuable tail option

MRDS-R 独立闭环中：

- 旋转探索有 33/1,000 次把总代价改善至少 5；
- 命中时平均总收益约 11.36；
- 但单次平均收益仍为负。

在显式独立尝试模型下，多次尝试可提高“至少命中一次”的概率。若一次发现的新路线可重复使用 \(R\) 次，示例中部署 4 次尝试的旋转策略需约 \(R\approx 11\text{–}12\) 才使均值转正，但 5% 尾部仍为负。复用曲线是模型外推，不是已观测的长期结果。

## Mathematical decomposition

设 \(\Pi_D\) 是感知结果实际暴露的候选路线集，\(\pi_D^\star\) 是其真实最优候选，\(\widehat\pi\) 是算法最终选择，\(\pi^\star\) 是全信息 oracle：

\[
\underbrace{J(\widehat\pi)-J(\pi^\star)}_{\text{total oracle gap}}
=
\underbrace{J(\pi_D^\star)-J(\pi^\star)}_{\text{coverage / representation gap}}
+\underbrace{J(\widehat\pi)-J(\pi_D^\star)}_{\text{selection / verification gap}}.
\]

这个恒等式是实验主线的核心：先判断机会是否被看见，再判断看见后是否被正确选择和兑现。

另一条核心关系是稀有命中的期权价值：

\[
P_{\mathrm{hit}}(K)=1-(1-p)^K,
\qquad
U_{K,R}=\sum_{t=1}^{K}X_t+(R-1)\max_t(X_t^{\mathrm{route}})_+.
\]

前者决定需要多少次低成本尝试，后者决定一次发现需要复用多久才能覆盖累计失败成本。

完整理论：[`docs/theory.md`](docs/theory.md)。

## Literature position

本仓库不声称发明方向导数、信赖域、CVaR、best-of-N 或自训练。相关先例覆盖：

- directional derivatives and derivative-free optimization;
- multifidelity sampling and spherical covering;
- adaptive trust regions and change detection;
- CVaR / chance-constrained tail objectives;
- self-consistency, tree search, repeated sampling, verifiers;
- STaR, Reflexion, Voyager, Agent Workflow Memory and other trajectory-reuse methods.

潜在贡献是一个统一分析：**方向框架几何 → 多尺度预算 → 路线 oracle gap → 稀有命中与复用价值**。完整文献地图与证据空白见 [`docs/literature.md`](docs/literature.md)。

## Experiments

### New mathematical experiments

```powershell
python experiments/run_direction_geometry.py --reps 30 --probes 3000
python experiments/run_tail_option.py --campaigns 50000
```

输出：

- `results/direction_geometry/`
- `results/tail_option/`

### Reproduce legacy studies

Phase I:

```powershell
$env:PYTHONPATH = (Resolve-Path "studies/phase1_etmrds/src").Path
python -m etmrds.runner `
  --phase phase1_sealed_test `
  --config studies/phase1_etmrds/configs/phase1_test.json `
  --output work/phase1_sealed_test.csv --n-jobs 16
```

MRDS-R:

```powershell
$env:PYTHONPATH = (Resolve-Path "studies/mrds_r/src").Path
python -m mrds_r.runner `
  --phase y100_validation `
  --config studies/mrds_r/configs/pilot_v0.json `
  --output work/y100_validation.csv `
  --families Y_hidden_fork --maps 100 --map-start 100 --seeds 10 --n-jobs 16
```

Canonical raw outputs and reports are included under `studies/`.

## Repository layout

```text
rayfield-optimization/
  README.md
  docs/
    theory.md                   definitions, propositions, open problems
    literature.md               targeted literature map
    experiments.md              study summaries and new quantitative results
    transformer_hypothesis.md   falsifiable application hypotheses
  src/rayfield/
    geometry.py                 frames, conditioning, covering
    tail.py                     rare-hit and gain-tail statistics
  experiments/
    run_direction_geometry.py
    run_tail_option.py
  results/
    direction_geometry/
    tail_option/
  studies/
    phase1_etmrds/              code, configs, reports, sealed results
    mrds_r/                     terrain pilot, validation and reports
  tests/
```

## Transformer implication

Transformer is a high-value application domain because autoregressive reasoning
has explicit routes, verifiable outcomes in many settings, cheap state rollback,
and a consolidation path:

\[
\text{rare verified success}
\longrightarrow
\text{retrieved skill / trajectory}
\longrightarrow
\text{default policy improvement}.
\]

This turns a one-shot lucky discovery into reusable capital. Test-time
best-of-N, self-consistency and tree search are mandatory baselines; a
Transformer claim is only meaningful if it improves verified hit probability
per budget or consolidation into default-mode pass@1.

See [`docs/transformer_hypothesis.md`](docs/transformer_hypothesis.md).

## Interpretation boundaries

- The negative studies reject specific mechanisms under specific budgets and
  benchmarks; they do not prove exploration is useless everywhere.
- The reuse and multi-attempt curves are explicit model-based extrapolations
  from one-shot gain distributions and assume independent empirical draws.
- Synthetic terrain is a mechanism benchmark, not evidence of real-world robot
  or production optimization performance.
- Transformer hypotheses have not yet been tested in this repository.

## Next falsifiable steps

1. **Route corridor representation + two-stage confirmation** with matched
   random-plan and fixed-direction controls.
2. **Hard loss-budget gating** by remaining time, recovery cost and expected
   value of exploration.
3. **True repeated-use benchmark** retaining discovered routes across episodes.
4. **Transformer macro-plan exploration** with a verifier, matched best-of-N,
   and consolidation into default decoding.
