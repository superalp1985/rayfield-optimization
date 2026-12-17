# Rayfield Optimization

[English](README.md) | **简体中文**

### 多尺度方向感知、代理优化与预算受限的尾部探索

从数学与可复现实验出发，研究有限信息下方向几何、感知尺度与验证预算如何影响优化效果。

![Rayfield 总览：方向几何、多尺度感知与路线探索](assets/images/hero.png)

*从有限射线几何，到多尺度信息，再到稀有成功路线的复用。*

```text
理论  →  方向框架  →  多尺度感知  →  ORACLE GAP  →  尾部期权价值
```

## 核心发现

- **几何重要，但覆盖不等于条件数。** 在 $d=20,N=40$ 时，高斯随机方向框架的中位条件数约为 **19.0**、带噪梯度 MSE 约 **20.08**；同数量正交正负框架的条件数为 **1**、MSE 为 **10.00**。
- **更多自适应并不自动更好。** 在 100 张全新隐藏分叉地图上，旋转方向架覆盖真实改进候选的比例为 **4.325%**，固定方向对照为 **4.75%**；配对差为负。
- **一个 oracle gap 有两种不同来源。** 它可以分解为 $G_{\mathrm{oracle}}=G_{\mathrm{repr}}+G_{\mathrm{select}}$。前者问“好路线是否被感知暴露出来”，后者问“暴露之后是否被正确选择与确认”。
- **单次均值为负，不妨碍尾部有价值。** 在显式独立尝试模型中，多次尝试会提高“至少命中一次”的概率；路线复用可以让长期均值转正。复用曲线是**模型外推**，不是已完成长期部署的实测结果。
- **Transformer 机制链在小型因果模型里跑通了。** 同样 8-token 预算下，结构化四路线探索的验证成功率为 **100%**，温度 best-of-4 为 **40.2%**，默认贪心为 **23.1%**；把验证过的稀有轨迹回灌后，默认贪心 pass@1 升到 **86.0%**，同时暴露出部分技能遗忘。
- **“审计优先”的严谨度阶梯可以替代昂贵的全候选验证。** 在三个全新任务、每个 20 个种子、128 候选池上，只对搜索排名靠前的少数候选做完整审计，就在预注册的 2% 非劣界内匹配了穷尽验证。所需审计深度随任务变化为 **K=4、16、32**，节省 **75%–96.9%** 验证算力。

> **状态：** 研究快照 `v0.3`  
> 仓库包含数学笔记、已完成的负结果研究、两组新增机制实验，以及一个已完成的小型 Transformer 机制 pilot。Transformer 结果是合成任务上的机制证明，**不是**自然语言 LLM 架构验证，也不是新的 SOTA 优化器。

## 研究问题

有限方向射线究竟能看见什么，哪些方向微分可以被稳定重建？固定查询预算应如何在局部精细采样与远场粗采样之间分配？当探索命中率很低且单次均值为负时，在多严格的损失上限或多长的复用周期下，它仍然值得？

本项目研究五个相互连接的数学对象：

| <img src="assets/images/icon_geometry.png" width="58" alt="方向几何图标"> | <img src="assets/images/icon_multiscale.png" width="58" alt="多尺度感知图标"> | <img src="assets/images/icon_exploration.png" width="58" alt="路线探索图标"> | <img src="assets/images/icon_verification.png" width="58" alt="验证图标"> | <img src="assets/images/icon_reuse.png" width="58" alt="复用图标"> |
|:---:|:---:|:---:|:---:|:---:|
| **方向几何** | **多尺度感知** | **路线探索** | **验证与选择** | **路线复用** |
| 球面覆盖与盲区 | 近场分辨率与远场可达范围 | 哪些宏观路线被感知暴露 | 暴露的候选是否真的更好 | 一次发现何时偿还搜索成本 |

“一般模式／冒险模式”是应用层解释，不是数学基础。

## 数学基础

在当前状态 $w\in\mathbb R^d$，有限射线束为

$$
\gamma_i(s)=w+s d_i,\qquad d_i\in S^{d-1},\quad i=1,\ldots,N.
$$

### 1. 方向框架

对带噪方向导数 $y_i=d_i^\top g+\varepsilon_i$，若 $\mathbb E[\varepsilon\varepsilon^\top]=\sigma^2I$，定义

$$
S_D=\sum_{i=1}^N d_i d_i^\top,
\qquad
\widehat g=S_D^{+}\sum_{i=1}^N y_i d_i.
$$

当 $S_D$ 满秩时，

$$
\mathbb E\|\widehat g-g\|_2^2=\sigma^2\operatorname{tr}(S_D^{-1}).
$$

当 $N=2d$ 且正负方向构成正交框架时，$S_D=2I$，MSE 为 $\sigma^2d/2$。高斯随机框架可能满秩但严重病态。因此必须同时报告

$$
\bigl(\rho(D),\ \operatorname{tr}(S_D^{-1})\bigr),
$$

其中射影覆盖半径为

$$
\rho(D)=\max_{\|u\|=1}\min_i\arccos|u^\top d_i|.
$$

球面覆盖好，并不意味着梯度估计稳定。

![随机方向与正交方向框架的梯度估计 MSE 对比](results/direction_geometry/gradient_mse.png)

*机制实验 3：单位方向导数噪声下的框架估计风险。完整设定、缩放与原始数据见 [`results/direction_geometry`](results/direction_geometry)。*

### 2. 多尺度预算

总查询预算 $Q$ 可分为

$$
Q=\sum_i K_{\mathrm{near}}(i)
+\sum_e\sum_i K_{\mathrm{far}}(i,e)
+Q_{\mathrm{verify}}.
$$

近场样本提高局部插值精度；远场样本扩大覆盖，但会随半径与角度间隙变粗。一般理论问题是

$$
\min_{D,\{s_j\},\{q_j\}}
\mathbb E_f\!\left[
\mathrm{ApproxError}(f;D,\{s_j\})
+\lambda\,\mathrm{OracleGap}(f;D,\{s_j\})
\right]
\quad\text{s.t.}\quad
\mathrm{Cost}\le Q.
$$

近场实时、远场缓存是一种候选解类，不应预先假定为最优。

### 3. Oracle gap 分解

令 $\Pi_D$ 为感知 $D$ 暴露的候选路线集，$\pi_D^\star$ 为其中真实最优候选，$\widehat\pi$ 为算法最终报告路线，$\pi^\star$ 为全信息 oracle：

$$
\underbrace{J(\widehat\pi)-J(\pi^\star)}_{\text{总 oracle gap}}
=
\underbrace{J(\pi_D^\star)-J(\pi^\star)}_{\text{覆盖／表示差距}}
+\underbrace{J(\widehat\pi)-J(\pi_D^\star)}_{\text{选择／验证差距}}.
$$

这个恒等式把平均分里看起来相同的失败拆成了两类完全不同的问题。

### 4. 稀有命中的期权价值

令 $X=J_0-J_{\mathrm{attempt}}$ 为相对继续默认路线的增益，$X\ge\delta$ 记为命中。在独立尝试假设下：

$$
P_{\mathrm{hit}}(K)=1-(1-p)^K,
\qquad
K_\eta=\left\lceil\frac{\log(1-\eta)}{\log(1-p)}\right\rceil.
$$

单次均值可以为负，但只要损失有硬上限、命中概率仍足够有价值，尾部探索就成立。若发现的新路线可复用 $R$ 次，

$$
U_{K,R}
=\sum_{t=1}^{K}X_t
+(R-1)\max_t\bigl(X_t^{\mathrm{route}}\bigr)_+.
$$

达到盈亏平衡所需的复用次数，因此成为核心实测量。

![路线复用下的组合效用模型外推](results/tail_option/reuse_value.png)

*实验 4：从经验单次收益分布得到的**模型外推**。它假设独立抽样，尚未经过真实长期复用部署验证。*

完整推导、命题与开放问题：[`docs/theory.md`](docs/theory.md)。

## 实验证据

仓库刻意区分机制成立、负结果与模型外推：

| 实验 | 规模 | 主要结果 | 证据类型 |
|---|---|---|---|
| **Phase I：刷新调度** | 14,400 次封存运行；四类函数；$d=2,5,10$ | 事件刷新相对周期刷新有均值／尾部信号，但只有 1/4 函数族改善，整体仍明显落后 CMA-ES。 | 实证／负结果 |
| **MRDS-R：旋转方向** | 100 张全新隐藏分叉地图；7,000 次闭环；24,000 条固定状态 | 真实机会确实稀少；旋转没有比固定方向覆盖更多真实改进，平均代价也输给局部跟踪。 | 实证／负结果 |
| **方向框架** | $d=2,5,10,20$；随机、正负随机、正交正负 | 覆盖与条件数分离；困难设定下正交框架可把带噪梯度 MSE 降低多个数量级。 | 数学机制 |
| **尾部期权与复用** | 经验单次收益＋独立尝试模拟 | 低命中率仍可形成可观的至少一次命中概率；复用可以让长期均值转正。 | 实证＋模型外推 |
| **小型因果 Transformer** | 90,030 参数；3 个训练种子；每个种子 160 个验证任务 | 宏观路线探索优于同预算温度采样；验证过的稀有路线可内化进默认 pass@1，但出现部分遗忘，原始熵门控失败。 | 合成机制 pilot |
| **审计优先验证阶梯** | 3 个全新任务；20 种子×3 难度；128 候选池 | 任务相关的 top-K 完整审计匹配穷尽选择，节省 75%–96.9% 验证算力；搜索排序显著优于随机排序。 | 多任务确认实验 |

### MRDS-R：机会稀少，不代表旋转自动有用

![不同探索策略在固定状态中覆盖真实改进候选的比例](studies/mrds_r/analysis/snapshot_discovery.png)

在独立的 100 张地图固定状态实验中，固定方向对照覆盖了 **4.75%** 的真实改进候选；旋转方向覆盖 **4.325%**，配对差为 **−0.425 个百分点**，地图级 95% bootstrap 区间为 **[−0.825, −0.100]**。

闭环结果同样诚实：纯局部跟踪平均总代价 **60.87**，旋转探索为 **66.52**。结果否定的是当前旋转方向架机制，不是一般意义上的探索。

### Phase I：刷新不是通用优化核心

| 方法 | 平均归一化 gap |
|---|---:|
| CMA-ES | **0.0632** |
| 事件触发刷新 | 0.1054 |
| 周期刷新 | 0.1186 |
| 永不刷新 | 0.1369 |
| COBYQA | 0.1582 |
| 同候选局部搜索 | 0.1866 |

旧远场缓存直接产生移动的次数为 **0**。触发器可以作为很窄的调度启发式，但不能替代更好的候选生成与框架条件数。

### 审计优先的严谨度阶梯

![三任务完整确认：审计优先的严谨度阶梯](results/verify_allocation_full/verification_full_summary.png)

pilot 中“K=4 永远够”的强主张没有通过完整确认；但更强、更一般的任务相关结论成立。确认实验使用全新的 FashionMNIST-Spurious 划分与未使用测试补集、MNIST-Spurious，以及非线性合成任务：每任务 20 个新种子×3 难度、128 候选池、嵌套审计档位与封存的 3,000 张测试图。

| 任务 | 相对 128 候选穷尽验证的最小非劣 K | 测试相对差距 | 节省验证算力 |
|---|---:|---:|---:|
| 全新 FashionMNIST | **16** | +0.68%（95% CI −0.04%, +1.46%） | **87.5%** |
| MNIST-Spurious | **4** | −4.57%（95% CI −8.28%, −0.93%） | **96.9%** |
| SyntheticNonlinear | **32** | −0.59%（95% CI −1.77%, 0.00%） | **75.0%** |

同为 K=4 时，搜索排序审计的平均测试 OOD CE 为 **0.7291**，随机排序审计为 **1.0401**。真正起作用的是“廉价搜索排序 + 少量完整审计”，而所需审计深度要随任务难度和景观复杂度变化。实用阶梯为：R0 直接用搜索 top-1，R1 审计前 2–4，R2 审计前 8–16，R3 审计前 32–64 或穷尽/证书级选择。

详细报告：

- [`studies/phase1_etmrds/REPORT.md`](studies/phase1_etmrds/REPORT.md)
- [`studies/mrds_r/REPORT.md`](studies/mrds_r/REPORT.md)
- [`docs/experiments.md`](docs/experiments.md)

## 负结果与边界

现有证据否定或收窄了这些主张：

- 残差刷新不是通用局部优化优势；
- 在已测试地形族中，刚性旋转方向架本身不能提高覆盖或预期闭环代价；
- 球面覆盖好，不等于梯度重建稳定；
- 单次均值为负，不等于有硬损失上限和复用价值时低命中率探索没有意义。

它也**没有**证明所有探索都无用。Transformer 结果是合成机制 pilot，不是自然语言验证或生产系统证据。

## 对 Transformer 推理的含义

> **小型合成机制 pilot 已支持这条推理链的一部分，但它不是自然语言 Transformer 验证。**

Transformer 推理为预算受限尾部探索提供了自然落点：

```text
默认利用
   ↓
高不确定 + 可恢复的 token／工具余量
   ↓
探索少量不同的宏观推理方案
   ↓
验证器选择或回滚
   ↓
保留／蒸馏稀有且已验证的成功轨迹
   ↓
提高未来默认模式成功率
```

探索单位应是宏观方案或工具路线，而不只是提高 token 温度。温度采样、self-consistency、best-of-N、树搜索、过程奖励模型、STaR 和经验复用都是必须比较的基线。

主要指标应包括固定 token 预算下的验证 pass@1、pass@k／至少一次命中概率、首次验证成功所需 token、P95 预算，以及内化后的迁移提升。见 [`docs/transformer_hypothesis.md`](docs/transformer_hypothesis.md)。

### 小型因果 Transformer pilot

![小型 Transformer 宏观路线探索与内化](results/transformer_tail/transformer_tail_summary.png)

模型在显式计划上下文中学会四种算术技能，但默认策略被强烈偏向路线 0；测试输入对与训练输入对不重叠。

| 策略 | 生成 token 数 | 内化前验证成功率 |
|---|---:|---:|
| 默认贪心 | 2 | 23.1% |
| 温度 best-of-4 | 8 | 40.2% |
| 温度 best-of-16 | 32 | 71.0% |
| 结构化四路线探索 | 8 | **100.0%** |

用验证器筛出的稀有成功轨迹微调默认策略后，贪心 pass@1 从 **23.1% 升到 86.0%**。结果同时暴露两个边界：

- 强制计划下的答案准确率从 **100.0% 降到 92.8%**，说明出现部分灾难性遗忘；
- 默认计划熵与正确性几乎不相关，原始模型熵不能直接当作冒险开关。

## 文献定位

本项目不声称发明方向导数、信赖域 DFO、多保真采样、CVaR、best-of-N、树搜索、STaR 或经验记忆智能体。它关注尚缺少的统一整合：

1. 方向框架与球面覆盖几何；
2. 多尺度查询预算分配；
3. 可测量的路线 oracle-gap 分解；
4. 带硬损失预算与复用期的稀有命中期权价值。

针对性文献地图覆盖无导数优化、自适应采样、多保真方法、尾部风险、测试时计算、验证器、自训练与经验复用：[`docs/literature.md`](docs/literature.md)。

## 复现

```bash
python -m pip install -r requirements.txt
export PYTHONPATH=src

python experiments/run_direction_geometry.py --reps 30 --probes 3000
python experiments/run_tail_option.py --campaigns 50000
python experiments/run_transformer_tail.py --seeds 3 --epochs 9
python -m unittest discover -s tests -v
```

Windows PowerShell：

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path "src").Path
python experiments/run_direction_geometry.py --reps 30 --probes 3000
python experiments/run_tail_option.py --campaigns 50000
python experiments/run_transformer_tail.py --seeds 3 --epochs 9
python -m unittest discover -s tests -v
```

标准输出已提交在 `results/` 与 `studies/`。Phase I 和 MRDS-R 的完整复现命令见 [`experiments/README.md`](experiments/README.md) 及各研究目录 README。

## 仓库结构

```text
.
├── assets/images/              生图模型生成的横幅与五个概念图标
├── docs/
│   ├── theory.md               定义、命题与开放问题
│   ├── literature.md           针对性文献地图
│   ├── experiments.md          实验总结与新增定量结果
│   └── transformer_hypothesis.md
├── src/rayfield/               方向几何与尾部期权工具
├── experiments/                新增数学机制实验
├── results/                    已提交输出与图片
│   └── transformer_tail/       小型因果 Transformer 机制 pilot
├── studies/
│   ├── phase1_etmrds/          刷新封存研究
│   └── mrds_r/                 地形探索 pilot 与独立复核
└── tests/
```

## 引用

论文发表前可引用仓库：

```bibtex
@misc{rayfield_optimization_2026,
  title  = {Rayfield Optimization: Multiscale Directional Sensing, Surrogate Optimization, and Budgeted Tail Exploration},
  year   = {2026},
  note   = {Research repository, v0.1},
  url    = {https://github.com/superalp1985/rayfield-optimization}
}
```

English version: [README.md](README.md).
