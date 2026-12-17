# Rayfield Optimization

[English](README.md) | **简体中文**

### 先广泛搜索，只完整审计少数。严谨度随决策升级，而不是盲目堆算力。

Rayfield 研究有限方向信息、搜索排序、验证预算与经验复用如何组成一条**随时可停的严谨度阶梯**：低算力档给出“够用”的答案，高算力档用受控成本购买更强证据与认证。

![Rayfield 总览：方向几何、多尺度感知与路线复用](assets/images/hero.png)

## 核心结果

在 **3 个全新任务、每任务 20 个模型种子、3 个难度、128 个候选**上，只对搜索排名靠前的少数候选做完整审计，就在预注册的 **2% 相对非劣界**内匹配了 128 候选穷尽验证。

| 任务 | 最小非劣审计深度 | 相对 128 穷尽验证的测试差距 | 配对 bootstrap 95% CI | 节省验证算力 |
|---|---:|---:|---:|---:|
| 全新 FashionMNIST-Spurious | **K=16** | +0.68% | [−0.04%, +1.46%] | **87.5%** |
| MNIST-Spurious | **K=4** | −4.57% | [−8.28%, −0.93%] | **96.9%** |
| SyntheticNonlinear-Spurious | **K=32** | −0.59% | [−1.77%, 0.00%] | **75.0%** |

所需审计深度是**任务相关**的。pilot 中“K=4 永远够”的强说法没有通过完整确认；但更强、更一般的“任务自适应、审计优先”原则得到确认。

![审计优先严谨度阶梯的三任务完整确认](results/verify_allocation_full/verification_full_summary.png)

## 关键发现

- **搜索排序审计显著优于随机排序审计。** 同为 K=4，搜索排序在封存测试上的平均 OOD CE 为 **0.7291**，随机排序为 **1.0401**。
- **低严谨档已经“不离谱”。** 不做额外审计的搜索 top-1 在三个任务上的封存测试 OOD CE 分别为 **0.5278 / 1.0344 / 0.5537**。更高严谨度主要购买准入保证、稳定选择和防稀有坏候选能力。
- **方向覆盖和估计稳定性必须分开。** 在 $d=20,N=40$ 时，高斯随机方向框架的中位条件数约 **19.0**、带噪梯度 MSE **20.08**；正交正负框架条件数为 **1**、MSE 为 **10.00**。
- **搜索排序是核心活性成分。** 只有当廉价评分能把好候选送进前几名，少量完整审计才便宜；“多审计几个”并不等于这套方法。
- **一次稀有发现可以变可复用资本。** 在小型因果 Transformer 中，四路线探索在 8 个生成 token 下达到 **100%** 验证成功；稀有成功轨迹内化后，默认贪心 pass@1 从 **23.1% 升到 86.0%**。

> **状态：** 研究快照 `v0.3`  
> 仓库包含审计优先的完整确认实验、方向框架实验、小型 Transformer 机制 pilot、CPRS 参数路线 pilot、负结果，以及完整可复现代码与数据。

## 严谨度阶梯

面向用户的控制器不是内部 top-k，而是**这个决策需要多强的证据**。

| 档位 | 行为 | 大致验证预算 | 典型用途 |
|---|---|---|---|
| **R0** | 用搜索 top-1 或缓存中的已验证默认路线 | 0 次额外审计 | 常见、低风险、熟悉任务 |
| **R1** | 完整审计前 2–4 名 | 很小候选集 | 常规代码、推理、模型适配 |
| **R2** | 完整审计前 8–16 名 | 中等候选集 | 困难任务、OOD、多群体风险 |
| **R3** | 审计前 32–64 名，或穷尽/证书级选择 | 最高 | 证明、安全关键、不可逆决策 |

阶梯包含三个可分离要素：

1. **经验复用**：曾经验证过的路线或模型变成 R0 默认。
2. **廉价搜索**：用低成本 balanced/worst-group 代理指标给大量候选排序。
3. **认证审计**：只对短名单支付完整验证，并执行 ID、KL、安全、延迟或形式化约束。

完整确认协议：[`docs/verify_allocation_full_report.md`](docs/verify_allocation_full_report.md)。最早的审计 pilot：[`docs/verify_allocation_pilot_report.md`](docs/verify_allocation_pilot_report.md)。

## 数学主线

Rayfield 不是单一技巧，而是五个对象的组合。

### 1. 方向框架与球面覆盖

对方向 $d_i\in S^{d-1}$ 与带噪方向导数 $y_i=d_i^\top g+\varepsilon_i$：

$$
S_D=\sum_{i=1}^N d_i d_i^\top,
\qquad
\mathbb E\|\hat g-g\|_2^2
=\sigma^2\operatorname{tr}(S_D^{-1}).
$$

射影覆盖半径为

$$
\rho(D)=\max_{\|u\|=1}\min_i\arccos|u^\top d_i|.
$$

覆盖和条件数是两件事：球面覆盖不错，不代表梯度估计稳定。

![随机方向与正交方向框架的梯度估计 MSE](results/direction_geometry/gradient_mse.png)

### 2. 多尺度感知预算

总查询预算在近场、远场与验证之间分配：

$$
Q=\sum_i K_{\mathrm{near}}(i)
+\sum_e\sum_i K_{\mathrm{far}}(i,e)
+Q_{\mathrm{verify}}.
$$

最佳比例取决于维度、景观正则性、候选稀有度，以及错误决策的代价。

### 3. Oracle gap 分解

令 $\Pi_D$ 为感知暴露的候选路线，$\pi_D^\star$ 为其真实最优，$\hat\pi$ 为算法报告路线，$\pi^\star$ 为全信息 oracle：

$$
\underbrace{J(\hat\pi)-J(\pi^\star)}_{\text{总差距}}
=
\underbrace{J(\pi_D^\star)-J(\pi^\star)}_{\text{搜索／表示差距}}
+\underbrace{J(\hat\pi)-J(\pi_D^\star)}_{\text{选择／验证差距}}.
$$

审计优先阶梯高效处理第二项；搜索质量决定第一项。

### 4. 稀有命中期权

单次探索命中概率为 $p$，则

$$
P_{\mathrm{hit}}(K)=1-(1-p)^K.
$$

在硬损失上限内，或发现路线可重复使用时，单次负均值仍可与有价值的尾部期权共存。

### 5. 内化为默认行为

验证过的发现可以沉淀为技能、示例、轨迹或权重更新。探索成本只付一次，未来默认推理直接复用。

完整推导：[`docs/theory.md`](docs/theory.md)。

## 小型因果 Transformer pilot

![小型 Transformer 宏观路线探索与内化](results/transformer_tail/transformer_tail_summary.png)

实现了一个真实的 90,030 参数因果 Transformer，在四路线算术机制任务上使用三个种子，每个种子 160 个带验证器任务。

同样 8 个生成 token：

| 策略 | 内化前验证成功率 |
|---|---:|
| 默认贪心，2 token | 23.1% |
| 温度 best-of-4，8 token | 40.2% |
| 结构化四路线探索，8 token | **100.0%** |
| 温度 best-of-16，32 token | 71.0% |

用验证器筛出的稀有轨迹内化到默认策略后，贪心 pass@1 升到 **86.0%**。这是“探索→验证→内化”的合成机制证明，不是自然语言 LLM 结论。

细节：[`docs/transformer_hypothesis.md`](docs/transformer_hypothesis.md)。

## 负结果让最终结论更可信

- **残差刷新不是通用优化核心。** 14,400 次封存运行中，事件刷新平均优于周期刷新，但只改善 1/4 函数族，整体落后 CMA-ES。
- **旋转射线架不是探索缺失的关键。** 100 张全新隐藏分叉地图上，旋转覆盖真实改进候选 4.325%，固定方向为 4.75%，闭环代价也输给局部跟踪。
- **三点参数路径评分不是稳健泛化选择器。** CPRS pilot 中路径评分只在 4/6 种子胜出；同算力 anytime AUC 输给更多终点 17.9%。
- **噪声较大的嵌套筛查不自动优于聚焦式完整审计。** Successive Halving 输给 top-K 完整验证，真正起作用的是搜索排序质量。

报告：

- [`studies/phase1_etmrds/REPORT.md`](studies/phase1_etmrds/REPORT.md)
- [`studies/mrds_r/REPORT.md`](studies/mrds_r/REPORT.md)
- [`docs/cprs_pilot_report.md`](docs/cprs_pilot_report.md)
- [`docs/verify_allocation_pilot_report.md`](docs/verify_allocation_pilot_report.md)

## 实际应用

最适合落地的结构都是：**大量廉价候选 + 有用但不完美的廉价排序 + 昂贵的完整审计**。

1. **LoRA／Adapter／checkpoint 选择。** 用小代理集给大量适配候选排序，再对前几名完整审计 ID、OOD、最差群体、安全、KL、延迟与显存，最后部署一个。
2. **代码生成与自动修复。** 生成大量补丁，用静态分析、类型检查和轻量测试排序；前几名才运行完整回归、安全与性能测试。
3. **证明与科学验证。** 过程模型或符号检查负责初筛，前几名交给 proof checker 或高精度求解器完整验证。
4. **Agent／工具路线。** 用模拟器或 critic 给宏观计划排序；少量计划进入沙箱，检查权限、副作用和最终结果。
5. **企业模型路由与人工审计。** R0 直接给常规答复，R1 审计多个候选，R2 增加领域检查，R3 升级到强模型或人工。
6. **AutoML／NAS／Prompt 与工作流搜索。** 低价代理负责广泛生成，只对少量候选完整训练或完整评测。

业务接口应暴露**严谨档位**：预期风险、预算上限、验证强度、是否允许回退或弃权，而不是让用户直接理解内部采样参数。

## 复现

```bash
python -m pip install -r requirements.txt
export PYTHONPATH=src

python experiments/run_direction_geometry.py --reps 30 --probes 3000
python experiments/run_tail_option.py --campaigns 50000
python experiments/run_transformer_tail.py --seeds 3 --epochs 9
```

CPRS 与验证阶梯：

```powershell
$env:PYTHONPATH = (Resolve-Path "experiments/cprs").Path
python experiments/cprs/run_pilot.py --output-dir results/cprs_pilot
python experiments/cprs/run_verify_pilot.py --output-dir results/verify_allocation_pilot
python experiments/cprs/run_verify_full.py --output-dir results/verify_allocation_full --seeds 20
```

完整确认使用新的训练划分，且最终 3,000 张封存测试图排除了最早的 FashionMNIST pilot 测试集。

## 仓库结构

```text
.
├── assets/images/                  生图模型生成的横幅与五个概念图标
├── docs/
│   ├── theory.md                   方向几何、oracle gap、尾部价值
│   ├── literature.md               针对性文献地图
│   ├── experiments.md              全部研究摘要
│   ├── verify_allocation_full_report.md
│   ├── verify_allocation_pilot_report.md
│   ├── cprs_pilot_report.md
│   └── transformer_hypothesis.md
├── src/rayfield/                   几何与尾部期权工具
├── experiments/
│   ├── run_direction_geometry.py
│   ├── run_tail_option.py
│   ├── run_transformer_tail.py
│   └── cprs/                       参数搜索与验证分配 pilot
├── results/
│   ├── direction_geometry/
│   ├── tail_option/
│   ├── transformer_tail/
│   ├── cprs_pilot/
│   ├── verify_allocation_pilot/
│   └── verify_allocation_full/
├── studies/
│   ├── phase1_etmrds/
│   └── mrds_r/
└── tests/
```

## 文献定位

仓库复用成熟思想，不声称发明它们：

- 方向导数与无导数优化；
- 球面覆盖、框架与多保真采样；
- 信赖域模型检查与变化检测；
- CVaR、机会约束与稀有事件概率；
- best-of-N、Self-Consistency、树搜索、验证器、STaR、Voyager 与 Agent Workflow Memory。

本项目的整合点是：

1. 用方向／框架几何设计候选；
2. 明确分解 oracle gap；
3. 在硬损失与复用下分析尾部价值；
4. **在匹配验证预算下确认任务相关的“审计优先严谨度阶梯”**。

文献与证据空白：[`docs/literature.md`](docs/literature.md)。

## 引用

```bibtex
@misc{rayfield_optimization_2026,
  title  = {Rayfield Optimization: Directional Search, Verified Selection, and Audit-First Rigor Ladders},
  year   = {2026},
  note   = {Research repository, v0.3},
  url    = {https://github.com/superalp1985/rayfield-optimization}
}
```

English version: [README.md](README.md).
