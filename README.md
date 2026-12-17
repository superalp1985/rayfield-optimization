# Rayfield Optimization

**English** | [简体中文](README.zh-CN.md)

### Multiscale directional sensing, surrogate optimization, and budgeted tail exploration

Mathematical foundations, negative results, and reproducible experiments on how directional geometry, sensing scales, and verification budgets shape optimization under limited information.

![Rayfield overview: directional geometry, multiscale sensing, and route exploration](assets/images/hero.png)

*From finite ray geometry to multiscale information and the reuse of rare, successful routes.*

```text
THEORY  →  DIRECTIONAL FRAMES  →  MULTISCALE SENSING  →  ORACLE GAP  →  TAIL OPTION VALUE
```

## Key findings

- **Geometry matters, but coverage is not conditioning.** At $d=20,N=40$, a Gaussian random direction frame had median condition number **19.0** and noisy-gradient MSE **20.08**; an orthogonal antipodal frame with the same count had condition number **1** and MSE **10.00**.
- **More adaptation is not automatically better.** Across 100 fresh hidden-fork maps, rotating directional frames covered **4.325%** of true improvement candidates versus **4.75%** for fixed-direction controls; the paired difference was negative.
- **An oracle gap has two different sources.** It decomposes as $G_{\mathrm{oracle}}=G_{\mathrm{repr}}+G_{\mathrm{select}}$. The first term asks whether a good route was exposed; the second asks whether it was selected and validated.
- **Negative one-shot mean can coexist with tail value.** Under an explicit independent-attempt model, repeated tries raise the probability of at least one hit; route reuse can eventually move the mean above zero. These reuse curves are **model projections**, not observed long-run deployments.
- **The Transformer mechanism chain works in a tiny causal model.** At the same 8-token budget, structured four-plan exploration reached **100%** verified success versus **40.2%** for temperature best-of-4 and **23.1%** for greedy default. Consolidating verified rare trajectories raised greedy default pass@1 to **86.0%**, while exposing partial skill forgetting.
- **An audit-first rigor ladder can replace expensive exhaustive selection.** Across three fresh tasks (20 seeds each, 128 candidates), fully auditing only the search-ranked top candidates matched exhaustive verification under a pre-registered 2% non-inferiority bound. Required depth was task-dependent: **K=4, 16, and 32**, reducing verification compute by **75%–96.9%**.

> **Status:** research snapshot `v0.3`  
> The repository contains mathematical notes, completed negative studies, two new mechanism experiments, and a completed tiny-Transformer mechanism pilot. The Transformer result is synthetic and is **not** a validated natural-language LLM architecture or a new state-of-the-art optimizer.

## Research questions

What can a finite set of directional rays see, and which directional derivatives can be reconstructed stably? How should a fixed query budget be divided between fine local samples and coarse far-field samples? When exploration has a low hit rate and negative one-shot mean, under what loss budget or reuse horizon can it still be valuable?

The project studies five connected mathematical objects:

| <img src="assets/images/icon_geometry.png" width="58" alt="Directional geometry icon"> | <img src="assets/images/icon_multiscale.png" width="58" alt="Multiscale sensing icon"> | <img src="assets/images/icon_exploration.png" width="58" alt="Route exploration icon"> | <img src="assets/images/icon_verification.png" width="58" alt="Verification icon"> | <img src="assets/images/icon_reuse.png" width="58" alt="Reuse icon"> |
|:---:|:---:|:---:|:---:|:---:|
| **Directional geometry** | **Multiscale sensing** | **Route exploration** | **Verification** | **Reuse** |
| Spherical coverage and blind spots | Near-field resolution versus far-field reach | Which macro routes become exposed | Which exposed candidate is truly better | When one discovery repays its search cost |

“Default mode / adventure mode” is an application-level interpretation, not the mathematical foundation.

## Mathematical foundations

At a state $w\in\mathbb R^d$, a finite ray bundle is

$$
\gamma_i(s)=w+s d_i,\qquad d_i\in S^{d-1},\quad i=1,\ldots,N.
$$

### 1. Directional frames

For noisy directional derivatives $y_i=d_i^\top g+\varepsilon_i$ with $\mathbb E[\varepsilon\varepsilon^\top]=\sigma^2I$, define

$$
S_D=\sum_{i=1}^N d_i d_i^\top,
\qquad
\widehat g=S_D^{+}\sum_{i=1}^N y_i d_i.
$$

When $S_D$ is full rank,

$$
\mathbb E\|\widehat g-g\|_2^2=\sigma^2\operatorname{tr}(S_D^{-1}).
$$

An orthogonal antipodal frame with $N=2d$ gives $S_D=2I$ and MSE $\sigma^2d/2$. A Gaussian random frame can be full rank while remaining badly conditioned. We therefore report the pair

$$
\bigl(\rho(D),\ \operatorname{tr}(S_D^{-1})\bigr),
$$

where the projective covering radius is

$$
\rho(D)=\max_{\|u\|=1}\min_i\arccos|u^\top d_i|.
$$

Good spherical coverage does not imply a stable gradient estimator.

![Gradient MSE of random versus orthogonal directional frames](results/direction_geometry/gradient_mse.png)

*Empirical Study 3. Directional-frame estimation risk under unit derivative noise. Full setting, scaling, and raw data are in [`results/direction_geometry`](results/direction_geometry).*

### 2. Multiscale budget

For total query budget $Q$,

$$
Q=\sum_i K_{\mathrm{near}}(i)
+\sum_e\sum_i K_{\mathrm{far}}(i,e)
+Q_{\mathrm{verify}}.
$$

Near samples improve local interpolation accuracy; far samples increase coverage but grow coarser with radius and angular gap. The general program is to choose

$$
\min_{D,\{s_j\},\{q_j\}}
\mathbb E_f\!\left[
\mathrm{ApproxError}(f;D,\{s_j\})
+\lambda\,\mathrm{OracleGap}(f;D,\{s_j\})
\right]
\quad\text{s.t.}\quad
\mathrm{Cost}\le Q.
$$

Near-real-time / far-cached perception is one candidate solution class, not an assumed optimum.

### 3. Oracle-gap decomposition

Let $\Pi_D$ be the route candidates exposed by sensing $D$, $\pi_D^\star$ the true best exposed candidate, $\widehat\pi$ the reported route, and $\pi^\star$ the full-information oracle:

$$
\underbrace{J(\widehat\pi)-J(\pi^\star)}_{\text{total oracle gap}}
=
\underbrace{J(\pi_D^\star)-J(\pi^\star)}_{\text{coverage / representation gap}}
+\underbrace{J(\widehat\pi)-J(\pi_D^\star)}_{\text{selection / verification gap}}.
$$

This identity separates two failures that otherwise look identical in a mean score.

### 4. Rare-hit option value

Let $X=J_0-J_{\mathrm{attempt}}$ be the gain relative to continuing the default route, and call $X\ge\delta$ a hit. Under independent attempts,

$$
P_{\mathrm{hit}}(K)=1-(1-p)^K,
\qquad
K_\eta=\left\lceil\frac{\log(1-\eta)}{\log(1-p)}\right\rceil.
$$

The one-shot mean can be negative while hit probability is valuable under a hard loss cap. If a discovered route can be reused for $R$ uses,

$$
U_{K,R}
=\sum_{t=1}^{K}X_t
+(R-1)\max_t\bigl(X_t^{\mathrm{route}}\bigr)_+.
$$

The reuse horizon required for break-even becomes a primary empirical quantity.

![Model projection of campaign utility under route reuse](results/tail_option/reuse_value.png)

*Study 4, **model projection** from empirical one-shot gain distributions. It assumes independent draws and has not been directly validated in a repeated-use deployment.*

Full derivations, propositions, and open problems: [`docs/theory.md`](docs/theory.md).

## Experimental evidence

The repository deliberately keeps positive mechanisms, negative results, and model projections separate.

| Study | Scale | Main result | Evidence type |
|---|---|---|---|
| **Phase I — refresh scheduling** | 14,400 sealed runs; four function families; $d=2,5,10$ | Event-triggered refresh had a tail/mean signal over periodic refresh, but only 1/4 families improved and CMA-ES was stronger overall. | Empirical / negative |
| **MRDS-R — rotating directions** | 100 fresh hidden-fork maps; 7,000 closed-loop runs; 24,000 frozen-state rows | True opportunities were sparse, but rotating frames did not cover more true improvements than fixed frames and lost to local tracking in average cost. | Empirical / negative |
| **Directional frames** | $d=2,5,10,20$; random, antipodal, orthogonal frames | Coverage and conditioning separate; orthogonal frames reduce noisy-gradient MSE by orders of magnitude in hard settings. | Mathematical mechanism |
| **Tail option and reuse** | Empirical one-shot gains plus independent-attempt simulation | Low hit rate can yield a meaningful at-least-one-hit probability; reuse can move the long-run mean positive. | Empirical + model projection |
| **Tiny causal Transformer** | 90,030 parameters; 3 training seeds; 160 verified tasks per seed | Macro-plan exploration beats matched-budget temperature sampling; verified rare routes consolidate into default pass@1, with partial forgetting and failed entropy gating. | Synthetic mechanism pilot |
| **Audit-first verification ladder** | 3 fresh tasks; 20 seeds × 3 difficulties; 128-candidate pool | Task-dependent top-K full audits match exhaustive selection with 75%–96.9% less verification compute; search ranking strongly beats random ranking. | Multi-task confirmation |

### MRDS-R: rare opportunity does not make rotation automatically useful

![Frozen-state true improvement coverage across exploration policies](studies/mrds_r/analysis/snapshot_discovery.png)

On the independent 100-map frozen-state experiment, fixed-direction controls covered **4.75%** true improvement candidates; rotating directions covered **4.325%**, a paired difference of **−0.425 percentage points** with a 95% cluster-bootstrap interval of **[−0.825, −0.100]**.

The closed-loop picture is also honest: local tracking averaged **60.87** total cost, while rotating exploration averaged **66.52**. The result rejects the tested rotating-frame mechanism—not exploration in general.

### Phase I: refresh is not the universal optimization core

| Method | Mean normalized gap |
|---|---:|
| CMA-ES | **0.0632** |
| Event-triggered refresh | 0.1054 |
| Periodic refresh | 0.1186 |
| No refresh | 0.1369 |
| COBYQA | 0.1582 |
| Matched local search | 0.1866 |

Old far-field cache entries produced **zero** direct moves. The tested trigger may have value as a narrow scheduling heuristic, but it is not a general replacement for better candidate generation.

### Audit-first rigor ladder

![Full confirmation of the audit-first rigor ladder across three tasks](results/verify_allocation_full/verification_full_summary.png)

The pilot's universal “K=4 is enough” claim did **not** survive full
confirmation. The stronger, task-dependent result did. The complete study used
new FashionMNIST-Spurious splits, MNIST-Spurious, and a nonlinear synthetic
task: 20 new seeds × 3 difficulties per task, 128 candidates, nested audit
tiers, and sealed 3,000-image test sets.

| Task | Smallest non-inferior K vs exhaustive 128 | Relative test gap | Verification saving |
|---|---:|---:|---:|
| FashionMNIST fresh | **16** | +0.68% (95% CI −0.04%, +1.46%) | **87.5%** |
| MNIST-Spurious | **4** | −4.57% (95% CI −8.28%, −0.93%) | **96.9%** |
| SyntheticNonlinear | **32** | −0.59% (95% CI −1.77%, 0.00%) | **75.0%** |

At K=4, search-ranked audits averaged test OOD CE **0.7291** versus **1.0401**
for random-ranked audits. Thus cheap ranking quality is the active ingredient;
audit depth then adapts to task difficulty. The practical ladder is R0 raw
search top-1, R1 audit top 2–4, R2 audit top 8–16, R3 audit top 32–64 or
exhaustive/certified selection.

Detailed reports:

- [`studies/phase1_etmrds/REPORT.md`](studies/phase1_etmrds/REPORT.md)
- [`studies/mrds_r/REPORT.md`](studies/mrds_r/REPORT.md)
- [`docs/experiments.md`](docs/experiments.md)

## Negative results and boundaries

The evidence rules out or narrows specific claims:

- residual refresh is not a general local-optimization advantage;
- rotating a rigid ray frame does not by itself improve coverage or expected closed-loop cost in the tested terrain family;
- good spherical coverage does not guarantee stable gradient reconstruction;
- one-shot negative mean does not prove low hit probability is useless when losses are capped or successes are reusable.

It does **not** show that all exploration is useless. The Transformer result is a synthetic mechanism pilot, not natural-language validation or production evidence.

## Implications for Transformer inference

> **A synthetic mechanism pilot now supports parts of this inference chain, but it is not a natural-language Transformer validation.**

Transformer inference provides a natural implementation of budgeted tail exploration:

```text
default exploitation
        ↓
uncertainty + recoverable token/tool slack
        ↓
explore a few distinct macro reasoning plans
        ↓
verifier-based selection or rollback
        ↓
retain / distill the rare verified success
        ↓
improve future default-mode success
```

The exploration unit should be a macro plan or tool route, not merely a higher token temperature. Existing baselines—temperature sampling, self-consistency, best-of-N, tree search, process reward models, STaR, and experience reuse—are mandatory comparisons.

Primary endpoints should include verified pass@1 at matched token budget, pass@k / at-least-one-hit probability, tokens to first verified success, P95 budget, and transfer after consolidation. See [`docs/transformer_hypothesis.md`](docs/transformer_hypothesis.md).

### Tiny causal Transformer pilot

![Tiny Transformer macro-plan exploration and consolidation](results/transformer_tail/transformer_tail_summary.png)

The model learns four arithmetic skills in an explicit plan context while its default policy is strongly biased toward plan 0. Test input pairs are held out from training.

| Policy | Generated tokens | Verified success before consolidation |
|---|---:|---:|
| Greedy default | 2 | 23.1% |
| Temperature best-of-4 | 8 | 40.2% |
| Temperature best-of-16 | 32 | 71.0% |
| Structured four-plan exploration | 8 | **100.0%** |

After verifier-filtered rare trajectories are used to fine-tune the default policy, greedy pass@1 rises from **23.1% to 86.0%**. Two caveats are part of the result:

- forced-plan answer accuracy drops from **100.0% to 92.8%**, showing partial forgetting;
- default-plan entropy is almost uncorrelated with correctness, so raw model confidence is not a valid adventure switch.

## Literature position

This project does not claim to invent directional derivatives, trust-region DFO, multifidelity sampling, CVaR, best-of-N, tree search, STaR, or memory-based agents. It investigates their missing integration:

1. directional frame and spherical-covering geometry;
2. multiscale query allocation;
3. a measurable route oracle-gap decomposition;
4. rare-hit option value with hard loss budgets and reuse.

The targeted literature map covers derivative-free optimization, adaptive sampling, multifidelity methods, tail risk, test-time compute, verifiers, self-training, and reusable agent experience: [`docs/literature.md`](docs/literature.md).

## Reproduce

```bash
python -m pip install -r requirements.txt
export PYTHONPATH=src

python experiments/run_direction_geometry.py --reps 30 --probes 3000
python experiments/run_tail_option.py --campaigns 50000
python experiments/run_transformer_tail.py --seeds 3 --epochs 9
python -m unittest discover -s tests -v
```

Windows PowerShell equivalent:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path "src").Path
python experiments/run_direction_geometry.py --reps 30 --probes 3000
python experiments/run_tail_option.py --campaigns 50000
python experiments/run_transformer_tail.py --seeds 3 --epochs 9
python -m unittest discover -s tests -v
```

Canonical outputs are committed under `results/` and `studies/`. Reproduction commands for the legacy Phase I and MRDS-R studies are in [`experiments/README.md`](experiments/README.md) and the study READMEs.

## Repository map

```text
.
├── assets/images/              generated hero and five conceptual icons
├── docs/
│   ├── theory.md               definitions, propositions, open problems
│   ├── literature.md           targeted literature map
│   ├── experiments.md          study summaries and new results
│   └── transformer_hypothesis.md
├── src/rayfield/               geometry and tail-option utilities
├── experiments/                new mathematical mechanism experiments
├── results/                    committed outputs and figures
│   └── transformer_tail/       tiny causal Transformer mechanism pilot
├── studies/
│   ├── phase1_etmrds/          sealed refresh study
│   └── mrds_r/                 terrain exploration pilot and validation
└── tests/
```

## Citation

Until a paper is available, cite the repository:

```bibtex
@misc{rayfield_optimization_2026,
  title  = {Rayfield Optimization: Multiscale Directional Sensing, Surrogate Optimization, and Budgeted Tail Exploration},
  year   = {2026},
  note   = {Research repository, v0.1},
  url    = {https://github.com/superalp1985/rayfield-optimization}
}
```

For the research narrative in Chinese, see [README.zh-CN.md](README.zh-CN.md).
