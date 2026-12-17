# Rayfield Optimization

**English** | [简体中文](README.zh-CN.md)

### Search first. Audit only the few. Scale rigor with the decision, not with blind compute.

Rayfield studies how finite directional information, search ranking, verification budgets, and reusable experience produce an **anytime rigor ladder**: cheap models can give a serviceable answer, while higher rigor tiers buy stronger evidence at controlled cost.

![Rayfield overview: directional geometry, multiscale sensing, and route reuse](assets/images/hero.png)

## The headline result

Across **three fresh tasks**, **20 seeds per task**, **three shortcut strengths**, and a **128-candidate pool**, fully auditing only the search-ranked top candidates matched exhaustive 128-candidate verification under a pre-registered 2% non-inferiority bound.

| Task | Smallest non-inferior audit depth | Relative test gap vs exhaustive 128 | 95% paired bootstrap CI | Verification compute saved |
|---|---:|---:|---:|---:|
| Fresh FashionMNIST-Spurious | **K=16** | +0.68% | [−0.04%, +1.46%] | **87.5%** |
| MNIST-Spurious | **K=4** | −4.57% | [−8.28%, −0.93%] | **96.9%** |
| SyntheticNonlinear-Spurious | **K=32** | −0.59% | [−1.77%, 0.00%] | **75.0%** |

The required audit depth is **task-dependent**. The universal “K=4 is always enough” pilot claim did not survive confirmation; the stronger task-adaptive audit-first principle did.

![Full confirmation of the audit-first rigor ladder](results/verify_allocation_full/verification_full_summary.png)

## Key findings

- **Audit-first beats broad noisy screening.** At the same K=4, search-ranked audits averaged sealed-test OOD CE **0.7291** versus **1.0401** for random-ranked audits.
- **Low rigor is already serviceable.** Raw search top-1 without extra audit obtained sealed-test OOD CE **0.5278 / 1.0344 / 0.5537** on the three tasks. Higher rigor mainly buys admission guarantees, verified selection, and protection against rare bad candidates.
- **Geometry and estimation quality must be measured separately.** At $d=20,N=40$, a Gaussian random direction frame had median condition number **19.0** and noisy-gradient MSE **20.08**; an orthogonal antipodal frame had condition number **1** and MSE **10.00**.
- **Search ranking is the active ingredient.** The audit ladder is cheap only when a cheap score puts good candidates early. “Audit more” without search ranking is not the same method.
- **A rare discovery can become reusable capital.** In the tiny causal Transformer pilot, four-plan exploration reached **100%** verified success at 8 generated tokens, and consolidating rare verified trajectories raised greedy default pass@1 from **23.1% to 86.0%**.

> **Status:** research snapshot `v0.3`  
> The repository contains the completed audit-first confirmation, directional-frame experiments, tiny-Transformer mechanism pilot, CPRS parameter-route pilot, negative results, and full reproducible code/data.

## The rigor ladder

The user-facing control is **how much rigor the decision deserves**, not a raw top-k parameter.

| Tier | Behavior | Approximate verification budget | Typical use |
|---|---|---|---|
| **R0** | Use search top-1 / cached verified default | 0 extra audits | common, low-risk, familiar tasks |
| **R1** | Fully audit top 2–4 | tiny shortlist | routine code, reasoning, adaptation |
| **R2** | Fully audit top 8–16 | medium shortlist | harder tasks, OOD or multi-group risk |
| **R3** | Audit top 32–64 or exhaustive / certified selection | highest | proofs, safety-critical or irreversible decisions |

The ladder has three separable ingredients:

1. **Experience reuse:** a previously verified route or model becomes the R0 default.
2. **Cheap search:** rank many candidates using a low-cost balanced/worst-group proxy.
3. **Certified audit:** spend expensive validation only on the shortlist; enforce ID, KL, safety, latency, or formal constraints.

The complete audit protocol is in [`docs/verify_allocation_full_report.md`](docs/verify_allocation_full_report.md). The earlier pilot that motivated it is in [`docs/verify_allocation_pilot_report.md`](docs/verify_allocation_pilot_report.md).

## Mathematical core

Rayfield is not a single trick. It connects five objects.

### 1. Directional frames and spherical coverage

For directions $d_i\in S^{d-1}$ and noisy directional derivatives $y_i=d_i^\top g+\varepsilon_i$:

$$
S_D=\sum_{i=1}^N d_i d_i^\top,
\qquad
\mathbb E\|\hat g-g\|_2^2
=\sigma^2\operatorname{tr}(S_D^{-1}).
$$

The projective covering radius is

$$
\rho(D)=\max_{\|u\|=1}\min_i\arccos|u^\top d_i|.
$$

Coverage and conditioning are different. A direction set can cover the sphere reasonably while remaining numerically terrible for gradient estimation.

![Gradient MSE of random versus orthogonal directional frames](results/direction_geometry/gradient_mse.png)

### 2. Multiscale sensing budget

Total queries split between local and far observation:

$$
Q=\sum_i K_{\mathrm{near}}(i)
+\sum_e\sum_i K_{\mathrm{far}}(i,e)
+Q_{\mathrm{verify}}.
$$

The right split depends on dimension, landscape regularity, candidate rarity, and how expensive a wrong decision is.

### 3. Oracle-gap decomposition

Let $\Pi_D$ be the routes exposed by sensing, $\pi_D^\star$ the true best exposed candidate, $\hat\pi$ the reported one, and $\pi^\star$ the full-information oracle:

$$
\underbrace{J(\hat\pi)-J(\pi^\star)}_{\text{total gap}}
=
\underbrace{J(\pi_D^\star)-J(\pi^\star)}_{\text{search / representation gap}}
+\underbrace{J(\hat\pi)-J(\pi_D^\star)}_{\text{selection / verification gap}}.
$$

The audit-first ladder attacks the second term efficiently. Search quality controls the first.

### 4. Rare-hit option value

If one exploration attempt succeeds with probability $p$, then

$$
P_{\mathrm{hit}}(K)=1-(1-p)^K.
$$

A negative one-shot mean can still coexist with a valuable tail option under a hard loss cap or after a successful route is reused.

### 5. Consolidation into default behavior

A verified discovery can be stored as a skill, exemplar, trajectory, or weight update. The exploration cost is paid once; future default inference reuses the result.

Full derivations: [`docs/theory.md`](docs/theory.md).

## Tiny causal Transformer pilot

![Tiny Transformer macro-plan exploration and consolidation](results/transformer_tail/transformer_tail_summary.png)

A real 90,030-parameter causal Transformer was trained on a four-route arithmetic mechanism task with three seeds and 160 verified tasks per seed.

At the same 8 generated tokens:

| Policy | Verified success before consolidation |
|---|---:|
| Greedy default, 2 tokens | 23.1% |
| Temperature best-of-4, 8 tokens | 40.2% |
| Structured four-plan exploration, 8 tokens | **100.0%** |
| Temperature best-of-16, 32 tokens | 71.0% |

After verifier-filtered rare trajectories were distilled into the default policy, greedy pass@1 rose to **86.0%**. This is a synthetic mechanism proof of the “explore → verify → consolidate” loop, not a natural-language LLM claim.

Details: [`docs/transformer_hypothesis.md`](docs/transformer_hypothesis.md).

## What the negative studies establish

The final positive result is credible because earlier mechanisms were falsified under matched budgets:

- **Residual refresh is not a universal optimization core.** In 14,400 sealed runs, event refresh beat periodic refresh on average but improved only one of four function families and trailed CMA-ES overall.
- **Rotating a ray frame is not the missing exploration ingredient.** On 100 fresh hidden-fork maps, rotating frames covered 4.325% of true improvements versus 4.75% for fixed-direction controls and lost to local tracking in average closed-loop cost.
- **Three-point parameter-path scoring is not a robust generalization selector.** In the CPRS pilot, path scoring won only 4/6 seeds and lost 17.9% anytime AUC at matched compute against more endpoints.
- **Noisy nested screening is not automatically better than focused full audits.** Successive halving failed against top-K full verification; the active ingredient was the quality of the search ranking.

Reports:

- [`studies/phase1_etmrds/REPORT.md`](studies/phase1_etmrds/REPORT.md)
- [`studies/mrds_r/REPORT.md`](studies/mrds_r/REPORT.md)
- [`docs/cprs_pilot_report.md`](docs/cprs_pilot_report.md)
- [`docs/verify_allocation_pilot_report.md`](docs/verify_allocation_pilot_report.md)

## Practical applications

The strongest near-term applications share one structure: **many cheap candidates, an imperfect but useful cheap ranker, and an expensive complete audit**.

1. **LoRA / Adapter / checkpoint selection.** Cheap proxy ranks many adaptations; audit the top few on ID, OOD, worst-group, safety, KL, latency, and memory; deploy one.
2. **Code generation and repair.** Generate many patches; cheap static/test signals rank them; run full regression, security, and performance suites only on the shortlist.
3. **Proof and scientific verification.** Process models or symbolic checks shortlist candidates; proof checkers or high-precision solvers audit the top few.
4. **Agent / tool routes.** Cheap simulation or critics rank macro plans; the top few execute in a sandbox with permission and side-effect checks.
5. **Enterprise model routing and human review.** R0 returns a routine response, R1 audits multiple candidates, R2 adds stronger domain checks, R3 escalates to a stronger model or human.
6. **AutoML / NAS / prompt and workflow search.** Use inexpensive proxies for broad generation; fully train or fully evaluate only the small audited set.

The business interface should expose **rigor**, not internal sampling parameters: expected risk, budget ceiling, required audit strength, and whether fallback/abstention is allowed.

## Reproduce

```bash
python -m pip install -r requirements.txt
export PYTHONPATH=src

python experiments/run_direction_geometry.py --reps 30 --probes 3000
python experiments/run_tail_option.py --campaigns 50000
python experiments/run_transformer_tail.py --seeds 3 --epochs 9
```

CPRS and verification-ladder pilots:

```powershell
$env:PYTHONPATH = (Resolve-Path "experiments/cprs").Path
python experiments/cprs/run_pilot.py --output-dir results/cprs_pilot
python experiments/cprs/run_verify_pilot.py --output-dir results/verify_allocation_pilot
python experiments/cprs/run_verify_full.py --output-dir results/verify_allocation_full --seeds 20
```

The full verification confirmation uses fresh training partitions and test sets; the earlier FashionMNIST pilot test set is excluded from the final 3,000-image sealed test set.

## Repository map

```text
.
├── assets/images/                  generated hero and five concept icons
├── docs/
│   ├── theory.md                   directional geometry, oracle gaps, tail value
│   ├── literature.md               targeted literature map
│   ├── experiments.md              all study summaries
│   ├── verify_allocation_full_report.md
│   ├── verify_allocation_pilot_report.md
│   ├── cprs_pilot_report.md
│   └── transformer_hypothesis.md
├── src/rayfield/                   geometry and tail-option utilities
├── experiments/
│   ├── run_direction_geometry.py
│   ├── run_tail_option.py
│   ├── run_transformer_tail.py
│   └── cprs/                       parameter search and verification pilots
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

## Literature position

The repository reuses established ideas rather than claiming to invent them:

- directional derivatives and derivative-free optimization;
- spherical covering, frames, and multifidelity sampling;
- trust-region model checks and change detection;
- CVaR, chance constraints, and rare-event probability;
- best-of-N, self-consistency, tree search, verifiers, STaR, Voyager, and Agent Workflow Memory.

The proposed integration is:

1. directional/frame geometry for candidate design;
2. explicit oracle-gap accounting;
3. tail value under hard loss budgets and reuse;
4. **task-dependent audit-first rigor ladders**, validated under matched verification budgets.

See [`docs/literature.md`](docs/literature.md) for sources and evidence gaps.

## Citation

```bibtex
@misc{rayfield_optimization_2026,
  title  = {Rayfield Optimization: Directional Search, Verified Selection, and Audit-First Rigor Ladders},
  year   = {2026},
  note   = {Research repository, v0.3},
  url    = {https://github.com/superalp1985/rayfield-optimization}
}
```

中文版：[README.zh-CN.md](README.zh-CN.md)
