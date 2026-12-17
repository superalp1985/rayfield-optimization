# Experiment Map

## Study 1: Phase I refresh scheduling

- Location: `studies/phase1_etmrds/`
- Report: `studies/phase1_etmrds/REPORT.md`
- Setting: static value-only optimization, four function families,
  \(d\in\{2,5,10\}\), 500-query budget.
- Sealed runs: 14,400.
- Main result: event-triggered refresh had an 11.15% lower mean normalized gap
  than periodic refresh on the test set, but only one of four families
  improved; CMA-ES was substantially stronger overall. Direct moves found
  from old cache were zero.

Theoretical lesson: a model-residual trigger is not a general substitute for
good candidate generation and conditioning.

## Study 2: MRDS-R rotating-direction exploration

- Location: `studies/mrds_r/`
- Report: `studies/mrds_r/REPORT.md`
- Setting: 2D layered black-box terrain, local tracking by default, periodic
  rotating/fixed/random/coverage probes on hidden forks.
- Independent validation: 100 fresh hidden-fork maps, 10 seeds, 7,000
  closed-loop runs and 24,000 frozen-state rows.
- Main result: true opportunities were sparse (roughly 3.6%–4.8% of frozen
  states), but rotating directions did not cover more true improvements than
  fixed-direction controls. Closed-loop rotating exploration also lost to
  local tracking in average total and path cost.

Theoretical lesson: angular rotation is not the same as useful representation.
The decomposition in `theory.md` separates exposed-candidate quality from
selection/verification quality.

## Study 3: Directional frame geometry and conditioning

- Code: `experiments/run_direction_geometry.py`
- Results: `results/direction_geometry/`
- Dimensions: \(d=2,5,10,20\).
- Direction types: Gaussian random, random antipodal, orthogonal antipodal.
- Replications: 30; 3,000 random sphere probes per direction set.

Measurements:

- eigenvalues and condition number of \(S_D=\sum_i d_i d_i^\top\);
- noisy gradient-estimator MSE \(\sigma^2\operatorname{tr}(S_D^{-1})\);
- Monte Carlo projective covering radius.

Key numbers:

- At \(d=20,N=40\), Gaussian random frames had median condition number about
  19.0 and mean gradient MSE about 20.08.
- Orthogonal antipodal frames at the same count had condition number 1 and MSE
  \(d/2=10\).
- At \(N=d\), Gaussian frames were formally full rank but had median
  condition number about \(2.83\times10^3\) and mean gradient MSE about
  \(2.52\times10^5\) for \(d=20\).
- Random and orthogonal designs had similar broad covering radii, showing that
  shell coverage and gradient conditioning are different properties.

This is the cleanest new quantitative support for the mathematical core.

## Study 4: Rare-hit and reusable option value

- Code: `experiments/run_tail_option.py`
- Input: Study 2 independent 100-map closed-loop results.
- Results: `results/tail_option/`

One-shot empirical tail:

- fixed dense: 42/1,000 runs had total-gain improvement at least 5;
- rotating: 33/1,000;
- fixed repeat: 41/1,000;
- rotating's mean one-shot gain was still negative (about -5.65 total units).

The script then extrapolates an explicit independent-attempt model:

- hit probability \(1-(1-p)^K\);
- utility with a route reuse multiplier \(R\);
- hard tail quantiles and probability of positive campaign utility.

For illustration, with four attempts from the empirical rotating-gain
distribution, mean utility becomes positive only around a reuse multiplier of
roughly 11–12; the lower 5% tail remains about -41. These are model-based
hypotheses, not direct repeated-use observations. They show exactly why
one-shot negative mean and “one success is enough after reuse” can coexist.

## What remains to test

1. Two-stage route confirmation over a long enough horizon.
2. Corridor/fold-line route representation rather than independent rays.
3. True repeated-use experiments with retained route knowledge.
4. Hard loss-budget gating by remaining time, query budget, and recovery cost.
5. Transformer reasoning: budget-gated macro-plan exploration followed by
   verifier-based commitment and distillation/reuse.

## Study 5: Tiny causal Transformer and route consolidation

- Code: `experiments/run_transformer_tail.py`
- Results: `results/transformer_tail/`
- Model: 90,030-parameter causal Transformer; three training seeds.
- Task: four arithmetic routes, biased default plan 0, explicit skill context
  for each alternative plan, deterministic verifier, disjoint test pairs.
- Before consolidation, at 8 generated tokens: greedy 23.1%, temperature
  best-of-4 40.2%, structured four-plan exploration 100.0%.
- Verified rare-plan trajectories consolidate into the default policy:
  greedy pass@1 increases from 23.1% to 86.0%.
- Forced-plan accuracy falls from 100.0% to 92.8%, exposing partial forgetting.
- Default-plan entropy is nearly uncorrelated with correctness, so raw entropy
  is not a valid adventure switch in this biased policy.

This is a mechanism proof in a synthetic task, not a natural-language LLM
result.

## Study 6: CPRS pilot — constrained parameter route search

- Code: `experiments/cprs/`
- Report: `docs/cprs_pilot_report.md`
- Task: Digits-Spurious with a controllable shortcut, MLP, three difficulty
  levels, six paired confirmation seeds.
- Dev-tuned `rho=0.03`, bounce `lambda=0.5`; sealed test opened only after
  configuration freeze.
- Search was effective: gradient-subspace proposals reduced verify OOD CE from
  2.69 at the base toward 1.17, and exhaustive verified selection over the
  shared candidate pool reached 0.853.
- H1 path-selection mean improvement was +12.0% over endpoint-only, but only
  4/6 seeds improved.
- H2 matched-compute anytime AUC was -17.9% versus spending the same budget on
  more endpoints or more data per endpoint; 0/6 seeds favored the path policy.

Gate failed; the planned full multi-task experiment was not launched.

## Study 7: Verification allocation and audit-first rigor ladder

- Code: `experiments/cprs/run_verify_pilot.py`, `experiments/cprs/fashion_core.py`
- Report: `docs/verify_allocation_pilot_report.md`
- Fresh task: FashionMNIST-Spurious; six seeds × three difficulties.
- Planned successive halving failed: -24.4% anytime AUC and 0/6 winning seeds.
- Positive engineering result: search-ranked top-4 full verification used 384
  candidate–image evaluations and matched exhaustive 64-candidate verification
  (6,144 evaluations, 16× more compute).

This yields an **audit-first rigor ladder**: spend added verification budget on
fully auditing a few top-ranked candidates rather than spreading noisy partial
verification across many candidates.

## Study 8: Full confirmation of audit-first rigor ladder

- Code: `experiments/cprs/run_verify_full.py`
- Report: `docs/verify_allocation_full_report.md`
- Three fresh tasks: new FashionMNIST-Spurious partition/test complement,
  MNIST-Spurious, SyntheticNonlinear-Spurious.
- 20 new seeds × three difficulties per task; 128-candidate pool; audit tiers
  K=1…128; sealed 3,000-image test sets.
- Task-dependent audit depth matched exhaustive K=128 under a pre-registered 2%
  relative non-inferiority bound:
  - Fashion: K=16, 87.5% verification saving;
  - MNIST: K=4, 96.9% saving;
  - Synthetic: K=32, 75.0% saving.
- Search-ranked audits strongly beat random-ranked audits; raw search top-1 is
  already serviceable, supporting the R0-to-R3 anytime rigor ladder.

The universal pilot claim “K=4 always matches exhaustive” is rejected; the
task-dependent audit-first conclusion is confirmed across all three tasks.
