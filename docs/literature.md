# Literature Map

This is a targeted literature map, not a systematic review. The main novelty
claim to investigate is the integration of:

1. finite directional frame geometry and spherical covering;
2. multiscale query allocation;
3. explicit oracle-gap decomposition;
4. rare-hit tail value with hard loss budgets and route reuse.

## 1. Directional derivative estimation and derivative-free optimization

- Conn, Scheinberg, and Vicente. *Introduction to Derivative-Free
  Optimization* (2009). DOI: [10.1137/1.9780898718768](https://doi.org/10.1137/1.9780898718768).
- Audet and Dennis. *OrthoMADS: A Deterministic MADS Instance with Orthogonal
  Directions* (2009). DOI: [10.1137/080716980](https://doi.org/10.1137/080716980).
- Nesterov and Spokoiny. *Random Gradient-Free Minimization of Convex
  Functions* (2015). DOI: [10.1007/s10208-015-9296-2](https://doi.org/10.1007/s10208-015-9296-2).
- Duchi, Jordan, Wainwright, and Wibisono. *Optimal Rates for Zero-Order
  Convex Optimization: The Power of Two Function Evaluations* (2015).
  DOI: [10.1109/TIT.2015.2409256](https://doi.org/10.1109/TIT.2015.2409256).
- Spall. *Multivariate Stochastic Approximation Using a Simultaneous
  Perturbation Gradient Approximation* (1992).
  DOI: [10.1109/9.119632](https://doi.org/10.1109/9.119632).
- Berahas et al. *A Theoretical and Empirical Comparison of Gradient
  Approximations in Derivative-Free Optimization* (2021).
  DOI: [10.1007/s10208-021-09513-z](https://doi.org/10.1007/s10208-021-09513-z).

Relevance: first- and second-order ray jets, directional frames, random
subspaces, query complexity, and baseline methods. The noisy gradient frame
calculation in `theory.md` is elementary linear algebra but gives a sharp
distinction between random and orthogonal frames.

## 2. Multifidelity and multiresolution sampling

- Peherstorfer, Willcox, and Gunzburger. *Survey of Multifidelity Methods in
  Uncertainty Propagation, Inference, and Optimization* (2018).
  DOI: [10.1137/16M1082469](https://doi.org/10.1137/16M1082469).
- Breger, Ehler, Graf, and Peter. *Points on Manifolds with Asymptotically
  Optimal Covering Radius* (2018).
  DOI: [10.1016/j.jco.2018.03.002](https://doi.org/10.1016/j.jco.2018.03.002).

Relevance: near/far accuracy-cost tradeoffs and optimal spatial coverage. The
project's specific budgeted allocation across a directional frame and radial
profile is not directly solved by generic multifidelity surveys.

## 3. Adaptive sampling, triggers, and change detection

- Page. *Continuous Inspection Schemes* (1954).
  DOI: [10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100).
- Larson, Menickelly, and Wild. *Derivative-Free Optimization Methods* (2019).
  DOI: [10.1017/S0962492919000060](https://doi.org/10.1017/S0962492919000060).
- Shashaani et al. *ASTRO-DF: A Class of Adaptive Sampling Trust-Region
  Algorithms for Derivative-Free Stochastic Optimization* (2018).
  DOI: [10.1137/15M1042425](https://doi.org/10.1137/15M1042425).

Relevance: residual-triggered resampling and model validation are close to
trust-region model-quality tests and statistical change detection. Phase I
shows that a reasonable trigger is not by itself a competitive optimizer.

## 4. Tail risk, chance constraints, and rare events

- Rockafellar and Uryasev. *Optimization of Conditional Value-at-Risk* (2000).
  DOI: [10.21314/JOR.2000.038](https://doi.org/10.21314/JOR.2000.038).
- Page (1954) above for sequential detection.
- Codex authors. *Evaluating Large Language Models Trained on Code* (2021),
  which popularized unbiased `pass@k` estimation from repeated samples.
  arXiv: [2107.03374](https://arxiv.org/abs/2107.03374).

Relevance: negative expected gain is compatible with a valuable tail option
only when the objective is not expected additive cost, or when success is
reused enough times. Hard loss caps and conditional gain must then be primary
metrics.

## 5. Transformer test-time computation

- Wang et al. *Self-Consistency Improves Chain of Thought Reasoning in
  Language Models* (2022). arXiv: [2203.11171](https://arxiv.org/abs/2203.11171).
- Yao et al. *Tree of Thoughts: Deliberate Problem Solving with Large Language
  Models* (2023). arXiv: [2305.10601](https://arxiv.org/abs/2305.10601).
- Lightman et al. *Let's Verify Step by Step* (2023).
  arXiv: [2305.20050](https://arxiv.org/abs/2305.20050).
- Brown et al. *Large Language Monkeys: Scaling Inference Compute with
  Repeated Sampling* (2024). arXiv: [2407.21787](https://arxiv.org/abs/2407.21787).
- Snell et al. *Scaling LLM Test-Time Compute Optimally can be More Effective
  than Scaling Model Parameters* (2024). arXiv: [2408.03314](https://arxiv.org/abs/2408.03314).
- Yao et al. *ReAct: Synergizing Reasoning and Acting in Language Models*
  (2022). arXiv: [2210.03629](https://arxiv.org/abs/2210.03629).

Relevance: Transformer has strong application semantics for “one success is
enough”: repeated sampling, best-of-N, tree search, and verifiers. The project
should not claim those mechanisms as new. Its possible addition is budgeted
macro-route exploration plus hard loss control and reuse accounting.

## 6. Self-training, exploration, and reusable experience

- Zelikman et al. *STaR: Bootstrapping Reasoning With Reasoning* (2022).
  arXiv: [2203.14465](https://arxiv.org/abs/2203.14465).
- Shinn et al. *Reflexion: Language Agents with Verbal Reinforcement Learning*
  (2023). arXiv: [2303.11366](https://arxiv.org/abs/2303.11366).
- Zhao et al. *ExpeL: LLM Agents Are Experiential Learners* (2023).
  arXiv: [2308.10144](https://arxiv.org/abs/2308.10144).
- Wang et al. *Voyager: An Open-Ended Embodied Agent with Large Language
  Models* (2023). arXiv: [2305.16291](https://arxiv.org/abs/2305.16291).
- Wang et al. *Agent Workflow Memory* (2024).
  arXiv: [2409.07429](https://arxiv.org/abs/2409.07429).
- Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in
  Open Language Models* (2024), including GRPO. arXiv: [2402.03300](https://arxiv.org/abs/2402.03300).

Relevance: a rare successful trajectory can be selected, verified, retained,
and distilled into the default policy. This is the strongest Transformer
interpretation of “one success is enough”, but it requires a verifier and
evidence of transfer or reuse.

## 7. Evidence gap and positioning

No mature paper is known to combine all of the following in one framework:

1. first- and second-order directional frame geometry;
2. explicit projective coverage versus estimation conditioning;
3. near/far multiscale query allocation;
4. route oracle-gap decomposition;
5. rare-hit option value under a hard loss budget;
6. consolidation of discovered routes into future default behavior.

The novelty risk is that each ingredient is established somewhere. The
defensible contribution is therefore a **unified analysis and empirical
protocol**, not a claim to invent directional derivatives, trust regions,
CVaR, best-of-N, or self-training.

## 8. Literature-driven design constraints

- Report frame spectrum and covering radius separately.
- Compare with orthogonal and random-subspace methods; a random direction
  frame is not automatically well-conditioned.
- Match all query, verification, and reuse budgets.
- For rare hits, report hit probability, conditional gain, hard-loss tail, and
  reuse break-even; do not use mean gap alone.
- For Transformer claims, compare against best-of-N/self-consistency, tree
  search, process reward models, and self-training. A successful trace must be
  verified and shown to transfer or persist.
