# Transformer Hypothesis

This is an application and extension of the mathematical program, not its
foundation. The purpose is to turn “one discovery is enough” into falsifiable
Transformer experiments without claiming existing search methods as new.

## 1. Mapping

| Ray-field concept | Transformer analogue |
|---|---|
| default route | greedy / low-temperature decoding or cached skill |
| exploratory direction set | small set of distinct macro reasoning plans or tool routes |
| near field | local token continuation and cached reasoning state |
| far field | plan-level proposal, subgoal value, or retrieved trajectory |
| fallback / rollback | checkpoint, KV-cache snapshot, or branch-local generation |
| hit | verified correct answer, passing test, or valid tool outcome |
| reuse | trajectory memory, skill library, rejection-sampling data, or policy update |

The exploration unit should be a macro plan, not merely a higher token
temperature. Token-level sampling is already covered by temperature sampling,
self-consistency, best-of-N, and tree search.

## 2. Falsifiable hypotheses

### H-T1: budget-gated switching

Given the same expected token/tool budget, a policy that chooses exploratory
plans only when uncertainty and recoverable slack are jointly high achieves a
better success-probability versus budget frontier than a fixed best-of-N or
query-temperature policy.

Primary endpoint: task success at matched expected and matched P95 token cost.

### H-T2: macro-plan diversity

Sampling a small number of distinct plan skeletons improves verified hit
probability per token over independent token-level samples at the same
budget. The effect must survive a fixed verifier and matched plan count.

This is the Transformer counterpart of comparing structured corridor coverage
with fixed-direction density and random directions.

### H-T3: consolidation

Verified rare successes retained as skills or distilled through rejection
sampling/self-training improve default-mode pass@1 on a disjoint related task
set. The improvement must exceed a matched compute-only baseline and must not
be explained by test-set leakage.

## 3. Metrics

The tail-option objective requires different metrics from average loss:

- verified pass@1 at a fixed token/tool budget;
- verified pass@k and at-least-one-hit probability;
- tokens or tool calls to first verified success;
- conditional quality gain among successes;
- P95 and worst-case token/tool consumption, timeout rate;
- success per 1K tokens and success per unit wall-clock;
- skill reuse count, break-even reuse horizon, and retained-skill transfer.

A policy with a negative average gain on a single task can still be useful:

- if the task objective values at least one verified success;
- if the loss is capped by a strict token/time budget;
- or if the discovered route is reused enough times.

## 4. Minimal experiment

Use a verifiable environment such as code execution, symbolic/math tasks with
known answers, or tool-use tasks with deterministic checks.

Compare under matched average and P95 token budgets:

1. greedy/default model;
2. temperature self-consistency / best-of-N;
3. verifier-reranked best-of-N;
4. budget-gated exploration of distinct macro plans;
5. the same exploration planner without the gate;
6. optional tree search with the same verifier and budget.

After a solution is found, retain the successful plan as:

- a retrieval exemplar;
- a reusable skill;
- rejection-sampling/self-training data;
- preference or RL data.

Then evaluate default-mode pass@1 on a disjoint related task set both before
and after consolidation.

## 5. Kill criteria

- No pass@k or matched-budget improvement over strong best-of-N/search.
- Exploratory planner has the same hit rate as random macro plans.
- Verifier cannot distinguish success from plausible failure.
- Gains vanish on fresh tasks.
- Retained plans fail to improve default-mode behavior or do not transfer.

If any of these holds, the result is an application negative result rather
than support for a Transformer method.

## 6. First mechanism pilot: actual results

`experiments/run_transformer_tail.py` implements a real 90,030-parameter
causal decoder Transformer on a synthetic four-route arithmetic task.

- Four macro plans correspond to add, absolute difference, multiply, and max.
- Default-mode training biases plan 0 heavily but retains a small probability
  of alternative plans.
- A separate skill-mode context exposes each plan token and teaches the model
  to execute that plan's arithmetic skill.
- A deterministic verifier checks whether the answer matches the target cue.
- Test pairs are disjoint from training pairs; three independent training
  seeds are used, with 160 verified tasks per seed.

### Matched token budget before consolidation

| Policy | Generated tokens | Verified success |
|---|---:|---:|
| Greedy default | 2 | 23.1% |
| Temperature best-of-4 | 8 | 40.2% |
| Temperature best-of-16 | 32 | 71.0% |
| Structured macro-plan exploration, K=4 | 8 | **100.0%** |

The macro-route hit curve is 25.0% (K=1), 48.3% (K=2), 74.0% (K=3), and
100.0% (K=4). When a plan token is forced, the model's plan-conditioned answer
accuracy is 100.0%. This directly realizes the intended mechanism: the model
already possesses route-specific skills, while the default policy does not
propose the rare route often enough.

### Consolidation after verified rare successes

Verified plan-conditioned trajectories are rejection-sampled and used to
fine-tune the default policy, with partial replay of skill examples.

| Metric | Before consolidation | After consolidation |
|---|---:|---:|
| Greedy default pass@1 | 23.1% | **86.0%** |
| Forced-plan answer accuracy | 100.0% | 92.8% |
| Four-plan macro success | 100.0% | 92.9% |

The default mode improves by **+62.9 percentage points**, supporting the
“rare exploration → verified success → default consolidation” inference.
However, the 7.2-point drop in forced-plan accuracy is evidence of partial
catastrophic forgetting. Consolidation is not free; replay or parameter
isolation is needed.

### What failed

Raw default-plan entropy is almost uncorrelated with greedy correctness
(point-biserial correlation about 0.04 across seeds). Exploring the highest
entropy 25% of tasks raises pass@1 from 23.1% to 41.5%, but the explore rate is
25%, matching the roughly 25% target-route rate; this is not evidence that
entropy identified failures. Raw model entropy is not a validated adventure
switch for a confidently biased policy. Better gating needs calibrated
uncertainty, verifier-derived signals, or externally supplied resource slack.

### Scope

This is a **synthetic mechanism proof**, not evidence that a real LLM gains
the same effect. The toy deliberately gives the controller perfect verifier
feedback and pre-learned plan-specific skills. Real tasks must repeat the
experiment with a process/outcome verifier, matched test-time budgets, and
held-out natural-language or code tasks.

![Transformer mechanism pilot](../results/transformer_tail/transformer_tail_summary.png)
