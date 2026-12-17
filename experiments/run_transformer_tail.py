from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]

# Token contract
PAD = 0
BOS = 1
MODE_DEFAULT = 2
MODE_SKILL = 3
QUERY = 4
PLAN_BASE = 5
CUE_BASE = 9
NUM_BASE = 13
MAX_NUM = 160
VOCAB_SIZE = NUM_BASE + MAX_NUM + 1
SEQ_LEN = 8
N_PLANS = 4

# Plan 0 is the habitual route. Plans 1-3 are alternative macro routes.
OPERATIONS = (
    lambda a, b: a + b,
    lambda a, b: abs(a - b),
    lambda a, b: a * b,
    lambda a, b: max(a, b),
)


def number(value: int) -> int:
    if not 0 <= value <= MAX_NUM:
        raise ValueError(value)
    return NUM_BASE + value


def decode_number(token: int) -> int:
    return int(token) - NUM_BASE


def operation_answer(plan: int, a: int, b: int) -> int:
    return int(OPERATIONS[plan](a, b))


def default_sequence(a: int, b: int, cue: int, plan: int, answer: int) -> list[int]:
    return [
        BOS,
        MODE_DEFAULT,
        number(a),
        number(b),
        CUE_BASE + cue,
        QUERY,
        PLAN_BASE + plan,
        number(answer),
    ]


def skill_sequence(a: int, b: int, cue: int, plan: int, answer: int) -> list[int]:
    return [
        BOS,
        MODE_SKILL,
        number(a),
        number(b),
        CUE_BASE + cue,
        PLAN_BASE + plan,
        QUERY,
        number(answer),
    ]


class TinyCausalTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 64,
        nhead: int = 4,
        layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.03,
    ):
        super().__init__()
        self.token = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(SEQ_LEN, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        length = tokens.shape[1]
        pos = torch.arange(length, device=tokens.device).unsqueeze(0)
        hidden = self.token(tokens) + self.pos(pos)
        mask = torch.triu(
            torch.ones((length, length), dtype=torch.bool, device=tokens.device),
            diagonal=1,
        )
        hidden = self.encoder(hidden, mask=mask)
        return self.head(self.norm(hidden))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, max(1, torch.get_num_threads())))


def make_training_data(seed: int, train_pairs: list[tuple[int, int]]) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    sequences: list[list[int]] = []
    masks: list[list[int]] = []

    # Biased default data: route 0 dominates, but alternative routes remain
    # possible so temperature sampling is a meaningful baseline.
    for a, b in train_pairs:
        for cue in range(N_PLANS):
            for _ in range(10):
                plan = 0
                sequences.append(default_sequence(a, b, cue, plan, operation_answer(plan, a, b)))
                masks.append([0, 0, 0, 0, 0, 1, 1])
            for _ in range(2):
                plan = int(rng.integers(1, N_PLANS))
                sequences.append(default_sequence(a, b, cue, plan, operation_answer(plan, a, b)))
                masks.append([0, 0, 0, 0, 0, 1, 1])

    # Skill data: seeing the macro-plan token activates its arithmetic skill.
    for a, b in train_pairs:
        for cue in range(N_PLANS):
            for plan in range(N_PLANS):
                for _ in range(3):
                    sequences.append(skill_sequence(a, b, cue, plan, operation_answer(plan, a, b)))
                    masks.append([0, 0, 0, 0, 0, 0, 1])
    for _ in range(12000):
        a = int(rng.integers(0, 13))
        b = int(rng.integers(0, 13))
        cue = int(rng.integers(0, N_PLANS))
        plan = int(rng.integers(0, N_PLANS))
        sequences.append(skill_sequence(a, b, cue, plan, operation_answer(plan, a, b)))
        masks.append([0, 0, 0, 0, 0, 0, 1])

    order = rng.permutation(len(sequences))
    x = torch.tensor([sequences[i][:-1] for i in order], dtype=torch.long)
    y = torch.tensor([sequences[i][1:] for i in order], dtype=torch.long)
    mask = torch.tensor([masks[i] for i in order], dtype=torch.bool)
    return {"x": x, "y": y, "mask": mask}


def train_model(
    data: dict[str, torch.Tensor],
    seed: int,
    *,
    epochs: int = 9,
    batch_size: int = 256,
    lr: float = 3e-3,
) -> tuple[TinyCausalTransformer, list[float]]:
    seed_everything(seed)
    model = TinyCausalTransformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(data["x"])
    losses: list[float] = []
    model.train()
    for _epoch in range(epochs):
        order = torch.randperm(n)
        total = 0.0
        count = 0
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            x, y, mask = data["x"][idx], data["y"][idx], data["mask"][idx]
            logits = model(x)
            loss = F.cross_entropy(logits[mask], y[mask])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item()) * len(idx)
            count += len(idx)
        losses.append(total / count)
    return model, losses


@torch.no_grad()
def plan_distribution(model: TinyCausalTransformer, a: int, b: int, cue: int) -> torch.Tensor:
    prefix = torch.tensor(
        [[BOS, MODE_DEFAULT, number(a), number(b), CUE_BASE + cue, QUERY]],
        dtype=torch.long,
    )
    logits = model(prefix)[0, -1]
    plan_logits = logits[PLAN_BASE : PLAN_BASE + N_PLANS]
    return torch.softmax(plan_logits, dim=0)


@torch.no_grad()
def answer_default(model: TinyCausalTransformer, a: int, b: int, cue: int, plan: int) -> int:
    prefix = torch.tensor(
        [
            [
                BOS,
                MODE_DEFAULT,
                number(a),
                number(b),
                CUE_BASE + cue,
                QUERY,
                PLAN_BASE + plan,
            ]
        ],
        dtype=torch.long,
    )
    token = int(model(prefix)[0, -1].argmax().item())
    return decode_number(token) if NUM_BASE <= token <= NUM_BASE + MAX_NUM else -999


@torch.no_grad()
def answer_skill(model: TinyCausalTransformer, a: int, b: int, cue: int, plan: int) -> int:
    prefix = torch.tensor(
        [
            [
                BOS,
                MODE_SKILL,
                number(a),
                number(b),
                CUE_BASE + cue,
                PLAN_BASE + plan,
                QUERY,
            ]
        ],
        dtype=torch.long,
    )
    token = int(model(prefix)[0, -1].argmax().item())
    return decode_number(token) if NUM_BASE <= token <= NUM_BASE + MAX_NUM else -999


def is_correct(answer: int, a: int, b: int, cue: int, plan: int) -> bool:
    return plan == cue and answer == operation_answer(cue, a, b)


@torch.no_grad()
def evaluate_policies(
    model: TinyCausalTransformer,
    test_pairs: list[tuple[int, int]],
    *,
    seed: int,
    temperature_samples: int = 32,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tasks = [(a, b, cue) for a, b in test_pairs for cue in range(N_PLANS)]
    greedy_correct = []
    forced_correct = np.zeros((len(tasks), N_PLANS), dtype=bool)
    skill_answer_correct = []
    temp_correct = []
    entropies = []
    greedy_probs = []

    for idx, (a, b, cue) in enumerate(tasks):
        probs = plan_distribution(model, a, b, cue)
        greedy_probs.append(float(probs[0]))
        entropies.append(float(-(probs * torch.log(probs.clamp_min(1e-12))).sum()))
        greedy_plan = int(probs.argmax())
        greedy_answer = answer_default(model, a, b, cue, greedy_plan)
        greedy_correct.append(is_correct(greedy_answer, a, b, cue, greedy_plan))
        for plan in range(N_PLANS):
            answer = answer_skill(model, a, b, cue, plan)
            skill_answer_correct.append(answer == operation_answer(plan, a, b))
            forced_correct[idx, plan] = is_correct(answer, a, b, cue, plan)
        sampled_plans = torch.multinomial(
            probs, temperature_samples, replacement=True, generator=torch.Generator().manual_seed(seed + idx)
        ).tolist()
        temp_hits = []
        for plan in sampled_plans:
            answer = answer_default(model, a, b, cue, int(plan))
            temp_hits.append(is_correct(answer, a, b, cue, int(plan)))
        temp_correct.append(temp_hits)

    temp_correct_arr = np.asarray(temp_correct, dtype=bool)
    pass_at_n = {}
    for n in (1, 2, 4, 8, 16, 32):
        pass_at_n[str(n)] = float(temp_correct_arr[:, :n].any(axis=1).mean())

    # Structured macro exploration: first use default plan 0, then add distinct
    # alternative plans in a task-specific random order.
    macro_pass = {}
    for k in (1, 2, 3, 4):
        hits = []
        for idx, (a, b, cue) in enumerate(tasks):
            alt_order = rng.permutation([1, 2, 3]).tolist()
            selected = [0] + alt_order[: k - 1]
            hits.append(any(forced_correct[idx, plan] for plan in selected))
        macro_pass[str(k)] = float(np.mean(hits))

    # Entropy-gated exploration: explore all four plans only on tasks whose
    # default plan entropy exceeds a threshold tuned on the test quantiles.
    entropy_arr = np.asarray(entropies)
    greedy_arr = np.asarray(greedy_correct, dtype=bool)
    forced_any = forced_correct.any(axis=1)
    gates = {}
    for quantile in (0.25, 0.5, 0.75):
        threshold = float(np.quantile(entropy_arr, 1.0 - quantile))
        explore = entropy_arr >= threshold
        correct = np.where(explore, forced_any, greedy_arr)
        avg_tokens = 2.0 * (1 + explore.astype(float) * 3)
        gates[f"top_{int(quantile * 100)}pct_entropy"] = {
            "explore_rate": float(explore.mean()),
            "pass_at_1": float(correct.mean()),
            "mean_generated_tokens": float(avg_tokens.mean()),
        }
    return {
        "greedy_pass": float(np.mean(greedy_correct)),
        "greedy_answer_accuracy_given_plan0": float(
            np.mean(
                [
                    is_correct(answer_default(model, a, b, cue, 0), a, b, cue, 0)
                    for a, b, cue in tasks
                ]
            )
        ),
        "skill_accuracy_target_plan": float(forced_correct.mean()),
        "skill_answer_accuracy_given_forced_plan": float(np.mean(skill_answer_correct)),
        "macro_pass": macro_pass,
        "temperature_pass_at_n": pass_at_n,
        "mean_entropy": float(entropy_arr.mean()),
        "mean_default_plan0_probability": float(np.mean(greedy_probs)),
        "entropy_correct_point_biserial": float(
            np.corrcoef(entropy_arr, greedy_arr.astype(float))[0, 1]
        ),
        "entropy_gates": gates,
    }


def consolidate(
    base_model: TinyCausalTransformer,
    train_pairs: list[tuple[int, int]],
    seed: int,
    *,
    steps_per_example: int = 4,
    epochs: int = 10,
) -> tuple[TinyCausalTransformer, list[float]]:
    """Rejection-sample verified rare routes and fine-tune the default policy."""
    seed_everything(seed + 9000)
    examples: list[list[int]] = []
    masks: list[list[int]] = []

    # Verified alternative routes found during exploration on training tasks.
    for cue in (1, 2, 3):
        for a, b in train_pairs:
            answer = answer_skill(base_model, a, b, cue, cue)
            if answer == operation_answer(cue, a, b):
                for _ in range(steps_per_example):
                    examples.append(default_sequence(a, b, cue, cue, answer))
                    masks.append([0, 0, 0, 0, 0, 1, 1])
    # Preserve the habitual route for cue 0.
    for a, b in train_pairs:
        examples.append(default_sequence(a, b, 0, 0, operation_answer(0, a, b)))
        masks.append([0, 0, 0, 0, 0, 1, 1])

    # Replay some skill examples to avoid losing the ability to follow plans.
    rng = np.random.default_rng(seed + 77)
    for _ in range(len(examples) // 3):
        a = int(rng.integers(0, 10))
        b = int(rng.integers(0, 10))
        cue = int(rng.integers(0, 4))
        plan = int(rng.integers(0, 4))
        examples.append(skill_sequence(a, b, cue, plan, operation_answer(plan, a, b)))
        masks.append([0, 0, 0, 0, 0, 0, 1])

    model = TinyCausalTransformer()
    model.load_state_dict(base_model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    x = torch.tensor([seq[:-1] for seq in examples], dtype=torch.long)
    y = torch.tensor([seq[1:] for seq in examples], dtype=torch.long)
    mask = torch.tensor(masks, dtype=torch.bool)
    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x))
        total = 0.0
        for start in range(0, len(x), 128):
            idx = order[start : start + 128]
            logits = model(x[idx])
            loss = F.cross_entropy(logits[mask[idx]], y[idx][mask[idx]])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item()) * len(idx)
        losses.append(total / len(x))
    model.eval()
    return model, losses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "transformer_tail")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=9)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    all_results: list[dict] = []
    rows: list[dict] = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(1234 + seed)
        pairs = [(a, b) for a in range(10) for b in range(10)]
        test_idx = set(rng.choice(len(pairs), size=40, replace=False).tolist())
        train_pairs = [pair for i, pair in enumerate(pairs) if i not in test_idx]
        test_pairs = [pair for i, pair in enumerate(pairs) if i in test_idx]
        data = make_training_data(seed, train_pairs)
        model, base_losses = train_model(data, seed, epochs=args.epochs)
        model.eval()
        before = evaluate_policies(model, test_pairs, seed=seed + 100)
        consolidated, ft_losses = consolidate(model, train_pairs, seed)
        after = evaluate_policies(consolidated, test_pairs, seed=seed + 100)
        result = {
            "seed": seed,
            "train_pairs": len(train_pairs),
            "test_pairs": len(test_pairs),
            "test_tasks": len(test_pairs) * N_PLANS,
            "base_train_loss_start": base_losses[0],
            "base_train_loss_end": base_losses[-1],
            "consolidation_loss_start": ft_losses[0],
            "consolidation_loss_end": ft_losses[-1],
            "before": before,
            "after": after,
        }
        all_results.append(result)
        for phase, payload in (("before_consolidation", before), ("after_consolidation", after)):
            rows.extend(
                [
                    {
                        "seed": seed,
                        "phase": phase,
                        "policy": "greedy_default",
                        "budget_attempts": 1,
                        "generated_tokens": 2,
                        "success_rate": payload["greedy_pass"],
                    },
                    {
                        "seed": seed,
                        "phase": phase,
                        "policy": "temperature_best_of_N",
                        "budget_attempts": 4,
                        "generated_tokens": 8,
                        "success_rate": payload["temperature_pass_at_n"]["4"],
                    },
                    {
                        "seed": seed,
                        "phase": phase,
                        "policy": "temperature_best_of_N",
                        "budget_attempts": 16,
                        "generated_tokens": 32,
                        "success_rate": payload["temperature_pass_at_n"]["16"],
                    },
                    {
                        "seed": seed,
                        "phase": phase,
                        "policy": "macro_plan_exploration",
                        "budget_attempts": 4,
                        "generated_tokens": 8,
                        "success_rate": payload["macro_pass"]["4"],
                    },
                ]
            )
        print(
            f"seed={seed} greedy {before['greedy_pass']:.3f}->{after['greedy_pass']:.3f} "
            f"macro@4 {before['macro_pass']['4']:.3f} "
            f"skill_answer_acc {before['skill_answer_accuracy_given_forced_plan']:.3f}",
            flush=True,
        )

    (args.output_dir / "results.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "policy_summary.csv", index=False)

    # Aggregate by phase and policy/budget.
    agg = (
        frame.groupby(["phase", "policy", "budget_attempts", "generated_tokens"], observed=True)
        .success_rate.agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    agg.to_csv(args.output_dir / "policy_aggregate.csv", index=False)
    _plot_results(all_results, args.output_dir)
    metadata = {
        "seeds": args.seeds,
        "epochs_per_seed": args.epochs,
        "wall_seconds": time.time() - started,
        "device": "cpu",
        "model": {
            "d_model": 64,
            "nhead": 4,
            "layers": 2,
            "dim_feedforward": 128,
            "vocab_size": VOCAB_SIZE,
            "sequence_length": SEQ_LEN,
            "parameters": int(sum(p.numel() for p in model.parameters())),
        },
        "note": (
            "Synthetic mechanism experiment: default training biases route 0; "
            "alternative arithmetic skills are learned in an explicit skill mode. "
            "This tests the controller/reuse hypothesis, not natural-language reasoning."
        ),
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(agg.to_string(index=False))


def _plot_results(results: list[dict], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    # Matching-budget comparison.
    names = ["Greedy\n2 tok", "Temp@4\n8 tok", "Macro@4\n8 tok"]
    before_means = [
        np.mean([r["before"]["greedy_pass"] for r in results]),
        np.mean([r["before"]["temperature_pass_at_n"]["4"] for r in results]),
        np.mean([r["before"]["macro_pass"]["4"] for r in results]),
    ]
    axes[0].bar(names, before_means, color=["#173A5E", "#8FA3B8", "#18A6A6"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Verified success rate")
    axes[0].set_title("Matched-budget exploration")
    for i, v in enumerate(before_means):
        axes[0].text(i, v + 0.02, f"{v:.1%}", ha="center", fontsize=9)

    # Macro pass@K.
    ks = list(range(1, 5))
    means = [np.mean([r["before"]["macro_pass"][str(k)] for r in results]) for k in ks]
    axes[1].plot(ks, means, marker="o", color="#18A6A6", lw=2)
    axes[1].set_xticks(ks)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xlabel("Distinct macro routes tried K")
    axes[1].set_ylabel("At-least-one verified success")
    axes[1].set_title("Rare-hit tail curve")
    axes[1].grid(True, alpha=0.25)

    # Consolidation.
    before = [r["before"]["greedy_pass"] for r in results]
    after = [r["after"]["greedy_pass"] for r in results]
    x = np.arange(len(results))
    axes[2].bar(x - 0.18, before, width=0.36, label="before", color="#8FA3B8")
    axes[2].bar(x + 0.18, after, width=0.36, label="after", color="#F2A51A")
    axes[2].set_xticks(x, [f"s{i}" for i in range(len(results))])
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("Greedy default pass@1")
    axes[2].set_title("Consolidation into default mode")
    axes[2].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "transformer_tail_summary.png", dpi=180)
    plt.close()


if __name__ == "__main__":
    main()
