from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rayfield.tail import gain_tail_statistics, hit_probability  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "studies" / "mrds_r" / "results" / "y100_validation.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "tail_option")
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--campaigns", type=int, default=50000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(args.input)
    local = frame[frame.policy == "local_only"][
        ["map_idx", "seed", "path_cost", "j_total"]
    ].rename(columns={"path_cost": "local_path", "j_total": "local_j"})
    policies = [x for x in frame.policy.unique() if x != "local_only"]
    thresholds = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
    summary_rows: list[dict[str, float | int | str | None]] = []
    gain_store: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for policy in policies:
        current = frame[frame.policy == policy].merge(local, on=["map_idx", "seed"])
        total_gain = (current["local_j"] - current["j_total"]).to_numpy(dtype=float)
        path_gain = (current["local_path"] - current["path_cost"]).to_numpy(dtype=float)
        gain_store[policy] = (total_gain, path_gain)
        stats = gain_tail_statistics(total_gain, thresholds=thresholds)
        for threshold_key, entry in stats["by_threshold"].items():
            summary_rows.append(
                {
                    "policy": policy,
                    "metric_space": "total_J_gain",
                    "threshold": entry["threshold"],
                    "hits": entry["hits"],
                    "n": stats["n"],
                    "hit_rate": entry["hit_rate"],
                    "conditional_mean_gain": entry["conditional_mean_gain"],
                    "mean_gain": stats["mean_gain"],
                    "median_gain": stats["median_gain"],
                    "max_gain": stats["max_gain"],
                    "min_gain": stats["min_gain"],
                    "p05_gain": stats["p05_gain"],
                    "p95_gain": stats["p95_gain"],
                }
            )
        for threshold_key, entry in gain_tail_statistics(
            path_gain, thresholds=thresholds
        )["by_threshold"].items():
            summary_rows.append(
                {
                    "policy": policy,
                    "metric_space": "path_gain",
                    "threshold": entry["threshold"],
                    "hits": entry["hits"],
                    "n": len(path_gain),
                    "hit_rate": entry["hit_rate"],
                    "conditional_mean_gain": entry["conditional_mean_gain"],
                    "mean_gain": float(np.mean(path_gain)),
                    "median_gain": float(np.median(path_gain)),
                    "max_gain": float(np.max(path_gain)),
                    "min_gain": float(np.min(path_gain)),
                    "p05_gain": float(np.quantile(path_gain, 0.05)),
                    "p95_gain": float(np.quantile(path_gain, 0.95)),
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / "tail_summary.csv", index=False)

    # At-least-one-hit probability under an explicit independent-attempt model.
    hit_rows = []
    for metric_space in ("total_J_gain", "path_gain"):
        for policy in policies:
            entry = summary[
                (summary.policy == policy)
                & (summary.metric_space == metric_space)
                & (summary.threshold == 5.0)
            ].iloc[0]
            p = float(entry["hit_rate"])
            for attempts in (1, 2, 4, 8, 16, 32):
                hit_rows.append(
                    {
                        "policy": policy,
                        "metric_space": metric_space,
                        "p_single": p,
                        "attempts": attempts,
                        "hit_probability_independent_model": hit_probability(p, attempts),
                    }
                )
    hits = pd.DataFrame(hit_rows)
    hits.to_csv(args.output_dir / "hit_probability.csv", index=False)
    _plot_hit_probability(hits, args.output_dir / "hit_probability.png")

    # Reuse simulation. total_gain includes this run's path gain and all scan
    # overhead. If a campaign finds a route with positive path gain G, treating
    # that same route as reusable R times adds (R-1)*G for R>1.
    rng = np.random.default_rng(args.seed)
    reuse_rows = []
    for policy in policies:
        total_gain, path_gain = gain_store[policy]
        n = len(total_gain)
        for attempts in (1, 2, 4, 8):
            idx = rng.integers(0, n, size=(args.campaigns, attempts))
            sampled_total = total_gain[idx]
            sampled_path = path_gain[idx]
            best_path_gain = np.maximum(0.0, sampled_path.max(axis=1))
            for reuse_r in (1, 2, 5, 10, 20, 50, 100):
                utility = sampled_total.sum(axis=1) + (reuse_r - 1) * best_path_gain
                reuse_rows.append(
                    {
                        "policy": policy,
                        "attempts": attempts,
                        "reuse_R": reuse_r,
                        "mean_utility": float(np.mean(utility)),
                        "median_utility": float(np.median(utility)),
                        "prob_positive_utility": float(np.mean(utility > 0.0)),
                        "p05_utility": float(np.quantile(utility, 0.05)),
                        "p95_utility": float(np.quantile(utility, 0.95)),
                    }
                )
    reuse = pd.DataFrame(reuse_rows)
    reuse.to_csv(args.output_dir / "reuse_value.csv", index=False)
    _plot_reuse(reuse, args.output_dir / "reuse_value.png")

    metadata = {
        "input": str(args.input),
        "policies": policies,
        "n_runs_per_policy": {p: len(gain_store[p][0]) for p in policies},
        "thresholds": thresholds,
        "campaigns": args.campaigns,
        "seed": args.seed,
        "important_note": (
            "Hit-probability and reuse curves are model-based extrapolations from "
            "an empirical one-attempt gain distribution. They assume independent "
            "draws from that distribution and are hypotheses, not direct observations."
        ),
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(summary[(summary.metric_space == "total_J_gain") & (summary.threshold == 5.0)].to_string(index=False))


def _plot_hit_probability(frame: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, metric in zip(axes, ("total_J_gain", "path_gain"), strict=True):
        part = frame[frame.metric_space == metric]
        for policy, group in part.groupby("policy"):
            group = group.sort_values("attempts")
            ax.plot(
                group["attempts"],
                group["hit_probability_independent_model"],
                marker="o",
                label=policy,
            )
        ax.set_title(f"At least one gain >= 5 ({metric})")
        ax.set_xlabel("Independent attempts K")
        ax.set_ylabel("Hit probability")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
    axes[1].legend(title="policy", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _plot_reuse(frame: pd.DataFrame, path: Path) -> None:
    part = frame[frame.attempts == 4]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for policy, group in part.groupby("policy"):
        group = group.sort_values("reuse_R")
        axes[0].plot(group["reuse_R"], group["mean_utility"], marker="o", label=policy)
        axes[1].plot(
            group["reuse_R"], group["prob_positive_utility"], marker="o", label=policy
        )
    axes[0].set_title("Mean campaign utility vs route reuse")
    axes[1].set_title("P(utility > 0) vs route reuse")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Reuse multiplier R")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Utility")
    axes[1].set_ylabel("Probability")
    axes[1].legend(title="policy", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


if __name__ == "__main__":
    main()
