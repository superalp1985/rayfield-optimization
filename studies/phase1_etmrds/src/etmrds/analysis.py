from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _instance_means(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(["family", "dim", "instance_idx", "algorithm"], observed=True)[
            "normalized_gap"
        ]
        .mean()
        .unstack("algorithm")
    )


def _bootstrap_mean_diff(
    values: np.ndarray, rng: np.random.Generator, n_boot: int = 10000
) -> tuple[float, float, float]:
    n = len(values)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize(frame: pd.DataFrame, out_dir: Path, n_boot: int = 10000) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = frame.copy()
    frame["curve"] = frame["curve_json"].map(json.loads)
    frame["stats"] = frame["stats_json"].map(json.loads)

    overall = (
        frame.groupby("algorithm")
        .agg(
            median_gap=("normalized_gap", "median"),
            mean_gap=("normalized_gap", "mean"),
            std_gap=("normalized_gap", "std"),
            p90_gap=("normalized_gap", lambda x: x.quantile(0.90)),
            p95_gap=("normalized_gap", lambda x: x.quantile(0.95)),
            hit_rate=("target_reached", "mean"),
            median_queries_to_target=("queries_to_target", "median"),
            median_seconds=("elapsed_seconds", "median"),
        )
        .sort_values("mean_gap")
    )
    overall.to_csv(out_dir / "overall_metrics.csv")

    by_family = (
        frame.groupby(["family", "algorithm"])
        .normalized_gap.mean()
        .unstack("algorithm")
    )
    by_family.to_csv(out_dir / "mean_gap_by_family.csv")
    by_dim = (
        frame.groupby(["dim", "algorithm"])
        .normalized_gap.mean()
        .unstack("algorithm")
    )
    by_dim.to_csv(out_dir / "mean_gap_by_dim.csv")

    family_dim = (
        frame.groupby(["family", "dim", "algorithm"])
        .agg(
            mean_gap=("normalized_gap", "mean"),
            median_gap=("normalized_gap", "median"),
            hit_rate=("target_reached", "mean"),
            mean_queries_to_target=("queries_to_target", "mean"),
        )
        .reset_index()
    )
    family_dim.to_csv(out_dir / "metrics_by_family_dim.csv", index=False)

    inst = _instance_means(frame)
    rng = np.random.default_rng(20261217)
    comparisons: dict[str, Any] = {}
    pairs = [
        ("etmrds_surprise", "etmrds_periodic"),
        ("etmrds_surprise", "etmrds_never"),
        ("etmrds_surprise", "etmrds_local"),
        ("etmrds_surprise", "cmaes"),
        ("etmrds_surprise", "cobyqa"),
    ]
    for proposed, baseline in pairs:
        if proposed not in inst or baseline not in inst:
            continue
        diff = (inst[baseline] - inst[proposed]).to_numpy(dtype=float)
        mean, lo, hi = _bootstrap_mean_diff(diff, rng, n_boot=n_boot)
        rel = mean / max(float(inst[baseline].mean()), 1e-12)
        comparisons[f"{proposed}_vs_{baseline}"] = {
            "mean_improvement_baseline_minus_proposed": mean,
            "cluster_bootstrap_ci95": [lo, hi],
            "relative_improvement_over_baseline_mean": rel,
            "ci_excludes_zero_positive": bool(lo > 0.0),
            "instances_proposed_better": int(np.sum(diff > 0.0)),
            "instances_tied": int(np.sum(np.isclose(diff, 0.0, atol=1e-12))),
            "instances_baseline_better": int(np.sum(diff < 0.0)),
            "n_instances": int(len(diff)),
        }
    (out_dir / "paired_cluster_bootstrap.json").write_text(
        json.dumps(comparisons, indent=2), encoding="utf-8"
    )

    periodic = family_dim[family_dim.algorithm == "etmrds_periodic"].set_index(
        ["family", "dim"]
    )["mean_gap"]
    surprise = family_dim[family_dim.algorithm == "etmrds_surprise"].set_index(
        ["family", "dim"]
    )["mean_gap"]
    paired_cells = pd.DataFrame(
        {
            "surprise": surprise,
            "periodic": periodic,
            "improvement_periodic_minus_surprise": periodic - surprise,
            "relative_improvement": (periodic - surprise) / periodic.clip(lower=1e-12),
        }
    )
    paired_cells.to_csv(out_dir / "paired_by_family_dim.csv")
    family_improvement = (
        paired_cells.groupby("family")[
            ["surprise", "periodic", "improvement_periodic_minus_surprise", "relative_improvement"]
        ]
        .mean()
    )
    family_improvement.to_csv(out_dir / "paired_by_family.csv")
    dim_improvement = (
        paired_cells.groupby("dim")[
            ["surprise", "periodic", "improvement_periodic_minus_surprise", "relative_improvement"]
        ]
        .mean()
    )
    dim_improvement.to_csv(out_dir / "paired_by_dim.csv")

    gate = {
        "reference_pair": "etmrds_surprise vs etmrds_periodic",
        "mean_gain_vs_periodic": comparisons["etmrds_surprise_vs_etmrds_periodic"],
        "family_positive_count": int(
            (
                family_improvement["improvement_periodic_minus_surprise"] > 0.0
            ).sum()
        ),
        "families_tested": int(len(family_improvement)),
        "dimension_positive_count": int(
            (
                dim_improvement["improvement_periodic_minus_surprise"] > 0.0
            ).sum()
        ),
        "dimensions_tested": int(len(dim_improvement)),
        "pre_registered_family_requirement": "3 of 4 families positive",
        "pre_registered_dimension_requirement": "2 of 3 dimensions positive",
        "passed_family_requirement": bool(
            int((family_improvement["improvement_periodic_minus_surprise"] > 0.0).sum())
            >= 3
        ),
        "passed_dimension_requirement": bool(
            int((dim_improvement["improvement_periodic_minus_surprise"] > 0.0).sum())
            >= 2
        ),
        "best_overall_mean_algorithm": str(overall.index[0]),
        "etmrds_beats_best_external_on_mean": bool(
            overall.loc["etmrds_surprise", "mean_gap"]
            < overall.drop(index=[x for x in overall.index if str(x).startswith("etmrds_")])[
                "mean_gap"
            ].min()
        ),
    }
    gate["passed_gate_I_general_claim"] = bool(
        gate["passed_family_requirement"]
        and gate["passed_dimension_requirement"]
        and comparisons["etmrds_surprise_vs_etmrds_periodic"][
            "ci_excludes_zero_positive"
        ]
        and comparisons["etmrds_surprise_vs_etmrds_periodic"][
            "relative_improvement_over_baseline_mean"
        ]
        >= 0.05
    )
    (out_dir / "gate_assessment.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )

    curve_rows = []
    for _, row in frame.iterrows():
        for q, value in row["curve"].items():
            curve_rows.append(
                {
                    "algorithm": row["algorithm"],
                    "family": row["family"],
                    "dim": row["dim"],
                    "q": int(q),
                    "normalized_gap": value,
                }
            )
    curves = pd.DataFrame(curve_rows)
    curve_summary = (
        curves.groupby(["q", "algorithm"])
        .agg(
            mean_gap=("normalized_gap", "mean"),
            median_gap=("normalized_gap", "median"),
        )
        .reset_index()
    )
    curve_summary.to_csv(out_dir / "anytime_curve_summary.csv", index=False)

    trigger_rows = []
    for alg in ("etmrds_surprise", "etmrds_periodic", "etmrds_never", "etmrds_local"):
        subset = frame[frame.algorithm == alg]
        for _, row in subset.iterrows():
            s = row["stats"]
            trigger_rows.append(
                {
                    "algorithm": alg,
                    "family": row["family"],
                    "dim": row["dim"],
                    "rounds": s.get("rounds", 0),
                    "near_rounds": s.get("near_rounds", 0),
                    "full_rounds": s.get("full_rounds", 0),
                    "surprise_triggers": s.get("surprise_triggers", 0),
                    "refresh_query_cost": s.get("refresh_query_cost", 0),
                    "near_query_cost": s.get("near_query_cost", 0),
                    "accepted_moves": s.get("accepted_moves", 0),
                    "cache_moves": s.get("cache_moves", 0),
                }
            )
    triggers = pd.DataFrame(trigger_rows)
    trigger_summary = triggers.groupby("algorithm").mean(numeric_only=True)
    trigger_summary.to_csv(out_dir / "mechanism_summary.csv")

    _plot_metric_bars(by_family, out_dir / "mean_gap_by_family.png", "Mean normalized gap by family")
    _plot_anytime(curve_summary, out_dir / "anytime_curve.png")
    _plot_distributions(frame, out_dir / "gap_distribution.png")
    return {
        "overall": overall.reset_index().to_dict(orient="records"),
        "gate": gate,
        "comparisons": comparisons,
    }


def _plot_metric_bars(table: pd.DataFrame, path: Path, title: str) -> None:
    ax = table.plot(kind="bar", figsize=(12, 6))
    ax.set_yscale("log")
    ax.set_ylabel("Mean normalized gap (log scale)")
    ax.set_xlabel("")
    ax.set_title(title)
    ax.legend(title="algorithm", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _plot_anytime(curves: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for alg, subset in curves.groupby("algorithm"):
        subset = subset.sort_values("q")
        ax.plot(subset["q"], subset["mean_gap"], marker="o", label=alg)
    ax.set_yscale("log")
    ax.set_xlabel("Function evaluations")
    ax.set_ylabel("Mean normalized gap (log scale)")
    ax.set_title("Anytime performance on sealed test set")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _plot_distributions(frame: pd.DataFrame, path: Path) -> None:
    order = (
        frame.groupby("algorithm").normalized_gap.mean().sort_values().index.tolist()
    )
    data = [
        np.clip(frame.loc[frame.algorithm == alg, "normalized_gap"].to_numpy(), 1e-12, 1.0)
        for alg in order
    ]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.boxplot(data, tick_labels=order, showfliers=False)
    ax.set_yscale("log")
    ax.set_ylabel("Normalized gap at 500 evaluations (log scale)")
    ax.set_title("Sealed test distribution by algorithm")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    result = summarize(frame, args.output_dir, args.bootstrap)
    print(json.dumps(result["gate"], indent=2))


if __name__ == "__main__":
    main()
