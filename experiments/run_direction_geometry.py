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

from rayfield.geometry import (  # noqa: E402
    direction_frame,
    frame_statistics,
    gradient_noise_mse,
    monte_carlo_covering_radius,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "direction_geometry")
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--probes", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dims = (2, 5, 10, 20)
    ratios = (0.5, 1.0, 2.0, 4.0, 8.0)
    methods = ("gaussian", "antipodal")
    rows: list[dict[str, float | int | str | bool]] = []
    master = np.random.SeedSequence(args.seed)
    children = master.spawn(
        len(dims) * (len(ratios) * len(methods) + 1) * args.reps
    )
    child_iter = iter(children)

    for dim in dims:
        for ratio in ratios:
            n_dirs = max(2, int(round(ratio * dim)))
            if n_dirs % 2 == 1 and ratio in (0.5, 1.0):
                n_dirs += 1
            for method in methods:
                if method == "antipodal" and n_dirs % 2:
                    n_dirs += 1
                for rep in range(args.reps):
                    rng = np.random.default_rng(next(child_iter))
                    directions = direction_frame(dim, n_dirs, method, rng)
                    stats = frame_statistics(directions)
                    coverage = monte_carlo_covering_radius(
                        directions, rng, n_probes=args.probes
                    )
                    mse = gradient_noise_mse(directions)
                    rows.append(
                        {
                            **stats,
                            **coverage,
                            "method": method,
                            "rep": rep,
                            "condition_number": (
                                stats["condition_number"]
                                if np.isfinite(stats["condition_number"])
                                else np.nan
                            ),
                            "gradient_noise_mse": mse if np.isfinite(mse) else np.nan,
                        }
                    )

    # Exact orthogonal-antipodal reference with N = 2d.
    for dim in dims:
        for rep in range(args.reps):
            rng = np.random.default_rng(next(child_iter))
            directions = direction_frame(dim, 2 * dim, "orthogonal_antipodal", rng)
            stats = frame_statistics(directions)
            coverage = monte_carlo_covering_radius(directions, rng, n_probes=args.probes)
            rows.append(
                {
                    **stats,
                    **coverage,
                    "method": "orthogonal_antipodal",
                    "rep": rep,
                    "gradient_noise_mse": gradient_noise_mse(directions),
                }
            )

    raw = pd.DataFrame(rows)
    raw.to_csv(args.output_dir / "raw.csv", index=False)
    summary = (
        raw.groupby(["method", "dim", "ratio_N_over_d", "n_directions"], observed=True)
        .agg(
            full_rank_rate=("full_rank", "mean"),
            condition_median=("condition_number", "median"),
            gradient_mse_mean=("gradient_noise_mse", "mean"),
            gradient_mse_median=("gradient_noise_mse", "median"),
            coverage_mean=("covering_radius_mean", "mean"),
            coverage_std=("covering_radius_mean", "std"),
            coverage_p95_mean=("covering_radius_p95", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(args.output_dir / "summary.csv", index=False)

    _plot_metric(
        summary,
        "gradient_mse_mean",
        "Gradient estimation MSE under unit directional-derivative noise",
        args.output_dir / "gradient_mse.png",
        logy=True,
    )
    _plot_metric(
        summary,
        "coverage_mean",
        "Projective spherical covering radius",
        args.output_dir / "covering_radius.png",
        logy=False,
    )
    _plot_metric(
        summary,
        "condition_median",
        "Directional frame condition number",
        args.output_dir / "condition_number.png",
        logy=True,
    )
    metadata = {
        "dims": dims,
        "ratios": ratios,
        "methods": ["gaussian", "antipodal", "orthogonal_antipodal"],
        "reps": args.reps,
        "probes": args.probes,
        "seed": args.seed,
        "rows": len(raw),
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))


def _plot_metric(
    summary: pd.DataFrame,
    metric: str,
    title: str,
    path: Path,
    *,
    logy: bool,
) -> None:
    plot_data = summary[summary.method != "orthogonal_antipodal"].copy()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, dim in zip(axes.flat, sorted(plot_data.dim.unique()), strict=True):
        part = plot_data[plot_data.dim == dim]
        for method, group in part.groupby("method"):
            group = group.sort_values("ratio_N_over_d")
            y = group[metric].clip(lower=1e-12) if logy else group[metric]
            ax.plot(
                group["ratio_N_over_d"],
                y,
                marker="o",
                label=f"{method} (N/d)",
            )
        orth = summary[
            (summary.dim == dim) & (summary.method == "orthogonal_antipodal")
        ]
        if len(orth):
            y = orth[metric].iloc[0]
            if logy:
                y = max(y, 1e-12)
            ax.scatter([2.0], [y], color="black", marker="*", s=110, label="orthogonal antipodal")
        if logy:
            ax.set_yscale("log")
        ax.set_title(f"d = {dim}")
        ax.set_xlabel("N / d")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


if __name__ == "__main__":
    main()
