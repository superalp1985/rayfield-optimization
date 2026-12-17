from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from etmrds.algorithms import ETConfig  # noqa: E402
from etmrds.runner import run_grid  # noqa: E402


def candidates() -> list[tuple[str, ETConfig]]:
    base = ETConfig()
    out: list[tuple[str, ETConfig]] = []
    for threshold in (0.20, 0.35, 0.50, 0.80):
        out.append(
            (
                f"th{threshold:.2f}_c1_p4_r075_base",
                ETConfig(**{**asdict(base), "residual_threshold": threshold}),
            )
        )
    for threshold in (0.35, 0.50):
        out.append(
            (
                f"th{threshold:.2f}_c2_p4_r075_base",
                ETConfig(
                    **{
                        **asdict(base),
                        "residual_threshold": threshold,
                        "consecutive_triggers": 2,
                    }
                ),
            )
        )
    for period in (2, 6, 8):
        out.append(
            (
                f"th0.35_c1_p{period}_r075_base",
                ETConfig(**{**asdict(base), "residual_threshold": 0.35, "period": period}),
            )
        )
    for radius in (0.40, 1.20):
        out.append(
            (
                f"th0.35_c1_p4_r{radius:.2f}_base",
                ETConfig(
                    **{
                        **asdict(base),
                        "residual_threshold": 0.35,
                        "radius_initial": radius,
                    }
                ),
            )
        )
    out.extend(
        [
            (
                "th0.35_profiles_wide",
                ETConfig(
                    **{
                        **asdict(base),
                        "residual_threshold": 0.35,
                        "radii_full": (0.5, 1.5, 3.0),
                        "radii_near": (0.25, 0.75),
                    }
                ),
            ),
            (
                "th0.35_profiles_full4",
                ETConfig(
                    **{
                        **asdict(base),
                        "residual_threshold": 0.35,
                        "radii_full": (0.25, 0.5, 1.0, 2.0),
                    }
                ),
            ),
            (
                "th0.35_profiles_near3",
                ETConfig(
                    **{
                        **asdict(base),
                        "residual_threshold": 0.35,
                        "radii_near": (0.15, 0.3, 0.6),
                    }
                ),
            ),
            (
                "th0.35_shrink075_expand15",
                ETConfig(
                    **{
                        **asdict(base),
                        "residual_threshold": 0.35,
                        "radius_shrink": 0.75,
                        "radius_expand": 1.5,
                    }
                ),
            ),
        ]
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-jobs", type=int, default=12)
    parser.add_argument("--instances", type=int, default=3)
    parser.add_argument("--instance-start", type=int, default=0)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--budget", type=int, default=500)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for name, cfg in candidates():
        print(f"=== {name} ===", flush=True)
        frame = run_grid(
            algorithms=[
                "etmrds_surprise",
                "etmrds_periodic",
                "etmrds_never",
                "etmrds_local",
            ],
            families=["quadratic", "narrow_valley", "ackley", "rastrigin"],
            dims=[2, 5, 10],
            instances_per_cell=args.instances,
            instance_start=args.instance_start,
            reps=args.reps,
            budget=args.budget,
            et_config=asdict(cfg),
            baseline_config={},
            n_jobs=args.n_jobs,
            target_tolerance=0.01,
            output_path=args.output_dir / f"{name}.csv",
            phase=name,
        )
        manifest.append({"name": name, "config": asdict(cfg), "rows": len(frame)})
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
