"""
Experiment 4: Focused comparison at ε ∈ {0.1, 1, 10} (uses exp3 summary CSV).

Run after `experiment_3_baseline_vs_dp.py` or `run_all_experiments.py`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from dp_common import Config, build_config, exp_dir, parse_dataset_arg
from experiment_3_baseline_vs_dp import focused_observations


def main(cfg: Config | None = None) -> None:
    cfg = cfg or build_config(parse_dataset_arg())
    path = exp_dir(cfg, "exp3") / "exp3_summary_results.csv"
    if not path.exists():
        print(
            f"Missing {path}. Run experiment_3_baseline_vs_dp.py (or run_all_experiments.py) first."
        )
        return

    summary = pd.read_csv(path)
    print("[Exp4] Focused comparison (ε = 0.1, 1, 10):")
    for line in focused_observations(summary):
        print(f"  - {line}")


if __name__ == "__main__":
    main()
