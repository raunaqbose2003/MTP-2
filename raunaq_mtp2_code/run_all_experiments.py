"""
Run experiments 1–4 sequentially (separate modules, separate output folders).
"""

from __future__ import annotations

from dp_common import (
    EXPERIMENT_OUTPUT_NAMES,
    build_config,
    load_dataset,
    parse_dataset_arg,
)
from experiment_1_privacy_utility import main as run_exp1
from experiment_2_stability import main as run_exp2
from experiment_3_baseline_vs_dp import main as run_exp3
from experiment_4_focused import main as run_exp4


def main() -> None:
    cfg = build_config(parse_dataset_arg())
    X, y = load_dataset(cfg.dataset_name)
    print(
        f"Dataset: {cfg.dataset_name} | X={X.shape} | y={y.shape}\n"
        "Outputs:\n"
        f"- {cfg.output_root}/{cfg.dataset_name}/{EXPERIMENT_OUTPUT_NAMES['exp1']}\n"
        f"- {cfg.output_root}/{cfg.dataset_name}/{EXPERIMENT_OUTPUT_NAMES['exp2']}\n"
        f"- {cfg.output_root}/{cfg.dataset_name}/{EXPERIMENT_OUTPUT_NAMES['exp3']}\n"
    )

    print("=" * 60)
    print("EXPERIMENT 1 — Privacy–utility")
    print("=" * 60)
    run_exp1(cfg)

    print("\n" + "=" * 60)
    print("EXPERIMENT 2 — Stability / variance")
    print("=" * 60)
    run_exp2(cfg)

    print("\n" + "=" * 60)
    print("EXPERIMENT 3 — Baseline vs DP")
    print("=" * 60)
    run_exp3(cfg)

    print("\n" + "=" * 60)
    print("EXPERIMENT 4 — Focused ε comparison")
    print("=" * 60)
    run_exp4(cfg)

    print("\nKey insights:")
    print(
        "- Strong privacy (low ε) generally adds noise and reduces utility.\n"
        "- As ε increases, DP performance tends to approach the non-private baseline.\n"
        "- This illustrates the privacy–utility trade-off."
    )


if __name__ == "__main__":
    main()
