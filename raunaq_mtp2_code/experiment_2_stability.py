"""
Experiment 2: Stability / variance (multiple runs per epsilon).

Outputs: outputs/exp2/ CSVs + figures for variance of accuracy and variance of F1.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from dp_common import (
    Config,
    build_config,
    exp_dir,
    fit_dp,
    load_dataset,
    parse_dataset_arg,
    save_csvs,
    split_preprocess,
)


def run_experiment_2(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, float | int]] = []

    for epsilon in cfg.epsilons:
        for run in range(cfg.exp2_repeats):
            seed = cfg.base_seed + 100 + run
            X_train, X_test, y_train, y_test = split_preprocess(
                X, y, cfg.test_size, seed
            )
            metrics = fit_dp(
                X_train, y_train, X_test, y_test, epsilon=epsilon, random_state=seed
            )
            rows.append(
                {
                    "epsilon": epsilon,
                    "run": run + 1,
                    "accuracy": metrics["accuracy"],
                    "f1": metrics["f1"],
                }
            )

    full_df = pd.DataFrame(rows)
    summary_df = (
        full_df.groupby("epsilon", as_index=False)
        .agg(
            variance_accuracy=("accuracy", "var"),
            variance_f1=("f1", "var"),
        )
        .sort_values("epsilon")
    )
    return full_df, summary_df


def plot_experiment_2(summary: pd.DataFrame, out_dir: Path) -> None:
    """One figure per category: variance of accuracy, variance of F1."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(
        summary["epsilon"],
        summary["variance_accuracy"].fillna(0.0),
        marker="^",
        color="tab:green",
        label="Var(accuracy)",
    )
    plt.xscale("log")
    plt.title("Experiment 2: Variance of accuracy vs ε")
    plt.xlabel("ε (log scale)")
    plt.ylabel("Variance of accuracy")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "exp2_variance_accuracy_vs_epsilon.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        summary["epsilon"],
        summary["variance_f1"].fillna(0.0),
        marker="d",
        color="tab:purple",
        label="Var(F1)",
    )
    plt.xscale("log")
    plt.title("Experiment 2: Variance of F1 vs ε")
    plt.xlabel("ε (log scale)")
    plt.ylabel("Variance of F1")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "exp2_variance_f1_vs_epsilon.png", dpi=200)
    plt.close()


def main(cfg: Config | None = None) -> None:
    cfg = cfg or build_config(parse_dataset_arg())
    out = exp_dir(cfg, "exp2")

    X, y = load_dataset(cfg.dataset_name)
    print(f"[Exp2] Dataset={cfg.dataset_name} | X={X.shape} | y={y.shape}")

    full_df, summary_df = run_experiment_2(X, y, cfg)

    save_csvs(
        out,
        [
            ("exp2_full_results", full_df),
            ("exp2_summary_results", summary_df),
        ],
    )
    print("\n[Exp2] Summary:")
    print(summary_df.to_string(index=False))
    print(f"\n[Exp2] CSVs and figures -> {out.resolve()}")

    plot_experiment_2(summary_df, out)


if __name__ == "__main__":
    main()
