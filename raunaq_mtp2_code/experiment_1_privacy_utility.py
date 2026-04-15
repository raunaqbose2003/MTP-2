"""
Experiment 1: Privacy–utility trade-off (DP logistic regression across epsilon).

Outputs: outputs/exp1/ CSVs + figures for accuracy and F1.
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


def run_experiment_1(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, float | int]] = []

    for epsilon in cfg.epsilons:
        for run in range(cfg.exp1_repeats):
            seed = cfg.base_seed + run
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
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_f1=("f1", "mean"),
            std_f1=("f1", "std"),
        )
        .sort_values("epsilon")
    )
    return full_df, summary_df


def plot_experiment_1(summary: pd.DataFrame, out_dir: Path) -> None:
    """One figure per metric category: accuracy, F1."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Category: Accuracy
    plt.figure(figsize=(8, 5))
    plt.errorbar(
        summary["epsilon"],
        summary["mean_accuracy"],
        yerr=summary["std_accuracy"].fillna(0.0),
        marker="o",
        capsize=4,
        color="tab:blue",
        label="Mean accuracy ± std",
    )
    plt.xscale("log")
    plt.title("Experiment 1: Accuracy vs ε (DP Logistic Regression)")
    plt.xlabel("ε (log scale)")
    plt.ylabel("Accuracy")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "exp1_accuracy_vs_epsilon.png", dpi=200)
    plt.close()

    # Category: F1 score
    plt.figure(figsize=(8, 5))
    plt.errorbar(
        summary["epsilon"],
        summary["mean_f1"],
        yerr=summary["std_f1"].fillna(0.0),
        marker="s",
        capsize=4,
        color="tab:orange",
        label="Mean F1 ± std",
    )
    plt.xscale("log")
    plt.title("Experiment 1: F1 score vs ε (DP Logistic Regression)")
    plt.xlabel("ε (log scale)")
    plt.ylabel("F1 score")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "exp1_f1_vs_epsilon.png", dpi=200)
    plt.close()


def main(cfg: Config | None = None) -> None:
    cfg = cfg or build_config(parse_dataset_arg())
    out = exp_dir(cfg, "exp1")

    X, y = load_dataset(cfg.dataset_name)
    print(f"[Exp1] Dataset={cfg.dataset_name} | X={X.shape} | y={y.shape}")

    full_df, summary_df = run_experiment_1(X, y, cfg)

    save_csvs(
        out,
        [
            ("exp1_full_results", full_df),
            ("exp1_summary_results", summary_df),
        ],
    )
    print("\n[Exp1] Summary:")
    print(summary_df.to_string(index=False))
    print(f"\n[Exp1] CSVs and figures -> {out.resolve()}")

    plot_experiment_1(summary_df, out)


if __name__ == "__main__":
    main()
