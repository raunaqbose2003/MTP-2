"""
Experiment 3: Baseline vs DP (accuracy drop and direct comparison).

Outputs: outputs/exp3/ CSVs + figures: accuracy drop, baseline vs DP accuracy curves.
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
    fit_baseline,
    fit_dp,
    load_dataset,
    parse_dataset_arg,
    save_csvs,
    split_preprocess,
)


def run_experiment_3(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, float | int]] = []

    for run in range(cfg.exp1_repeats):
        seed = cfg.base_seed + 200 + run
        X_train, X_test, y_train, y_test = split_preprocess(
            X, y, cfg.test_size, seed
        )
        baseline_metrics = fit_baseline(X_train, y_train, X_test, y_test, seed)

        for epsilon in cfg.epsilons:
            dp_metrics = fit_dp(
                X_train, y_train, X_test, y_test, epsilon=epsilon, random_state=seed
            )
            rows.append(
                {
                    "run": run + 1,
                    "epsilon": epsilon,
                    "baseline_accuracy": baseline_metrics["accuracy"],
                    "dp_accuracy": dp_metrics["accuracy"],
                    "accuracy_drop": baseline_metrics["accuracy"] - dp_metrics["accuracy"],
                }
            )

    full_df = pd.DataFrame(rows)
    summary_df = (
        full_df.groupby("epsilon", as_index=False)
        .agg(
            mean_baseline_accuracy=("baseline_accuracy", "mean"),
            mean_dp_accuracy=("dp_accuracy", "mean"),
            mean_accuracy_drop=("accuracy_drop", "mean"),
            std_accuracy_drop=("accuracy_drop", "std"),
        )
        .sort_values("epsilon")
    )
    return full_df, summary_df


def focused_observations(df_summary_exp3: pd.DataFrame) -> list[str]:
    target_eps = {0.1, 1.0, 10.0}
    subset = df_summary_exp3[df_summary_exp3["epsilon"].isin(target_eps)].copy()
    subset = subset.sort_values("epsilon")

    lines: list[str] = []
    for _, row in subset.iterrows():
        lines.append(
            (
                f"ε={row['epsilon']:.1f}: DP accuracy={row['mean_dp_accuracy']:.4f}, "
                f"baseline={row['mean_baseline_accuracy']:.4f}, "
                f"drop={row['mean_accuracy_drop']:.4f}"
            )
        )

    if len(subset) == 3:
        low = subset.loc[subset["epsilon"] == 0.1, "mean_accuracy_drop"].iloc[0]
        high = subset.loc[subset["epsilon"] == 10.0, "mean_accuracy_drop"].iloc[0]
        lines.append(
            "Observation: accuracy drop is typically largest at ε=0.1 (stronger privacy) "
            "and smaller at ε=10 (weaker privacy)."
        )
        lines.append(
            f"Observed change in mean drop from ε=0.1 to ε=10: {low - high:.4f}."
        )

    return lines


def plot_experiment_3(summary: pd.DataFrame, out_dir: Path) -> None:
    """
    Categories: (1) accuracy drop vs ε, (2) baseline vs DP mean accuracy vs ε.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Category: accuracy drop (baseline - DP)
    plt.figure(figsize=(8, 5))
    plt.errorbar(
        summary["epsilon"],
        summary["mean_accuracy_drop"],
        yerr=summary["std_accuracy_drop"].fillna(0.0),
        marker="d",
        capsize=4,
        color="tab:red",
        label="Mean accuracy drop ± std",
    )
    plt.xscale("log")
    plt.title("Experiment 3: Accuracy drop (baseline − DP) vs ε")
    plt.xlabel("ε (log scale)")
    plt.ylabel("Accuracy drop")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "exp3_accuracy_drop_vs_epsilon.png", dpi=200)
    plt.close()

    # Category: baseline vs DP accuracy (same axes)
    plt.figure(figsize=(8, 5))
    plt.plot(
        summary["epsilon"],
        summary["mean_baseline_accuracy"],
        marker="o",
        color="tab:blue",
        label="Mean baseline accuracy",
    )
    plt.plot(
        summary["epsilon"],
        summary["mean_dp_accuracy"],
        marker="s",
        color="tab:orange",
        label="Mean DP accuracy",
    )
    plt.xscale("log")
    plt.title("Experiment 3: Baseline vs DP mean test accuracy vs ε")
    plt.xlabel("ε (log scale)")
    plt.ylabel("Accuracy")
    plt.ylim(0.0, 1.02)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "exp3_baseline_vs_dp_accuracy_vs_epsilon.png", dpi=200)
    plt.close()


def main(cfg: Config | None = None) -> None:
    cfg = cfg or build_config(parse_dataset_arg())
    out = exp_dir(cfg, "exp3")

    X, y = load_dataset(cfg.dataset_name)
    print(f"[Exp3] Dataset={cfg.dataset_name} | X={X.shape} | y={y.shape}")

    full_df, summary_df = run_experiment_3(X, y, cfg)

    save_csvs(
        out,
        [
            ("exp3_full_results", full_df),
            ("exp3_summary_results", summary_df),
        ],
    )
    print("\n[Exp3] Summary:")
    print(summary_df.to_string(index=False))
    print(f"\n[Exp3] CSVs and figures -> {out.resolve()}")
    print("      (Run experiment_4_focused.py for ε ∈ {0.1, 1, 10} notes.)")
    plot_experiment_3(summary_df, out)


if __name__ == "__main__":
    main()
