"""
Legacy entry point: runs the full pipeline via `run_all_experiments`.

Experiments live in separate modules:
  - experiment_1_privacy_utility.py  -> outputs/exp1/
  - experiment_2_stability.py        -> outputs/exp2/
  - experiment_3_baseline_vs_dp.py   -> outputs/exp3/
  - experiment_4_focused.py          -> reads exp3 summary

Shared code: dp_common.py
"""

from __future__ import annotations

from run_all_experiments import main


if __name__ == "__main__":
    main()
