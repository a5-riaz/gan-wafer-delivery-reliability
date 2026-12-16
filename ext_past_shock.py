"""Extension of RQ2: training history containing one earlier gallium shock (days 720-840).
Tests whether the tier-3 signal adds value once it has been observed in training.
"""
import pandas as pd

import simulator
import ground_truth
from paths import DATASET_PAST_SHOCK, result
from rq1_data import TRAIN_PERIOD_END
from rq2_signals import run_rotations, summarise, comparisons

PAST_SHOCK = ("R3_gallium_past", 720, 840)


def ga_shock_with_past(day):
    return simulator._episode_active(day, ("R3_gallium_past", "R3_gallium", "R4_correlated"), "gallium")


def build():
    simulator.REGIMES = simulator.REGIMES + [PAST_SHOCK]
    simulator.ga_shock_on = ga_shock_with_past
    parts = []
    for seed in [1, 2, 3, 4, 5]:
        df = ground_truth.ground_truth(seed)
        df.insert(0, "seed", seed)
        parts.append(df)
    data = pd.concat(parts, ignore_index=True)
    data.to_csv(DATASET_PAST_SHOCK, index=False)
    return data


if __name__ == "__main__":
    df = build()
    trained = df[df["order_date"] < TRAIN_PERIOD_END]
    print(f"past shock: late share {df.loc[df['regime'] == 'R3_gallium_past', 'late'].mean():.1%}, "
          f"training orders with ga_shock = 1: {int(trained['ga_shock'].sum())}")
    preds = run_rotations(df)
    preds = preds[preds["world"] == "shock"]
    summary = summarise(preds).drop(columns="world")
    summary.to_csv(result("ext_past_shock_results.csv"), index=False)
    diffs = comparisons(preds, ["shock"])
    diffs.to_csv(result("ext_past_shock_differences.csv"), index=False)
    pd.set_option("display.width", 160)
    print("\nShock period, PR-AUC, mean over 5 rotations:")
    print(summary.pivot_table(index="features", columns="horizon weeks", values="PR-AUC").round(3).to_string())
    print("\nCoverage:")
    print(summary.pivot_table(index="features", columns="horizon weeks", values="coverage").round(3).to_string())
    print("\nPR-AUC differences, pooled, 95% block-bootstrap CI:")
    print(diffs.round(3).to_string(index=False))
