"""RQ1 across five rotations (each replication serves once as the test set), with paired
block-bootstrap confidence intervals for the differences between methods.
"""
import numpy as np
import pandas as pd

from paths import DATASET, result
from rq1_data import TARGET, TRAIN_PERIOD_END
from rq1_model import LATE_TOLERANCE, scores
from rq1_evaluate import separate_models, separate_models_calibrated, calibrated_model
from stats_utils import block_ids, paired_ci, fmt

SEEDS = [1, 2, 3, 4, 5]
METHODS = {"B3 three separate": None, "B3c three separate, calibrated": None, "Calibrated distribution": None}


def per_order(name, test, d, p, lo, up):
    y, late = test[TARGET].values, test["late"].values
    return pd.DataFrame({"method": name, "seed": test["seed"].values, "order_date": test["order_date"].values,
                         "sq_err": (p - late) ** 2, "abs_err": np.abs(y - d),
                         "covered": ((y >= lo) & (y <= up)).astype(float), "width": up - lo,
                         "disagree": ((d > LATE_TOLERANCE) != (p > 0.5)).astype(float)})


if __name__ == "__main__":
    df = pd.read_csv(DATASET)
    df = df[df["order_date"] < TRAIN_PERIOD_END]
    rows, orders = [], []
    for s in SEEDS:
        c = SEEDS[s % 5]
        test, calib = df[df["seed"] == s], df[df["seed"] == c]
        train = df[~df["seed"].isin([s, c])]
        y, late = test[TARGET].values, test["late"].values
        outputs = {"B3 three separate": separate_models(train, test),
                   "B3c three separate, calibrated": separate_models_calibrated(train, calib, test),
                   "Calibrated distribution": calibrated_model(train, calib, test)}
        for name, out in outputs.items():
            rows.append({**scores(name, y, late, *out), "test seed": s})
            orders.append(per_order(name, test, *out))
        print(f"rotation {s}: test seed {s}, calibration seed {c}")

    res = pd.DataFrame(rows)
    res.to_csv(result("rq1_rotation_results.csv"), index=False)
    metrics = ["MAE days", "Brier", "PR-AUC", "coverage 80%", "width days", "disagree"]
    pd.set_option("display.width", 200)
    print(res.groupby("method")[metrics].agg(["mean", "std"]).round(3).T.to_string())

    po = pd.concat(orders, ignore_index=True)
    ours = po[po["method"] == "Calibrated distribution"].reset_index(drop=True)
    blocks = block_ids(ours)
    ci_rows = []
    print("\nCalibrated distribution minus baseline, mean [95% block-bootstrap CI]  (* = CI excludes 0):")
    for base in ["B3 three separate", "B3c three separate, calibrated"]:
        other = po[po["method"] == base].reset_index(drop=True)
        print(f"\n  vs {base}")
        for col, label in [("sq_err", "Brier"), ("abs_err", "MAE days"), ("covered", "coverage"),
                           ("width", "width days"), ("disagree", "disagreement")]:
            m, lo, hi = paired_ci(ours[col] - other[col], blocks)
            ci_rows.append({"baseline": base, "metric": label, "diff": m, "ci_low": lo, "ci_high": hi})
            print(f"    {label:13s} {fmt(m, lo, hi)}")
    pd.DataFrame(ci_rows).to_csv(result("rq1_paired_ci.csv"), index=False)
