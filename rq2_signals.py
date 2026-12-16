"""RQ2: value of upstream visibility by feature set (A internal, B + tier 2, C + tier 3) and lead
horizon (0, 2, 8 weeks).

Prediction task: at time t - h, estimate whether an order placed at time t will be late, using only
the supply-chain state observed at t - h (reactor queue, TMGa and substrate stock, gallium export-control
status). Order attributes (size, runs, quoted lead time) are not used at any horizon because they do not
exist before the order is placed; this keeps the comparison across horizons like-for-like. Each model uses the calibrated distributional method. Five rotations
(each replication once as the test set); evaluated in the normal period (years 1-4) and the
shock period (years 5-6). Differences between feature sets get block-bootstrap confidence intervals.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, average_precision_score

from paths import DATASET, result
from rq1_data import TRAIN_PERIOD_END
from rq1_model import fit_quantile_models, predict_distribution, three_outputs
from rq1_calibration import apply_shifts, calibrate
from stats_utils import block_ids

HORIZONS = [0, 14, 56]
SEEDS = [1, 2, 3, 4, 5]
N_BOOT = 1000


def feature_sets(h):
    """Signals as observed h days before the order (h = 0: at the order)."""
    if h == 0:
        q, t, s, g = "queue_at_order", "tmga_at_order", "sub_at_order", "ga_shock"
    else:
        q, t, s, g = f"queue_lag{h}", f"tmga_lag{h}", f"sub_lag{h}", f"ga_shock_lag{h}"
    a = [q]
    b = a + [t, s]
    return {"A internal": a, "B +tier2": b, "C +tier3": b + [g]}


def predict_all(train, calib, tests):
    """Calibrated P(late) and interval coverage for every feature set and horizon."""
    out = []
    for h in HORIZONS:
        for set_name, feats in feature_sets(h).items():
            models = fit_quantile_models(train, feats, n_estimators=200)
            pc = predict_distribution(models, calib, feats)
            shifts, iso = calibrate(pc, calib)
            for world, test in tests.items():
                _, p, lo, up = three_outputs(apply_shifts(predict_distribution(models, test, feats), shifts))
                y = test["delay_days"].values
                out.append(pd.DataFrame({
                    "horizon weeks": h // 7, "features": set_name, "world": world,
                    "seed": test["seed"].values, "order_id": test["order_id"].values,
                    "order_date": test["order_date"].values, "late": test["late"].values,
                    "p": iso.predict(p), "covered": ((y >= lo) & (y <= up)).astype(float)}))
    return pd.concat(out, ignore_index=True)


def run_rotations(df):
    normal = df["order_date"] < TRAIN_PERIOD_END
    preds = []
    for s in SEEDS:
        c = SEEDS[s % 5]
        train = df[normal & ~df["seed"].isin([s, c])]
        calib = df[normal & (df["seed"] == c)]
        tests = {"normal": df[normal & (df["seed"] == s)], "shock": df[~normal & (df["seed"] == s)]}
        preds.append(predict_all(train, calib, tests))
        print(f"rotation {s} done")
    return pd.concat(preds, ignore_index=True)


def summarise(preds):
    rows = []
    for key, g in preds.groupby(["world", "features", "horizon weeks"]):
        per_seed = g.groupby("seed").apply(lambda x: average_precision_score(x["late"], x["p"]), include_groups=False)
        rows.append({"world": key[0], "features": key[1], "horizon weeks": key[2],
                     "PR-AUC": per_seed.mean(), "PR-AUC sd": per_seed.std(),
                     "Brier": brier_score_loss(g["late"], g["p"]), "coverage": g["covered"].mean()})
    return pd.DataFrame(rows)


def pr_auc_difference(preds, world, h, better, worse, rng):
    """Pooled PR-AUC difference (better - worse) with a block-bootstrap 95% CI."""
    a = preds[(preds["world"] == world) & (preds["horizon weeks"] == h) & (preds["features"] == better)]
    b = preds[(preds["world"] == world) & (preds["horizon weeks"] == h) & (preds["features"] == worse)]
    a, b = a.sort_values(["seed", "order_id"]), b.sort_values(["seed", "order_id"])
    late, pa, pb = a["late"].values, a["p"].values, b["p"].values
    blocks = block_ids(a)
    uniq, inv = np.unique(blocks, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    diffs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
        if late[idx].sum() == 0:
            continue
        diffs.append(average_precision_score(late[idx], pa[idx]) - average_precision_score(late[idx], pb[idx]))
    point = average_precision_score(late, pa) - average_precision_score(late, pb)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return point, lo, hi


def comparisons(preds, worlds):
    rng = np.random.default_rng(0)
    rows = []
    for world in worlds:
        for h in [0, 2, 8]:
            for better, worse in [("B +tier2", "A internal"), ("C +tier3", "B +tier2")]:
                d, lo, hi = pr_auc_difference(preds, world, h, better, worse, rng)
                rows.append({"world": world, "horizon weeks": h, "comparison": f"{better[0]} - {worse[0]}",
                             "PR-AUC diff": d, "ci_low": lo, "ci_high": hi, "significant": not (lo <= 0 <= hi)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    preds = run_rotations(pd.read_csv(DATASET))
    summary = summarise(preds)
    summary.to_csv(result("rq2_results.csv"), index=False)
    diffs = comparisons(preds, ["normal", "shock"])
    diffs.to_csv(result("rq2_differences.csv"), index=False)
    pd.set_option("display.width", 160)
    print("\nPR-AUC, mean over 5 rotations:")
    print(summary.pivot_table(index=["world", "features"], columns="horizon weeks", values="PR-AUC").round(3).to_string())
    print("\nCoverage of the 80% interval:")
    print(summary.pivot_table(index=["world", "features"], columns="horizon weeks", values="coverage").round(3).to_string())
    print("\nPR-AUC differences, pooled, 95% block-bootstrap CI:")
    print(diffs.round(3).to_string(index=False))
