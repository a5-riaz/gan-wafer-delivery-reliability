"""RQ1 supporting checks on the calibration design and on how P(late) is read from the distribution.

Check 1, re-use of the calibration replication. The conformal shifts and the isotonic map are both
fitted on the calibration replication. Three designs are compared on the held-out test replication:
  same set   - shifts and isotonic both fitted on the whole calibration replication (earlier design)
  split      - the calibration replication is divided into alternating 30-day blocks; shifts are learned
               on one half and isotonic on the other half
  cross-fit  - shifts learned on the whole calibration replication are used for the test set, but the
               isotonic map is fitted on out-of-fold probabilities: each half's P(late) comes from shifts
               learned on the other half (method used in RQ1, `calibrate` in rq1_calibration.py)
  no isotonic - shifts only, P(late) read directly from the distribution

Check 2, the tails of the distribution. P(late) = 1 - F(2 days), where F joins the 19 quantiles with
straight lines and is clipped (F = 0 below q05, F = 1 above q95). The alternative extends the first and
last line segments linearly until F reaches 0 or 1. The share of test orders affected by clipping and
the calibration within those orders are reported.
All results are on the test replication, averaged over the five rotations used for RQ1.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from paths import DATASET, result
from rq1_calibration import apply_shifts, learn_isotonic, learn_shifts
from rq1_data import TARGET, TRAIN_PERIOD_END
from rq1_model import LATE_TOLERANCE, QUANTILES, fit_quantile_models, predict_distribution, three_outputs

SEEDS = [1, 2, 3, 4, 5]
Q = np.array(QUANTILES)


def ece(p, y, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


def p_late_extended(pred):
    """P(late) with the end segments extended linearly instead of clipping at q05 and q95."""
    out = np.empty(len(pred))
    for i, row in enumerate(pred):
        x = LATE_TOLERANCE
        if row[0] <= x <= row[-1]:
            f = np.interp(x, row, Q)
        elif x < row[0]:
            slope = (Q[1] - Q[0]) / max(row[1] - row[0], 1e-6)
            f = max(0.0, Q[0] - slope * (row[0] - x))
        else:
            slope = (Q[-1] - Q[-2]) / max(row[-1] - row[-2], 1e-6)
            f = min(1.0, Q[-1] + slope * (x - row[-1]))
        out[i] = 1 - f
    return out


def halves(frame):
    block = (frame["order_date"] // 30).astype(int).values
    return block % 2 == 0


def metrics(design, rotation, test, delay, p, lo, up):
    y, late = test[TARGET].values, test["late"].values
    return {"design": design, "rotation": rotation, "Brier": brier_score_loss(late, p), "ECE": ece(p, late),
            "PR-AUC": average_precision_score(late, p), "coverage 80%": np.mean((y >= lo) & (y <= up)),
            "width days": np.mean(up - lo), "disagree": np.mean((delay > LATE_TOLERANCE) != (p > 0.5))}


if __name__ == "__main__":
    df = pd.read_csv(DATASET)
    df = df[df["order_date"] < TRAIN_PERIOD_END]
    rows, clip_rows = [], []
    for s in SEEDS:
        c = SEEDS[s % 5]
        test, calib = df[df["seed"] == s], df[df["seed"] == c]
        train = df[~df["seed"].isin([s, c])]
        models = fit_quantile_models(train)
        pc, pt = predict_distribution(models, calib), predict_distribution(models, test)
        yc, lc = calib[TARGET].values, calib["late"].values
        h = halves(calib)

        shifts = learn_shifts(pc, yc)
        dist_t = apply_shifts(pt, shifts)
        delay, p_raw, lo, up = three_outputs(dist_t)
        _, p_cal, _, _ = three_outputs(apply_shifts(pc, shifts))

        # same set (method used in RQ1)
        iso = learn_isotonic(p_cal, lc)
        rows.append(metrics("same set", s, test, delay, iso.predict(p_raw), lo, up))
        # no isotonic
        rows.append(metrics("no isotonic", s, test, delay, p_raw, lo, up))
        # split: shifts on one half, isotonic on the other
        sh_a = learn_shifts(pc[h], yc[h])
        _, p_b, _, _ = three_outputs(apply_shifts(pc[~h], sh_a))
        iso_split = learn_isotonic(p_b, lc[~h])
        d_s, p_s, lo_s, up_s = three_outputs(apply_shifts(pt, sh_a))
        rows.append(metrics("split", s, test, d_s, iso_split.predict(p_s), lo_s, up_s))
        # cross-fit: out-of-fold probabilities for the isotonic map
        sh_b = learn_shifts(pc[~h], yc[~h])
        p_oof = np.empty(len(calib))
        p_oof[~h] = p_b
        p_oof[h] = three_outputs(apply_shifts(pc[h], sh_b))[1]
        iso_cf = learn_isotonic(p_oof, lc)
        rows.append(metrics("cross-fit", s, test, delay, iso_cf.predict(p_raw), lo, up))
        # tails extended instead of clipped
        p_ext_cal = p_late_extended(apply_shifts(pc, shifts))
        iso_ext = learn_isotonic(p_ext_cal, lc)
        rows.append(metrics("same set, tails extended", s, test, delay, iso_ext.predict(p_late_extended(dist_t)), lo, up))

        late = test["late"].values
        p_final = iso_cf.predict(p_raw)
        for name, mask in [("threshold above q95 (raw P = 0)", dist_t[:, -1] < LATE_TOLERANCE),
                           ("threshold below q05 (raw P = 1)", dist_t[:, 0] > LATE_TOLERANCE),
                           ("not clipped", (dist_t[:, 0] <= LATE_TOLERANCE) & (dist_t[:, -1] >= LATE_TOLERANCE))]:
            clip_rows.append({"rotation": s, "group": name, "orders": int(mask.sum()), "share": mask.mean(),
                              "mean final P(late)": p_final[mask].mean() if mask.any() else np.nan,
                              "observed late": late[mask].mean() if mask.any() else np.nan})
        print(f"rotation {s} done")

    res = pd.DataFrame(rows)
    res.to_csv(result("rq1_calibration_checks.csv"), index=False)
    clip = pd.DataFrame(clip_rows)
    clip.to_csv(result("rq1_clipping.csv"), index=False)
    pd.set_option("display.width", 200)
    cols = ["Brier", "ECE", "PR-AUC", "coverage 80%", "width days", "disagree"]
    print("\nCheck 1 and 2: mean over five rotations (test replication)")
    print(res.groupby("design", sort=False)[cols].mean().round(4).to_string())
    print("\nSame set minus cross-fit, per rotation (Brier, ECE):")
    a = res[res.design == "same set"].set_index("rotation")
    b = res[res.design == "cross-fit"].set_index("rotation")
    print((a[["Brier", "ECE"]] - b[["Brier", "ECE"]]).round(4).to_string())
    print("\nClipping, mean over five rotations")
    print(clip.groupby("group", sort=False)[["orders", "share", "mean final P(late)", "observed late"]]
          .mean().round(3).to_string())
