"""RQ3: calibration under an unseen regime (gallium shock in years 5-6).

Static: calibration learned once on the normal period.
Rolling: before each order, the interval width and the probability offset are re-estimated from the
most recent orders whose outcome is already known (delivered before the new order arrives), so
feedback is delayed by roughly one lead time, as in practice.
ACI: adaptive conformal inference (Gibbs and Candes, 2021) with the same delayed feedback: the
working miscoverage level is updated each time an earlier order's outcome becomes known.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from paths import DATASET, result
from rq1_data import TRAIN_PERIOD_END
from rq1_model import fit_quantile_models, predict_distribution, three_outputs
from rq1_calibration import spread, learn_shifts, apply_shifts, learn_isotonic, calibrate

WINDOW = 150
MIN_KNOWN = 30
TARGET_COVER = 0.80
ACI_GAMMA = 0.005


def interval_score(lower, upper, y, sp):
    """Distance of the outcome outside the interval, in units of the order's spread (<= 0 inside)."""
    return np.maximum(lower - y, y - upper) / sp


def _recent_known(order_day, deliver_day, i):
    known = np.where(deliver_day < order_day[i])[0]
    if len(known) < MIN_KNOWN:
        return None
    return known[np.argsort(deliver_day[known])][-WINDOW:]


def rolling_intervals(test, lower, upper, sp):
    y = test["delay_days"].values
    order_day, deliver_day = test["order_date"].values, test["delivery_date"].values
    s = interval_score(lower, upper, y, sp)
    lo_new, up_new = lower.copy(), upper.copy()
    for i in range(len(test)):
        recent = _recent_known(order_day, deliver_day, i)
        if recent is not None:
            k = np.quantile(s[recent], TARGET_COVER)
            lo_new[i], up_new[i] = lower[i] - k * sp[i], upper[i] + k * sp[i]
    return lo_new, up_new


def aci_intervals(test, lower, upper, sp, calib_scores, alpha=1 - TARGET_COVER, gamma=ACI_GAMMA):
    """Adaptive conformal inference with delayed feedback.

    Width offsets come from calibration scores at the working level alpha_t; alpha_t is updated
    (alpha_t += gamma * (alpha - err)) only when an order's outcome becomes known at delivery.
    """
    y = test["delay_days"].values
    order_day, deliver_day = test["order_date"].values, test["delivery_date"].values
    s = interval_score(lower, upper, y, sp)
    calib_sorted = np.sort(calib_scores)
    alpha_t = alpha
    known_order = np.argsort(deliver_day)
    pointer = 0
    k_used = np.zeros(len(test))
    lo_new, up_new = lower.copy(), upper.copy()
    for i in range(len(test)):
        while pointer < len(known_order) and deliver_day[known_order[pointer]] < order_day[i]:
            j = known_order[pointer]
            err = float(s[j] > k_used[j])
            alpha_t += gamma * (alpha - err)
            pointer += 1
        level = min(max(1 - alpha_t, 0.0), 1.0)
        k = np.inf if level >= 1 else np.quantile(calib_sorted, level)
        k = min(k, calib_sorted[-1] * 3)
        k_used[i] = k
        lo_new[i], up_new[i] = lower[i] - k * sp[i], upper[i] + k * sp[i]
    return lo_new, up_new


def rolling_p_late(test, p):
    late = test["late"].values
    order_day, deliver_day = test["order_date"].values, test["delivery_date"].values
    p_new = p.copy()
    for i in range(len(test)):
        recent = _recent_known(order_day, deliver_day, i)
        if recent is not None:
            p_new[i] = np.clip(p[i] + late[recent].mean() - p[recent].mean(), 0, 1)
    return p_new


def static_model(df, train_seeds=(1, 2, 3), calib_seed=4):
    """Model and calibration fitted on the normal period only."""
    normal = df["order_date"] < TRAIN_PERIOD_END
    train = df[normal & df["seed"].isin(train_seeds)]
    calib = df[normal & (df["seed"] == calib_seed)]
    models = fit_quantile_models(train)
    pc = predict_distribution(models, calib)
    shifts, iso = calibrate(pc, calib)
    _, _, lo_c, up_c = three_outputs(apply_shifts(pc, shifts))
    calib_scores = interval_score(lo_c, up_c, calib["delay_days"].values, spread(apply_shifts(pc, shifts)))
    return models, shifts, iso, calib_scores


SEEDS = [1, 2, 3, 4, 5]


def evaluate_rotation(df, s):
    c = SEEDS[s % 5]
    models, shifts, iso, calib_scores = static_model(df, [x for x in SEEDS if x not in (s, c)], c)
    test = df[(df["order_date"] >= TRAIN_PERIOD_END) & (df["seed"] == s)].sort_values("order_date").reset_index(drop=True)
    pred = apply_shifts(predict_distribution(models, test), shifts)
    _, p_static, lo_s, up_s = three_outputs(pred)
    p_static = iso.predict(p_static)
    lo_r, up_r = rolling_intervals(test, lo_s, up_s, spread(pred))
    lo_a, up_a = aci_intervals(test, lo_s, up_s, spread(pred), calib_scores)
    p_roll = rolling_p_late(test, p_static)
    y = test["delay_days"].values
    return pd.DataFrame({
        "seed": s, "order_date": test["order_date"].values, "late": test["late"].values,
        "regime": test["regime"].str.replace("_recovery", " recovery").values,
        "cov_static": ((y >= lo_s) & (y <= up_s)).astype(float), "cov_rolling": ((y >= lo_r) & (y <= up_r)).astype(float),
        "cov_aci": ((y >= lo_a) & (y <= up_a)).astype(float), "w_aci": up_a - lo_a,
        "w_static": up_s - lo_s, "w_rolling": up_r - lo_r, "p_static": p_static, "p_rolling": p_roll})


if __name__ == "__main__":
    from stats_utils import block_ids, paired_ci, fmt
    df = pd.read_csv(DATASET)
    po = pd.concat([evaluate_rotation(df, s) for s in SEEDS], ignore_index=True)
    rows = []
    for reg, g in [("ALL", po)] + list(po.groupby("regime")):
        rows_reg = {"regime": reg, "orders": len(g), "actual late": g["late"].mean()}
        for m in ["static", "rolling", "aci"]:
            per_seed = g.groupby("seed")[f"cov_{m}"].mean()
            rows_reg.update({f"coverage {m}": g[f"cov_{m}"].mean(), f"coverage {m} sd": per_seed.std(),
                             f"width {m}": g[f"w_{m}"].mean()})
            if m != "aci":
                rows_reg.update({f"mean P(late) {m}": g[f"p_{m}"].mean(),
                                 f"Brier {m}": brier_score_loss(g["late"], g[f"p_{m}"])})
        for m in ["rolling", "aci"]:
            d, lo, hi = paired_ci(g[f"cov_{m}"] - g["cov_static"], block_ids(g))
            rows_reg.update({f"{m} - static": d, f"{m} ci_low": lo, f"{m} ci_high": hi})
        rows.append(rows_reg)
    res = pd.DataFrame(rows)
    res.to_csv(result("rq3_results.csv"), index=False)
    pd.set_option("display.width", 200)
    cols = ["regime", "orders", "actual late", "coverage static", "coverage rolling", "coverage aci",
            "width static", "width rolling", "width aci", "mean P(late) static", "mean P(late) rolling"]
    print("Shock period (years 5-6), pooled over 5 rotations:\n")
    print(res[cols].round(3).to_string(index=False))
    print("\nCoverage gain over static, 95% block-bootstrap CI (* = excludes 0):")
    for _, r in res.iterrows():
        print(f"  {r['regime']:24s} rolling {fmt(r['rolling - static'], r['rolling ci_low'], r['rolling ci_high'])}"
              f"   ACI {fmt(r['aci - static'], r['aci ci_low'], r['aci ci_high'])}")
