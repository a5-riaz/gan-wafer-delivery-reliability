"""RQ1 supporting check: how well calibrated is P(late), before and after isotonic regression?

P(late) is read from the predictive distribution: the 19 sorted quantiles are linearly interpolated into a
cumulative distribution F, and P(late) = 1 - F(2 days). Beyond the 5% and 95% quantiles the distribution
is clipped (F = 0 below q05, F = 1 above q95). Isotonic regression, fitted on the calibration replication,
then corrects the probabilities. Reported: expected calibration error (ECE, 10 equal-width bins) and the
share of orders whose 2-day threshold falls outside the 5-95% quantile range (where clipping applies).
"""
import numpy as np
import pandas as pd

from paths import result
from rq1_calibration import apply_shifts, calibrate
from rq1_data import TARGET, load_splits
from rq1_model import fit_quantile_models, predict_distribution, three_outputs


def ece(p, y, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())


if __name__ == "__main__":
    train, calib, test = load_splits()
    models = fit_quantile_models(train)
    pc = predict_distribution(models, calib)
    shifts, iso = calibrate(pc, calib)
    dist = apply_shifts(predict_distribution(models, test), shifts)
    _, p_raw, _, _ = three_outputs(dist)
    p_iso = iso.predict(p_raw)
    y = test["late"].values
    below = (dist[:, 0] > 2).mean()
    above = (dist[:, -1] < 2).mean()
    rows = []
    for name, p in [("distribution only", p_raw), ("after isotonic", p_iso)]:
        idx = np.minimum((p * 10).astype(int), 9)
        for b in range(10):
            m = idx == b
            if m.any():
                rows.append({"version": name, "bin": f"{b / 10:.1f}-{(b + 1) / 10:.1f}", "orders": int(m.sum()),
                             "mean P(late)": p[m].mean(), "observed late": y[m].mean()})
    table = pd.DataFrame(rows)
    table.to_csv(result("rq1_reliability.csv"), index=False)
    print(f"threshold below q05 (P clipped to 1): {below:.1%}; above q95 (P clipped to 0): {above:.1%}")
    print(f"ECE distribution only {ece(p_raw, y):.3f}; after isotonic {ece(p_iso, y):.3f}\n")
    print(table.round(3).to_string(index=False))
