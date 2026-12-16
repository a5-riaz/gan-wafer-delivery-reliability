"""Calibration of the predicted distribution.

1. Scaled conformal shift (in the spirit of conformalized quantile regression): for each quantile
   level, an offset learned on calibration data and scaled by the order's 10-90% spread.
2. Isotonic regression on the derived probability of lateness.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression

from rq1_model import QUANTILES


def spread(pred):
    return (pred[:, list(QUANTILES).index(0.9)] - pred[:, list(QUANTILES).index(0.1)]) + 1.0


def learn_shifts(pred, y):
    scaled_resid = (y[:, None] - pred) / spread(pred)[:, None]
    return np.array([np.quantile(scaled_resid[:, j], q) for j, q in enumerate(QUANTILES)])


def apply_shifts(pred, shifts):
    return np.sort(pred + shifts * spread(pred)[:, None], axis=1)


def learn_isotonic(p_late, late):
    return IsotonicRegression(out_of_bounds="clip").fit(p_late, late)


def calibrate(pred, frame):
    """Calibration on one replication: conformal shifts, then a cross-fitted isotonic map for P(late).

    The shifts used for prediction are learned on the whole calibration replication. To avoid fitting
    the isotonic map on probabilities produced by shifts learned from the same orders, the replication
    is split into alternating 30-day blocks; each half's P(late) is computed with shifts learned on the
    other half, and the isotonic map is fitted on these out-of-fold probabilities.
    """
    from rq1_model import three_outputs
    y, late = frame["delay_days"].values, frame["late"].values
    shifts = learn_shifts(pred, y)
    half = ((frame["order_date"] // 30).astype(int) % 2 == 0).values
    p_oof = np.empty(len(frame))
    for fit_on in (half, ~half):
        p_oof[~fit_on] = three_outputs(apply_shifts(pred[~fit_on], learn_shifts(pred[fit_on], y[fit_on])))[1]
    return shifts, learn_isotonic(p_oof, late)


if __name__ == "__main__":
    from sklearn.metrics import brier_score_loss
    from rq1_data import TARGET, load_splits
    from rq1_model import fit_quantile_models, predict_distribution, three_outputs

    train, calib, _ = load_splits()
    models = fit_quantile_models(train)
    half = calib["order_id"] % 2 == 0
    learn, check = calib[half], calib[~half]
    pl = predict_distribution(models, learn)
    shifts = learn_shifts(pl, learn[TARGET].values)
    _, p_learn, _, _ = three_outputs(apply_shifts(pl, shifts))
    iso = learn_isotonic(p_learn, learn["late"].values)

    y, late = check[TARGET].values, check["late"].values
    raw = predict_distribution(models, check)

    def report(name, p, lo, up):
        print(f"  {name:26s} coverage {np.mean((y >= lo) & (y <= up)):5.1%}   mean P(late) {p.mean():5.1%} "
              f"(actual {late.mean():.1%})   Brier {brier_score_loss(late, p):.4f}   width {np.mean(up - lo):.1f}")

    print("Held-out half of the calibration replication:")
    _, p, lo, up = three_outputs(raw)
    report("uncalibrated", p, lo, up)
    _, p, lo, up = three_outputs(apply_shifts(raw, shifts))
    report("conformal shift", p, lo, up)
    report("conformal shift + isotonic", iso.predict(p), lo, up)
