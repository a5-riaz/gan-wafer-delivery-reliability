"""Distributional delay model: a set of LightGBM quantile regressors.

Median delay, probability of lateness and the 80% interval are all read from the same
predicted distribution, so the three outputs are mutually consistent.
"""
import numpy as np
import lightgbm as lgb
from sklearn.metrics import brier_score_loss, average_precision_score

from rq1_data import FEATURES, TARGET

QUANTILES = np.round(np.arange(0.05, 0.96, 0.05), 2)   # 19 levels
LATE_TOLERANCE = 2


def fit_quantile_models(train, features=FEATURES, n_estimators=300):
    models = {}
    for q in QUANTILES:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=n_estimators,
                              learning_rate=0.05, num_leaves=31, min_child_samples=40, verbose=-1)
        models[q] = m.fit(train[features], train[TARGET])
    return models


def predict_distribution(models, data, features=FEATURES):
    """One row per order, one column per quantile; sorted to remove quantile crossing."""
    pred = np.column_stack([models[q].predict(data[features]) for q in QUANTILES])
    return np.sort(pred, axis=1)


def three_outputs(pred):
    """Median delay, P(delay > tolerance) and the 10-90% interval from one distribution."""
    delay = pred[:, list(QUANTILES).index(0.5)]
    lower = pred[:, list(QUANTILES).index(0.1)]
    upper = pred[:, list(QUANTILES).index(0.9)]
    p_late = np.array([1 - np.interp(LATE_TOLERANCE, row, QUANTILES, left=0.0, right=1.0) for row in pred])
    return delay, p_late, lower, upper


def scores(name, y, late, delay=None, p_late=None, lower=None, upper=None):
    """Evaluation metrics; outputs a method does not provide are left empty."""
    row = {"method": name}
    row["MAE days"] = np.mean(np.abs(y - delay)) if delay is not None else np.nan
    row["Brier"] = brier_score_loss(late, p_late) if p_late is not None else np.nan
    row["PR-AUC"] = average_precision_score(late, p_late) if p_late is not None else np.nan
    if lower is not None:
        row["coverage 80%"] = np.mean((y >= lower) & (y <= upper))
        row["width days"] = np.mean(upper - lower)
    if delay is not None and p_late is not None:
        row["disagree"] = np.mean((delay > LATE_TOLERANCE) != (p_late > 0.5))
    return row
