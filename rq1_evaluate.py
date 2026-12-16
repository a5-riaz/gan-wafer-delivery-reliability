"""RQ1: calibrated distributional model vs baselines on the held-out test replication."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from paths import result
from rq1_data import FEATURES, TARGET, load_splits
from rq1_model import fit_quantile_models, predict_distribution, three_outputs, scores
from rq1_calibration import learn_shifts, apply_shifts, learn_isotonic, calibrate


def separate_models(train, test, features=FEATURES):
    """Baseline B3: independent classifier and quantile regressors."""
    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, min_child_samples=40, verbose=-1)
    clf.fit(train[features], train["late"])
    sep = {q: lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=300, learning_rate=0.05,
                                min_child_samples=40, verbose=-1).fit(train[features], train[TARGET])
           for q in [0.1, 0.5, 0.9]}
    x = test[features]
    return sep[0.5].predict(x), clf.predict_proba(x)[:, 1], sep[0.1].predict(x), sep[0.9].predict(x)


def separate_models_calibrated(train, calib, test, features=FEATURES, alpha=0.2):
    """Baseline B3c: B3 with the same post-hoc calibration effort as the distributional model.
    Interval: conformalized quantile regression (Romano et al., 2019) on the calibration replication.
    Probability: isotonic regression of the classifier output on the calibration replication.
    """
    d_cal, p_cal, lo_cal, up_cal = separate_models(train, calib, features)
    y_cal = calib[TARGET].values
    s = np.maximum(lo_cal - y_cal, y_cal - up_cal)
    n = len(s)
    q_hat = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n))
    iso = learn_isotonic(p_cal, calib["late"].values)
    d, p, lo, up = separate_models(train, test, features)
    return d, iso.predict(p), lo - q_hat, up + q_hat


def calibrated_model(train, calib, test):
    models = fit_quantile_models(train)
    pc = predict_distribution(models, calib)
    shifts, iso = calibrate(pc, calib)
    delay, p, lo, up = three_outputs(apply_shifts(predict_distribution(models, test), shifts))
    return delay, iso.predict(p), lo, up


if __name__ == "__main__":
    train, calib, test = load_splits()
    y, late = test[TARGET].values, test["late"].values
    rows = [scores("B1 firm promise", y, late, delay=np.zeros(len(y)), p_late=np.zeros(len(y)))]

    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(train[FEATURES], train["late"])
    rows.append(scores("B2 logistic", y, late, p_late=logit.predict_proba(test[FEATURES])[:, 1]))

    d, p, lo, up = separate_models(train, test)
    rows.append(scores("B3 three separate", y, late, d, p, lo, up))

    d, p, lo, up = separate_models_calibrated(train, calib, test)
    rows.append(scores("B3c three separate, calibrated", y, late, d, p, lo, up))

    d, p, lo, up = calibrated_model(train, calib, test)
    rows.append(scores("Calibrated distribution", y, late, d, p, lo, up))

    table = pd.DataFrame(rows).set_index("method")
    table.to_csv(result("rq1_results.csv"))
    pd.set_option("display.width", 140)
    print(table.round(3).astype(object).fillna("-").to_string())
