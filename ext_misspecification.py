"""Extension of RQ3: model fitted on the reference simulator, applied to a test replication generated
by a modified 'real' factory. Interval coverage under static and rolling calibration.
"""
import importlib

import numpy as np
import pandas as pd

import simulator
import ground_truth
from paths import DATASET, result
from rq1_data import TRAIN_PERIOD_END
from rq1_model import predict_distribution, three_outputs
from rq1_calibration import spread, apply_shifts
from rq3_shift import rolling_intervals, static_model

REAL_FACTORIES = {
    "same as simulator": {},
    "worse yield (85%)": {"YIELD": 0.85},
    "slower shipping (+20%)": {"POST_PROCESS_DAYS": (30, 42)},
    "more demand (+5%)": {"ORDERS_PER_DAY": 2.415},
    "slower TMGa supplier (+20%)": {"TMGA_LEAD_DAYS": (17, 34)},
}


def real_replication(changes):
    importlib.reload(simulator)
    for k, v in changes.items():
        setattr(simulator, k, v)
    return ground_truth.ground_truth(5).sort_values("order_date").reset_index(drop=True)


if __name__ == "__main__":
    models, shifts, _, _ = static_model(pd.read_csv(DATASET))
    rows = []
    for name, changes in REAL_FACTORIES.items():
        test = real_replication(changes)
        pred = apply_shifts(predict_distribution(models, test), shifts)
        _, _, lo, up = three_outputs(pred)
        lo_r, up_r = rolling_intervals(test, lo, up, spread(pred))
        y = test["delay_days"].values
        normal = (test["order_date"] < TRAIN_PERIOD_END).values
        cov = lambda a, b, m: np.mean(((y >= a) & (y <= b))[m])
        rows.append({"real factory": name, "late share": test["late"].mean(),
                     "normal static": cov(lo, up, normal), "normal rolling": cov(lo_r, up_r, normal),
                     "shock static": cov(lo, up, ~normal), "shock rolling": cov(lo_r, up_r, ~normal)})
        print(name)
    res = pd.DataFrame(rows).set_index("real factory")
    res.to_csv(result("ext_misspecification_results.csv"))
    pd.set_option("display.width", 160)
    print("\n", res.round(3).to_string())
