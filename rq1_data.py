"""Feature definitions and data splits.

Splits are by replication (seed): neighbouring orders within a replication share queue and stock
states, so a random row split would leak information between training and test data.
"""
import pandas as pd

from paths import DATASET

TRAIN_PERIOD_END = 1460       # years 1-4; years 5-6 are reserved for the regime-shift test (RQ3)

FEATURES = [
    "wafer_qty", "runs_needed", "queue_at_order", "quoted_lead_time",   # internal
    "tmga_at_order", "sub_at_order",                                    # tier 2
    "ga_shock",                                                         # tier 3
]
# Known only after the order is placed, or derived from the outcome / ground truth
LEAKAGE = ["promise_date", "delivery_date", "regrows", "growth_days", "delay_days", "late", "regime",
           "effect_gallium", "effect_substrate", "effect_both", "effect_interaction"]
TARGET = "delay_days"

assert not set(FEATURES) & set(LEAKAGE)


def load_splits(path=DATASET):
    df = pd.read_csv(path)
    df = df[df["order_date"] < TRAIN_PERIOD_END]
    train = df[df["seed"].isin([1, 2, 3])]
    calib = df[df["seed"] == 4]
    test = df[df["seed"] == 5]
    return train, calib, test


if __name__ == "__main__":
    for name, part in zip(["train", "calib", "test"], load_splits()):
        print(f"{name:6s} {len(part):6d} orders   late {part['late'].mean():.1%}   "
              f"mean delay {part['delay_days'].mean():+.1f} days")
