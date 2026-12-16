"""Block-bootstrap confidence intervals for paired differences between methods.

Orders close in time share supply-chain states, so they are resampled in blocks
(replication x 30-day window) rather than individually.
"""
import numpy as np
import pandas as pd

BLOCK_DAYS = 30
N_BOOT = 2000


def block_ids(df):
    return (df["seed"].astype(str) + "_" + (df["order_date"] // BLOCK_DAYS).astype(int).astype(str)).values


def paired_ci(diff, blocks, n_boot=N_BOOT, level=0.95, seed=0):
    """Mean of a per-order difference and its block-bootstrap confidence interval."""
    diff = np.asarray(diff, dtype=float)
    frame = pd.DataFrame({"d": diff, "b": blocks})
    sums = frame.groupby("b")["d"].agg(["sum", "count"])
    s, c = sums["sum"].values, sums["count"].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boot = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    a = (1 - level) / 2
    lo, hi = np.quantile(boot, [a, 1 - a])
    return diff.mean(), lo, hi


def fmt(mean, lo, hi, digits=3):
    sig = "" if lo <= 0 <= hi else " *"
    return f"{mean:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]{sig}"
