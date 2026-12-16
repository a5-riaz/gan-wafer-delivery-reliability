"""RQ4: do SHAP attributions identify the true upstream cause?

A median-delay LightGBM model is cross-fitted across replications (each replication is explained by a
model trained on the other four, covering all six years). TreeSHAP values (LightGBM pred_contrib) are
grouped by cause and compared with counterfactual ground-truth effects from ground_truth.py.
"""
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr

from paths import DATASET, result
from stats_utils import block_ids, paired_ci

warnings.filterwarnings("ignore", message="An input array is constant")

FEATURES = ["wafer_qty", "runs_needed", "queue_at_order", "tmga_at_order", "sub_at_order", "ga_shock"]
GROUPS = {"gallium": ["ga_shock", "tmga_at_order"], "substrate": ["sub_at_order"]}
FOCUS = {"R2 substrate (one cause)": "R2_substrate", "R3 gallium (one cause)": "R3_gallium",
         "R4 correlated (two causes)": "R4_correlated"}      # each includes its recovery period
MIN_EFFECT = 2.0                                             # judged orders: a cause moved delay > 2 days


def median_model():
    return lgb.LGBMRegressor(objective="quantile", alpha=0.5, n_estimators=300, learning_rate=0.05,
                             num_leaves=31, min_child_samples=40, verbose=-1)


def shap_by_group(model, data):
    contrib = model.predict(data[FEATURES], pred_contrib=True)[:, :-1]
    shap = pd.DataFrame(contrib, columns=FEATURES, index=data.index)
    return pd.DataFrame({g: shap[cols].sum(axis=1) for g, cols in GROUPS.items()})


def permutation_by_group(model, data, rng):
    """Increase in MAE when one cause's features are permuted."""
    base = np.mean(np.abs(data["delay_days"] - model.predict(data[FEATURES])))
    out = {}
    for g, cols in GROUPS.items():
        shuffled = data[FEATURES].copy()
        for c in cols:
            shuffled[c] = rng.permutation(shuffled[c].values)
        out[g] = np.mean(np.abs(data["delay_days"] - model.predict(shuffled))) - base
    return out


if __name__ == "__main__":
    df = pd.read_csv(DATASET)
    models, explained = {}, []
    for seed in sorted(df["seed"].unique()):
        model = median_model().fit(df[df["seed"] != seed][FEATURES], df[df["seed"] != seed]["delay_days"])
        models[seed] = model
        explained.append(shap_by_group(model, df[df["seed"] == seed]))
    shap = pd.concat(explained)

    rng = np.random.default_rng(0)
    rows = []
    for label, reg in FOCUS.items():
        part = df[df["regime"].str.startswith(reg)]
        s = shap.loc[part.index]
        truth = part[["effect_gallium", "effect_substrate"]].set_axis(["gallium", "substrate"], axis=1)
        judged = truth.abs().max(axis=1) > MIN_EFFECT
        hit = (truth[judged].idxmax(axis=1) == s[judged].idxmax(axis=1)).astype(float)
        acc, acc_lo, acc_hi = paired_ci(hit.values, block_ids(part[judged]))
        perms = [permutation_by_group(models[sd], part[part["seed"] == sd], rng) for sd in models]
        perm = {g: np.mean([p[g] for p in perms]) for g in GROUPS}
        rows.append({
            "regime": label, "orders": len(part), "judged": int(judged.sum()),
            "true gallium": truth["gallium"].mean(), "true substrate": truth["substrate"].mean(),
            "SHAP gallium": s["gallium"].mean(), "SHAP substrate": s["substrate"].mean(),
            "perm gallium": perm["gallium"], "perm substrate": perm["substrate"],
            "blame correct": acc, "blame ci low": acc_lo, "blame ci high": acc_hi,
            "rank corr gallium": spearmanr(s["gallium"], truth["gallium"]).correlation,
            "rank corr substrate": spearmanr(s["substrate"], truth["substrate"]).correlation,
        })
    res = pd.DataFrame(rows).set_index("regime")
    res.to_csv(result("rq4_results.csv"))
    pd.set_option("display.width", 160)
    print(res.T.round(2).to_string())
