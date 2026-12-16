"""Sensitivity analysis of the simulator assumptions.

Part 1, one at a time (OAT): each assumption is moved up and down on its own.
Part 2, a 2 x 2 x 2 factorial over the three assumptions most tied to the research questions (gallium
shock severity, substrate crunch severity, promising policy), so that interactions between them are
also covered. OAT alone cannot reveal interactions between parameter changes.
For each variant the five replications are rebuilt and the headline result of each research
question is re-checked with a fast version of its analysis.
"""
import importlib
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score

import simulator
import ground_truth
from paths import result
from rq1_data import FEATURES, TRAIN_PERIOD_END
from rq1_model import fit_quantile_models, predict_distribution, three_outputs
from rq1_calibration import learn_shifts, apply_shifts
from rq1_evaluate import separate_models_calibrated, calibrated_model

SET_A = ["queue_at_order"]
SET_B = SET_A + ["tmga_at_order", "sub_at_order"]
SET_C = SET_B + ["ga_shock"]
RQ4_FEATURES = ["wafer_qty", "runs_needed", "queue_at_order", "tmga_at_order", "sub_at_order", "ga_shock"]

VARIANTS = {
    "base": {},
    "demand -10%": {"ORDERS_PER_DAY": 2.07},
    "demand +10%": {"ORDERS_PER_DAY": 2.53},
    "yield 85%": {"YIELD": 0.85},
    "yield 95%": {"YIELD": 0.95},
    "6 reactors": {"N_REACTORS": 6},
    "8 reactors": {"N_REACTORS": 8},
    "maintenance every 6 days": {"MAINT_INTERVAL_DAYS": 6},
    "no maintenance stops": {"MAINT_INTERVAL_DAYS": 1e9},
    "promise: fixed lead time": {"QUOTE_POLICY": "fixed"},
    "promise: stock-aware": {"QUOTE_POLICY": "stock_aware"},
    "post-process -20%": {"POST_PROCESS_DAYS": (20, 28)},
    "post-process +20%": {"POST_PROCESS_DAYS": (30, 42)},
    "gallium shock -20%": {"TMGA_LEAD_DAYS_SHOCK": (24, 40)},
    "gallium shock +20%": {"TMGA_LEAD_DAYS_SHOCK": (36, 60)},
    "substrate crunch -20%": {"SUB_LEAD_DAYS_CRUNCH": (48, 72)},
    "substrate crunch +20%": {"SUB_LEAD_DAYS_CRUNCH": (72, 108)},
    "gallium lag 15 days": {"GA_LAG_DAYS": 15},
    "gallium lag 45 days": {"GA_LAG_DAYS": 45},
    "TMGa reorder point -20%": {"TMGA_REORDER_POINT": 200},
    "TMGa reorder point +20%": {"TMGA_REORDER_POINT": 300},
}


FACTORIAL = {}
for ga_name, ga in [("ga base", {}), ("ga +20%", {"TMGA_LEAD_DAYS_SHOCK": (36, 60)})]:
    for sub_name, sub in [("sub base", {}), ("sub +20%", {"SUB_LEAD_DAYS_CRUNCH": (72, 108)})]:
        for q_name, q in [("queue promise", {}), ("fixed promise", {"QUOTE_POLICY": "fixed"})]:
            FACTORIAL[f"F: {ga_name} | {sub_name} | {q_name}"] = {**ga, **sub, **q}


def build_replications(changes):
    importlib.reload(simulator)
    for name, value in changes.items():
        setattr(simulator, name, value)
    parts = []
    for seed in [1, 2, 3, 4, 5]:
        df = ground_truth.ground_truth(seed)
        df.insert(0, "seed", seed)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def classifier_pr_auc(train, test, feats):
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, min_child_samples=40, verbose=-1)
    m.fit(train[feats], train["late"])
    return average_precision_score(test["late"], m.predict_proba(test[feats])[:, 1])


def headline_checks(df):
    normal = df["order_date"] < TRAIN_PERIOD_END
    tr = df[normal & df["seed"].isin([1, 2, 3])]
    ca = df[normal & (df["seed"] == 4)]
    te = df[normal & (df["seed"] == 5)]
    shock = df[~normal & (df["seed"] == 5)]
    out = {"orders": len(df), "late all": df["late"].mean(),
           "late R0": df.loc[df["regime"] == "R0_normal", "late"].mean(),
           "late R3": df.loc[df["regime"] == "R3_gallium", "late"].mean(),
           "max queue": df["queue_at_order"].max()}

    # RQ1: calibrated distribution vs equally calibrated separate models (B3c)
    y = te["delay_days"].values
    for name, (d, p, lo, up) in [("calibrated", calibrated_model(tr, ca, te)),
                                 ("B3c", separate_models_calibrated(tr, ca, te))]:
        out[f"RQ1 cover {name}"] = np.mean((y >= lo) & (y <= up))
        out[f"RQ1 disagree {name}"] = np.mean((d > 2) != (p > 0.5))
    models = fit_quantile_models(tr)
    shifts = learn_shifts(predict_distribution(models, ca), ca["delay_days"].values)

    # RQ2: tier-2 value (B vs A) and unseen tier-3 signal (C vs B in the shock period)
    out["RQ2 PR-AUC A"] = classifier_pr_auc(tr, te, SET_A)
    out["RQ2 PR-AUC B"] = classifier_pr_auc(tr, te, SET_B)
    out["RQ2 shock B"] = classifier_pr_auc(tr, shock, SET_B)
    out["RQ2 shock C"] = classifier_pr_auc(tr, shock, SET_C)

    # RQ3: static coverage in the shock period
    _, _, lo, up = three_outputs(apply_shifts(predict_distribution(models, shock), shifts))
    ys = shock["delay_days"].values
    rec = (shock["regime"] == "R3_gallium_recovery").values
    out["RQ3 cover shock all"] = np.mean((ys >= lo) & (ys <= up))
    out["RQ3 cover R3 recovery"] = np.mean(((ys >= lo) & (ys <= up))[rec])

    # RQ4: SHAP blame accuracy (cross-fitted)
    blame = {"R2_substrate": [], "R3_gallium": []}
    for s in [1, 2, 3, 4, 5]:
        fit_part = df[df["seed"] != s]
        m = lgb.LGBMRegressor(objective="quantile", alpha=0.5, n_estimators=300, learning_rate=0.05,
                              min_child_samples=40, verbose=-1).fit(fit_part[RQ4_FEATURES], fit_part["delay_days"])
        part = df[df["seed"] == s]
        c = pd.DataFrame(m.predict(part[RQ4_FEATURES], pred_contrib=True)[:, :-1],
                         columns=RQ4_FEATURES, index=part.index)
        shap = pd.DataFrame({"gallium": c["ga_shock"] + c["tmga_at_order"], "substrate": c["sub_at_order"]})
        truth = part[["effect_gallium", "effect_substrate"]].set_axis(["gallium", "substrate"], axis=1)
        for reg in blame:
            judged = part["regime"].str.startswith(reg) & (truth.abs().max(axis=1) > 2)
            blame[reg].append((truth[judged].idxmax(axis=1) == shap[judged].idxmax(axis=1)).values)
    out["RQ4 blame R2"] = np.concatenate(blame["R2_substrate"]).mean()
    out["RQ4 blame R3"] = np.concatenate(blame["R3_gallium"]).mean()
    return out


def add_verdicts(table):
    table["RQ1 holds"] = (table["RQ1 disagree calibrated"] < table["RQ1 disagree B3c"]) & \
                         ((table["RQ1 cover calibrated"] - table["RQ1 cover B3c"]).abs() < 0.03)
    table["RQ2 holds"] = (table["RQ2 PR-AUC B"] > table["RQ2 PR-AUC A"]) & \
                         ((table["RQ2 shock C"] - table["RQ2 shock B"]).abs() < 0.01)
    table["RQ3 holds"] = table["RQ3 cover R3 recovery"] < 0.70
    table["RQ4 holds"] = (table["RQ4 blame R2"] > 0.5) & (table["RQ4 blame R3"] > 0.5)   # better than a coin flip
    return table


if __name__ == "__main__":
    rows = []
    for name, changes in {**VARIANTS, **FACTORIAL}.items():
        t0 = time.time()
        res = headline_checks(build_replications(changes))
        rows.append({"variant": name, **res})
        print(f"{name:26s} {time.time() - t0:4.0f} s   late {res['late all']:.1%}")
    table = add_verdicts(pd.DataFrame(rows).set_index("variant"))
    table.to_csv(result("sensitivity_results.csv"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n", table.round(3).to_string())
    verdicts = ["RQ1 holds", "RQ2 holds", "RQ3 holds", "RQ4 holds"]
    oat = table.loc[[v for v in VARIANTS]]
    fac = table.loc[[v for v in FACTORIAL]]
    print(f"\nOne-at-a-time: finding holds in n of {len(oat)} variants:")
    print(oat[verdicts].sum().to_string())
    print(f"\nFactorial 2x2x2: finding holds in n of {len(fac)} combinations:")
    print(fac[verdicts].sum().to_string())
