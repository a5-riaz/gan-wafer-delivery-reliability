"""
Ground truth for explanation analysis: counterfactual contrasts within the simulator.

Intervention: a cause is "switched off" for one disruption episode only. Switching off gallium in an
episode means TMGa lead times stay at their normal distribution and the export-control flag stays 0
during that episode; switching off substrate means substrate lead times stay normal during that
episode. Everything else, including all random numbers (Common Random Numbers), is unchanged.

For an order belonging to episode k (the episode window plus its recovery period):
    effect of a cause = delay in the factual run - delay in the run with that cause switched off in k.
Causes not present in an episode have effect 0. In the correlated episode (R4) both causes are present;
effect_both switches both off, and effect_interaction = effect_both - effect_gallium - effect_substrate.
Orders outside R2, R3 and R4 episodes have no ground truth (NaN).
"""
import numpy as np
import pandas as pd

import simulator as sim

CAUSES_BY_REGIME = {"R2_substrate": ("substrate",), "R3_gallium": ("gallium",),
                    "R4_correlated": ("gallium", "substrate")}


def ground_truth(seed=sim.SEED):
    factual = sim.run(seed)
    out = factual.set_index("order_id")
    d = out["delay_days"]
    episode = out["order_date"].map(sim.episode_of)
    for col in ["effect_gallium", "effect_substrate", "effect_both", "effect_interaction"]:
        out[col] = np.nan

    for k, (name, _, _) in enumerate(sim.REGIMES):
        causes = CAUSES_BY_REGIME.get(name)
        if causes is None:
            continue
        members = episode.index[episode == k]
        effects = {}
        for cause in causes:
            cf = sim.run(seed, switched_off={f"{cause}@{k}"}).set_index("order_id")["delay_days"]
            effects[cause] = (d - cf).loc[members]
        if len(causes) == 2:
            cf = sim.run(seed, switched_off={f"gallium@{k}", f"substrate@{k}"}).set_index("order_id")["delay_days"]
            both = (d - cf).loc[members]
        else:
            both = effects[causes[0]]
        out.loc[members, "effect_gallium"] = effects.get("gallium", 0.0)
        out.loc[members, "effect_substrate"] = effects.get("substrate", 0.0)
        out.loc[members, "effect_both"] = both
    out["effect_interaction"] = out["effect_both"] - out["effect_gallium"] - out["effect_substrate"]
    for col in ["effect_gallium", "effect_substrate", "effect_both", "effect_interaction"]:
        out[col] = out[col].astype(float).round(2)
    return out.reset_index()


def placebo_check(seed=sim.SEED):
    """Switching an episode off must leave every order placed before that episode exactly unchanged."""
    factual = sim.run(seed).set_index("order_id")
    rows = []
    for k, (name, start, _) in enumerate(sim.REGIMES):
        for cause in CAUSES_BY_REGIME.get(name, ()):
            cf = sim.run(seed, switched_off={f"{cause}@{k}"}).set_index("order_id")
            before = factual.index[factual["order_date"] < start - 60]   # orders completed before the episode
            diff = (factual.loc[before, "delay_days"] - cf.loc[before, "delay_days"]).abs()
            rows.append({"episode": f"{name}@{k}", "cause": cause, "orders before": len(before),
                         "max |difference|": diff.max()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    gt = ground_truth()
    cols = ["effect_gallium", "effect_substrate", "effect_both", "effect_interaction"]
    print(gt.groupby("regime")[cols].mean().round(2).to_string())
    print("\nPlacebo check (must be 0):")
    print(placebo_check().to_string(index=False))
