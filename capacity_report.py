"""Capacity and workload of the simulated epi house (supports the plausibility of the arrival rate)."""
import numpy as np
import pandas as pd

import simulator as sim
from paths import result

if __name__ == "__main__":
    rows, runs = [], []
    for seed in [1, 2, 3, 4, 5]:
        df = sim.run(seed)
        horizon = df["delivery_date"].max() - sim.WARMUP_DAYS
        normal = df[df["regime"] == "R0_normal"]
        maint = pd.DataFrame(sim.MAINT_LOG, columns=["reactor", "start", "days"])
        maint = maint[maint["start"] >= sim.WARMUP_DAYS]
        reactor_days = sim.N_REACTORS * horizon
        rows.append({
            "seed": seed, "orders": len(df),
            "mean runs needed": df["runs_needed"].mean(),
            "mean regrows": df["regrows"].mean(),
            "share with >= 1 regrow": (df["regrows"] > 0).mean(),
            "max regrows": df["regrows"].max(),
            "reactor utilisation (growth)": df["growth_days"].sum() / reactor_days,
            "maintenance downtime share": maint["days"].sum() / reactor_days,
            "mean queue at order": df["queue_at_order"].mean(),
            "95th pct queue": df["queue_at_order"].quantile(0.95),
            "mean queue, normal periods": normal["queue_at_order"].mean(),
        })
        runs.append(df["runs_needed"].value_counts(normalize=True).sort_index())
    table = pd.DataFrame(rows).set_index("seed")
    table.to_csv(result("capacity_report.csv"))
    pd.set_option("display.width", 200)
    print(table.round(3).T.to_string())
    dist = pd.concat(runs, axis=1).mean(axis=1)
    print("\nRuns needed per order (share of orders):")
    print(dist.round(3).to_string())
    expected = (sim.ORDERS_PER_DAY * (dist * dist.index).sum() / sim.YIELD
                * (sum(sim.RUN_HOURS) / 2 + sim.OVERHEAD_HOURS) / 24)
    print(f"\nAnalytical check: {expected:.2f} reactor-days of growth demanded per day "
          f"vs {sim.N_REACTORS} reactors -> {expected / sim.N_REACTORS:.1%} utilisation before maintenance")
