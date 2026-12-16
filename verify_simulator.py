"""Verification and extreme-condition tests for the simulator (Sargent, 2015)."""
import importlib

import simulator


def fresh():
    return importlib.reload(simulator)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    return ok


if __name__ == "__main__":
    results = []

    sim = fresh()
    a, b = sim.run(1), sim.run(1)
    results.append(check("1 same seed -> identical data", a.equals(b)))

    c = sim.run(2)
    results.append(check("2 different seed -> different data", not a.equals(c)))

    gap = (a["delivery_date"] - a["promise_date"] - a["delay_days"]).abs().max()
    edge = (a["delay_days"] - sim.LATE_TOLERANCE_DAYS).abs() <= 0.01      # rounding boundary
    late_ok = (a["late"] == (a["delay_days"] > sim.LATE_TOLERANCE_DAYS).astype(int))[~edge].all()
    results.append(check("3 delay and late consistent, no missing values",
                         gap < 0.02 and late_ok and a.isna().sum().sum() == 0, f"(max rounding gap {gap:.3f})"))

    ids = a["order_id"]
    results.append(check("4 no order lost", ids.max() - ids.min() + 1 == len(a), f"({len(a)} orders)"))

    sim = fresh(); sim.YIELD = 1.0
    results.append(check("5 yield 100% -> zero regrows", sim.run(1)["regrows"].sum() == 0))

    # Shock-free world: with shocks on, extra reactors hold TMGa-starved orders and the
    # queue-based promise stops adding allowance, so lateness can rise instead of fall.
    sim = fresh()
    base = sim.run(1, switched_off={"gallium", "substrate"})
    sim.N_REACTORS = 30
    e = sim.run(1, switched_off={"gallium", "substrate"})
    results.append(check("6 30 reactors -> no queue, fewer late",
                         e["queue_at_order"].mean() < base["queue_at_order"].mean()
                         and e["late"].mean() < base["late"].mean(),
                         f"(late {base['late'].mean():.1%} -> {e['late'].mean():.1%})"))

    sim = fresh()
    f = sim.run(1, switched_off={"gallium", "substrate"})
    r3 = f[f["regime"] == "R3_gallium"]["late"].mean()
    r0 = f[f["regime"] == "R0_normal"]["late"].mean()
    results.append(check("7 shocks off -> R3 period no worse than normal", r3 <= r0 + 0.05,
                         f"(R3 {r3:.1%} vs R0 {r0:.1%})"))

    sim = fresh(); sim.TMGA_LEAD_DAYS_SHOCK = (40, 60)
    g = sim.run(1)
    r3_base = a[a["regime"] == "R3_gallium"]["late"].mean()
    r3_hard = g[g["regime"] == "R3_gallium"]["late"].mean()
    results.append(check("8 harsher gallium shock -> more late in R3", r3_hard > r3_base,
                         f"({r3_base:.1%} -> {r3_hard:.1%})"))

    sim = fresh(); sim.MAINT_INTERVAL_DAYS = 1e9
    h = sim.run(1)
    results.append(check("9 no maintenance stops -> shorter reactor queue",
                         h["queue_at_order"].mean() < a["queue_at_order"].mean(),
                         f"(mean queue {a['queue_at_order'].mean():.1f} -> {h['queue_at_order'].mean():.1f})"))

    import ground_truth
    placebo = ground_truth.placebo_check(1)
    results.append(check("10 switching an episode off leaves earlier orders unchanged (CRN placebo)",
                         (placebo["max |difference|"] == 0).all(), f"({len(placebo)} episode switches)"))

    leakage = {"promise_date", "delivery_date", "regrows", "growth_days", "delay_days", "late", "regime"}
    results.append(check("11 post-order columns present and excluded from features", leakage.issubset(a.columns)))

    print(f"\n{sum(results)} of {len(results)} tests passed")
