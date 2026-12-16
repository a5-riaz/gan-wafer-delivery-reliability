"""
Discrete-event simulation of a GaN epitaxial-wafer supply chain (tiers 1-3).

Tier 1: epi house with MOCVD reactors and stores of TMGa and substrate.
Tier 2: TMGa supplier (2a) and substrate supplier (2b), each with a (s, Q) reorder policy.
Tier 3: gallium supply, subject to export-control shocks that reach the TMGa supplier after a lag.

Regimes: R0 normal operation (baseline) and four disruption regimes: R1 demand spike, R2 substrate
crunch, R3 gallium shock, R4 correlated (gallium and substrate together).

Common Random Numbers: every source of randomness has its own stream, keyed so that it does not depend
on the order of events. Order attributes, run times, run outcomes and post-processing come from a
stream keyed by the order ID; arrivals from their own stream; maintenance from a per-reactor stream;
supplier lead times from a stream keyed by supplier and the calendar day of the replenishment order.
A counterfactual run in which one disruption episode is switched off therefore re-uses the same
random numbers for every order and every replenishment placed on the same day.

Parameter values are modelling assumptions documented, with sources where available, in
docs/assumptions_register.md; their influence is examined in sensitivity.py.
"""
import math
import random

import pandas as pd
import simpy

SEED = 1
SIM_DAYS = 365 * 6            # order arrivals
RUNOFF_DAYS = 365             # no new orders; lets every open order complete
WARMUP_DAYS = 90              # initial transient removed (Sargent, 2015)

# Tier 1: epi house
ORDERS_PER_DAY = 2.3
WAFERS_PER_ORDER = (5, 25)
WAFERS_PER_RUN = 6
N_REACTORS = 7                # about 6.4 effective reactors after maintenance stops
RUN_HOURS = (6, 10)           # growth time per run
OVERHEAD_HOURS = 8            # load, bake, cool-down per run
POST_PROCESS_DAYS = (25, 35)  # metrology, QA, packing, shipping
YIELD = 0.90                  # share of runs passing metrology
BASE_LEAD_DAYS = 34           # quoted lead time before the queue allowance
LATE_TOLERANCE_DAYS = 2       # late = delay > 2 days
QUOTE_POLICY = "queue"        # "queue": base + 0.5 x queue; "fixed": base only;
                              # "stock_aware": queue rule + STOCK_BUFFER_DAYS when a store is below its reorder point
STOCK_BUFFER_DAYS = 10

# Tier 2a: TMGa
TMGA_PER_RUN = 1
TMGA_START = 400
TMGA_REORDER_POINT = 250
TMGA_ORDER_QTY = 300
TMGA_LEAD_DAYS = (14, 28)

# Tier 2b: substrate
SUB_PER_RUN = WAFERS_PER_RUN
SUB_START = 3000
SUB_REORDER_POINT = 2200
SUB_ORDER_QTY = 2500
SUB_LEAD_DAYS = (21, 42)

# Random-number streams and counterfactual switches.
# A switch is "<cause>@<k>": cause "gallium" or "substrate" switched off during episode k
# (k = index in REGIMES); "<cause>" alone switches the cause off in every episode.
RNG = {}
SWITCHED_OFF = set()
MAINT_LOG = []                # (reactor, start day, duration) of maintenance stops, for reporting

# Regime schedule (name, start day, end day).
# Years 1-4 form the training period (no gallium shock); years 5-6 the test period.
REGIMES = [
    ("R1_demand",      300,  360),
    ("R2_substrate",   550,  630),
    ("R1_demand",      900,  960),
    ("R2_substrate",  1150, 1230),
    ("R3_gallium",    1550, 1730),
    ("R4_correlated", 1950, 2030),
]
HORIZONS_DAYS = [14, 56]      # lead horizons for lagged features
RECOVERY_DAYS = 90            # post-regime period labelled "<regime>_recovery"
DEMAND_SPIKE_FACTOR = 1.4
SUB_LEAD_DAYS_CRUNCH = (60, 90)

# Tier 3: gallium
GA_LAG_DAYS = 30              # supplier buffer delays the effect of the shock
TMGA_LEAD_DAYS_SHOCK = (30, 50)

# Reactor maintenance (chamber cleans, preventive maintenance). Production MOCVD uptime is
# reported above 90%; each reactor is taken out of service between runs.
MAINT_INTERVAL_DAYS = 12      # mean time between maintenance stops per reactor (exponential)
MAINT_DAYS = (0.5, 1.5)       # duration of a stop


def order_process(env, order_id, reactors, tmga, sub, records):
    """Life cycle of one customer order: reactor runs until all wafers pass, then post-processing."""
    order_date = env.now
    rng = random.Random(RNG["seed"] * 1_000_003 + order_id)   # order-specific stream (CRN)
    wafers = rng.randint(*WAFERS_PER_ORDER)
    runs_needed = math.ceil(wafers / WAFERS_PER_RUN)
    queue_at_order = len(reactors.queue)
    tmga_at_order = tmga.level
    ga_shock = int(ga_shock_on(order_date))
    sub_at_order = sub.level

    quoted_lead = quote(queue_at_order, tmga_at_order, sub_at_order)
    promise_date = order_date + quoted_lead

    # Every failed run is regrown until the required number of runs has passed (no retry limit).
    runs_passed = 0
    regrows = 0
    growth_days = 0.0
    while runs_passed < runs_needed:
        with reactors.request(priority=1) as req:
            yield req
            yield tmga.get(TMGA_PER_RUN)
            yield sub.get(SUB_PER_RUN)
            run_days = (rng.uniform(*RUN_HOURS) + OVERHEAD_HOURS) / 24.0
            growth_days += run_days
            yield env.timeout(run_days)
        if rng.random() < YIELD:
            runs_passed += 1
        else:
            regrows += 1

    yield env.timeout(rng.uniform(*POST_PROCESS_DAYS))
    delivery_date = env.now
    delay = delivery_date - promise_date
    records.append({
        "order_id": order_id,
        "order_date": round(order_date, 2),
        "wafer_qty": wafers,
        "runs_needed": runs_needed,
        "queue_at_order": queue_at_order,
        "tmga_at_order": tmga_at_order,
        "ga_shock": ga_shock,
        "sub_at_order": sub_at_order,
        "regime": regime_on(order_date),          # label for analysis only
        "quoted_lead_time": round(quoted_lead, 2),
        "promise_date": round(promise_date, 2),
        "delivery_date": round(delivery_date, 2),
        "regrows": regrows,                       # post-order information
        "growth_days": round(growth_days, 3),     # post-order information (reactor time used)
        "delay_days": round(delay, 2),            # delivery date minus promised date
        "late": int(delay > LATE_TOLERANCE_DAYS),
    })


def quote(queue, tmga_level, sub_level):
    """Quoted lead time under the firm's promising policy."""
    if QUOTE_POLICY == "fixed":
        return BASE_LEAD_DAYS
    lead = BASE_LEAD_DAYS + 0.5 * queue
    if QUOTE_POLICY == "stock_aware" and (tmga_level <= TMGA_REORDER_POINT or sub_level <= SUB_REORDER_POINT):
        lead += STOCK_BUFFER_DAYS
    return lead


def maintenance(env, reactors, k):
    """Planned stops for one reactor: it is claimed with priority as soon as the current run ends."""
    rng = random.Random(RNG["seed"] * 7919 + k)
    while True:
        yield env.timeout(rng.expovariate(1 / MAINT_INTERVAL_DAYS))
        with reactors.request(priority=0) as req:
            yield req
            stop = rng.uniform(*MAINT_DAYS)
            MAINT_LOG.append((k, env.now, stop))
            yield env.timeout(stop)


def active(day, name):
    """True if any window of the named regime covers the day."""
    return any(n == name and start <= day < end for n, start, end in REGIMES)


def regime_on(day):
    for name, start, end in REGIMES:
        if start <= day < end:
            return name
    for name, start, end in REGIMES:
        if end <= day < end + RECOVERY_DAYS:
            return name + "_recovery"
    return "R0_normal"


def _switched(cause, k):
    return cause in SWITCHED_OFF or f"{cause}@{k}" in SWITCHED_OFF


def _episode_active(day, names, cause):
    """True if an episode of one of the named regimes covers the day and the cause is not switched off."""
    return any(start <= day < end and n in names and not _switched(cause, k)
               for k, (n, start, end) in enumerate(REGIMES))


def ga_shock_on(day):
    """Gallium export control in force (public information)."""
    return _episode_active(day, ("R3_gallium", "R4_correlated"), "gallium")


def _supplier_draw(store_code, day):
    """Uniform(0, 1) number keyed by supplier and calendar day of the replenishment order."""
    return random.Random(RNG["seed"] * 1_000_000 + store_code * 100_000 + int(day)).random()


def tmga_lead_time(day):
    lo, hi = TMGA_LEAD_DAYS_SHOCK if ga_shock_on(day - GA_LAG_DAYS) else TMGA_LEAD_DAYS
    return lo + (hi - lo) * _supplier_draw(1, day)


def sub_lead_time(day):
    crunch = _episode_active(day, ("R2_substrate", "R4_correlated"), "substrate")
    lo, hi = SUB_LEAD_DAYS_CRUNCH if crunch else SUB_LEAD_DAYS
    return lo + (hi - lo) * _supplier_draw(2, day)


def episode_of(day):
    """Index of the regime episode an order belongs to (including its recovery period), or None."""
    for k, (_, start, end) in enumerate(REGIMES):
        if start <= day < end + RECOVERY_DAYS:
            return k
    return None


def replenisher(env, store, reorder_point, order_qty, lead_time_fn):
    """(s, Q) policy with daily review and one outstanding order."""
    while True:
        if store.level <= reorder_point:
            yield env.timeout(lead_time_fn(env.now))
            yield store.put(order_qty)
        else:
            yield env.timeout(1)


def daily_logger(env, reactors, tmga, sub, daily):
    """Daily snapshot of the supply-chain state, used for lagged features."""
    while True:
        daily.append({
            "day": int(env.now),
            "queue": len(reactors.queue),
            "tmga": tmga.level,
            "sub": sub.level,
            "ga_shock": int(ga_shock_on(env.now)),
        })
        yield env.timeout(1)


def add_horizon_features(df, daily):
    """Attach the state observed h days before each order (h in HORIZONS_DAYS)."""
    log = pd.DataFrame(daily).set_index("day")
    for h in HORIZONS_DAYS:
        look_day = (df["order_date"] - h).clip(lower=0).astype(int)
        past = log.reindex(look_day.values).reset_index(drop=True)
        for col in ["queue", "tmga", "sub", "ga_shock"]:
            df[f"{col}_lag{h}"] = past[col].values
    return df


def order_generator(env, reactors, tmga, sub, records):
    """Poisson order arrivals; rate rises during R1."""
    order_id = 0
    while True:
        rate = ORDERS_PER_DAY
        if active(env.now, "R1_demand"):
            rate = ORDERS_PER_DAY * DEMAND_SPIKE_FACTOR
        yield env.timeout(RNG["arrivals"].expovariate(rate))
        if env.now >= SIM_DAYS:
            return
        order_id += 1
        env.process(order_process(env, order_id, reactors, tmga, sub, records))


def run(seed=SEED, switched_off=()):
    """Simulate one replication and return one row per order (after warm-up)."""
    RNG["seed"] = seed
    RNG["arrivals"] = random.Random(seed * 10 + 1)
    SWITCHED_OFF.clear()
    MAINT_LOG.clear()
    SWITCHED_OFF.update(switched_off)

    env = simpy.Environment()
    reactors = simpy.PriorityResource(env, capacity=N_REACTORS)
    tmga = simpy.Container(env, init=TMGA_START)
    sub = simpy.Container(env, init=SUB_START)
    env.process(replenisher(env, tmga, TMGA_REORDER_POINT, TMGA_ORDER_QTY, tmga_lead_time))
    env.process(replenisher(env, sub, SUB_REORDER_POINT, SUB_ORDER_QTY, sub_lead_time))
    for k in range(N_REACTORS):
        env.process(maintenance(env, reactors, k))
    records, daily = [], []
    env.process(daily_logger(env, reactors, tmga, sub, daily))
    env.process(order_generator(env, reactors, tmga, sub, records))
    env.run(until=SIM_DAYS + RUNOFF_DAYS)

    df = pd.DataFrame(records)
    df = df[df["order_date"] >= WARMUP_DAYS].sort_values("order_date").reset_index(drop=True)
    return add_horizon_features(df, daily).reset_index(drop=True)


if __name__ == "__main__":
    df = run()
    print(f"orders: {len(df)}  late share: {df['late'].mean():.1%}  mean delay: {df['delay_days'].mean():.1f} days")
