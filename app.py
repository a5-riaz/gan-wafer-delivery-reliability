"""Streamlit application: GaN Delivery Reliability Studio.

Pages: Order Risk Predictor (RQ1), Why is it late? (RQ4), Scenario Simulator (RQ2/RQ3),
Visibility Value (RQ2), Model Performance & Trust (RQ1/RQ3).
Start with:  streamlit run app.py
"""
import importlib
import math
import os

import altair as alt
import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

from paths import DATASET, result
from rq1_data import FEATURES
from rq1_model import QUANTILES, LATE_TOLERANCE, three_outputs
from rq1_calibration import apply_shifts, calibrate

st.set_page_config(page_title="GaN Delivery Reliability Studio", page_icon="📦", layout="wide")

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"
NICE = {"wafer_qty": "Wafers in order", "runs_needed": "MOCVD runs needed",
        "queue_at_order": "Reactor queue", "quoted_lead_time": "Quoted lead time",
        "tmga_at_order": "TMGa stock (tier 2)", "sub_at_order": "Substrate stock (tier 2)",
        "ga_shock": "Gallium export control (tier 3)"}


@st.cache_data
def load_csv(name):
    return pd.read_csv(name) if os.path.exists(name) else None


@st.cache_resource(show_spinner="Training the prediction model...")
def build_models():
    """Distributional model fitted on replications 1-4 (all six years) and calibrated on replication 5."""
    df = load_csv(DATASET)
    train, calib = df[df["seed"] != 5], df[df["seed"] == 5]
    models = {}
    for q in QUANTILES:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=300, learning_rate=0.05,
                              num_leaves=31, min_child_samples=40, verbose=-1)
        models[q] = m.fit(train[FEATURES], train["delay_days"])
    pred_cal = np.sort(np.column_stack([models[q].predict(calib[FEATURES]) for q in QUANTILES]), axis=1)
    shifts, iso = calibrate(pred_cal, calib)
    return models, shifts, iso


def predict_order(order):
    models, shifts, iso = build_models()
    x = pd.DataFrame([order])[FEATURES]
    pred = np.sort(np.column_stack([models[q].predict(x) for q in QUANTILES]), axis=1)
    pred = apply_shifts(pred, shifts)
    delay, p_late, lower, upper = three_outputs(pred)
    return pred[0], delay[0], float(iso.predict(p_late)[0]), lower[0], upper[0]


def order_inputs(key):
    """Order inputs shared by the predictor and explanation pages."""
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**The order (tier 1)**")
        wafers = st.slider("Wafers in the order", 5, 25, 15, key=f"{key}_w")
        queue = st.slider("Reactor queue right now (runs waiting)", 0, 200, 10, key=f"{key}_q")
    with c2:
        st.markdown("**Tier-2 suppliers**")
        tmga = st.slider("TMGa stock (units; reorder point 250)", 0, 700, 250, key=f"{key}_t")
        sub = st.slider("Substrate stock (plates; reorder point 2,200)", 0, 5500, 2200, step=50, key=f"{key}_s")
    with c3:
        st.markdown("**Tier 3**")
        ga = st.toggle("Gallium export control in force", value=False, key=f"{key}_g")
        st.caption("Public news, e.g. export licensing of gallium (as in August 2023).")
    runs = math.ceil(wafers / 6)
    quoted = 34 + 0.5 * queue
    st.caption(f"Derived automatically: {runs} MOCVD runs needed (6 wafers per run); "
               f"quoted lead time = 34 + 0.5 × queue = **{quoted:.1f} days**.")
    return {"wafer_qty": wafers, "runs_needed": runs, "queue_at_order": queue,
            "quoted_lead_time": quoted, "tmga_at_order": tmga, "sub_at_order": sub, "ga_shock": int(ga)}


def metric(col, label, value, note=None, help=None):
    """Metric with an explanatory note (no delta arrow)."""
    col.metric(label, value, help=help)
    if note:
        col.caption(note)


def missing(files):
    gone = [f for f in files if not os.path.exists(f)]
    if gone:
        st.error("Missing result file(s): " + ", ".join(gone) + ". See the Home page for the script that creates each file.")
    return bool(gone)


def page_home():
    st.title("📦 GaN Delivery Reliability Studio")
    st.markdown(
        "A simulation-based testbed, motivated by the UK compound semiconductor sector, for predicting "
        "**delivery reliability of GaN epitaxial wafers** when the upstream supply chain (tier-2 suppliers "
        "and the gallium precursor, tier 3) is disrupted. Everything here is built on a **verified "
        "discrete-event simulator** with sourced assumptions where available, so the simulated effect of "
        "each upstream cause on every order can be measured (within the simulator, not in the real world).")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Simulated orders", "24,824", help="5 independent simulated worlds (seeds), 6 years each")
    c2.metric("Late orders overall", "15.3%", help="late = more than 2 days after the promised date")
    c3.metric("Verification tests", "11 / 11 pass")
    c4.metric("Sensitivity variants", "29", help="21 one-at-a-time + 8 factorial")
    st.caption("24,824 orders from 5 independent worlds · late = more than 2 days after the promise.")
    st.subheader("What each page answers")
    st.markdown("""
| Page | Question | Research question |
|---|---|---|
| 1 · Order Risk Predictor | How late will this order be, how likely is it to be late, and what range should I promise? | RQ1 |
| 2 · Why is it late? | Which part of the supply chain is driving the risk, and how much can I trust that explanation? | RQ4 |
| 3 · Scenario Simulator | What happens to deliveries if gallium or substrate supply is disrupted? | RQ2 / RQ3 |
| 4 · Visibility Value | Is it worth watching tier-2 stocks and tier-3 news, and how early do they warn? | RQ2 |
| 5 · Model Performance & Trust | How good and how honest is the model, including under a shock it has never seen? | RQ1 / RQ3 |
""")
    st.subheader("Result files")
    files = {DATASET: "build_dataset.py", result("rq1_rotation_results.csv"): "rq1_rotation.py",
             result("rq2_results.csv"): "rq2_signals.py", result("ext_past_shock_results.csv"): "ext_past_shock.py",
             result("rq3_results.csv"): "rq3_shift.py", result("ext_misspecification_results.csv"): "ext_misspecification.py",
             result("rq4_results.csv"): "rq4_explain.py", result("sensitivity_results.csv"): "sensitivity.py"}
    st.dataframe(pd.DataFrame([{"file": f, "made by": s, "found": "✅" if os.path.exists(f) else "❌"}
                               for f, s in files.items()]), hide_index=True, width="stretch")


def page_predictor():
    st.title("1 · Order Risk Predictor")
    st.caption("RQ1: one calibrated distribution gives three answers that rarely contradict each other.")
    order = order_inputs("p1")
    dist, delay, p_late, lower, upper = predict_order(order)

    c1, c2, c3 = st.columns(3)
    c1.metric("Median delay vs promise", f"{delay:+.1f} days",
              help="Median of the predicted distribution. Negative = early.")
    c2.metric("Chance of being late", f"{p_late:.0%}",
              help="Share of the distribution above +2 days, calibrated (isotonic).")
    c3.metric("80% range", f"{lower:+.1f} to {upper:+.1f} days",
              help="10th to 90th percentile after conformal calibration.")
    if p_late >= 0.5:
        st.error(f"High risk: about {p_late:.0%} chance this order arrives more than 2 days late. "
                 f"A safer promise would be about {order['quoted_lead_time'] + max(upper, 0):.0f} days.")
    elif p_late >= 0.2:
        st.warning(f"Moderate risk ({p_late:.0%}). Consider adding buffer or checking supplier stock.")
    else:
        st.success(f"Low risk ({p_late:.0%}). The quoted lead time looks safe.")

    curve = pd.DataFrame({"delay": dist, "prob": QUANTILES})
    line = alt.Chart(curve).mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=40)).encode(
        x=alt.X("delay:Q", title="delay against the promised date (days)"),
        y=alt.Y("prob:Q", title="chance the delay is at most this", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("delay:Q", title="delay (days)", format="+.1f"),
                 alt.Tooltip("prob:Q", title="chance at most this", format=".0%")])
    rule = alt.Chart(pd.DataFrame({"x": [LATE_TOLERANCE]})).mark_rule(color=GREY, strokeDash=[6, 4]).encode(x="x:Q")
    label = alt.Chart(pd.DataFrame({"x": [LATE_TOLERANCE], "y": [0.05], "t": ["late threshold (+2 days)"]})).mark_text(
        align="left", dx=5, color=GREY).encode(x="x:Q", y="y:Q", text="t:N")
    st.markdown("**The whole predicted distribution** (all three answers above are read from this one curve)")
    st.altair_chart((line + rule + label).properties(height=300), width="stretch")
    with st.expander("How this works"):
        st.markdown("""
- 19 LightGBM **quantile** models (5% … 95%) together describe the distribution of delay for this order.
- **Conformal calibration** shifts the distribution so the 80% range really covers about 80% of orders.
- **Isotonic calibration** makes the chance honest (of orders given 30%, about 30% are late).
- Tested over 5 independent replications against three separate models given the same calibration:
  equal accuracy and equal (about 80%) coverage, with about a third as many contradictory answers
  (0.4% vs 1.1% of orders).
""")


def page_why():
    st.title("2 · Why is it late?")
    st.caption("RQ4: SHAP explanation of the predicted delay, and how far to trust it.")
    order = order_inputs("p2")
    models, _, _ = build_models()
    x = pd.DataFrame([order])[FEATURES]
    contrib = models[0.5].predict(x, pred_contrib=True)[0]
    base, parts = contrib[-1], contrib[:-1]
    shap = pd.DataFrame({"factor": [NICE[f] for f in FEATURES], "days": parts})
    shap["direction"] = np.where(shap["days"] >= 0, "pushes later", "pushes earlier")
    shap = shap.reindex(shap["days"].abs().sort_values(ascending=False).index)

    metric(st, "Predicted median delay", f"{base + parts.sum():+.1f} days",
           f"The average order is {base:+.1f} days; the bars show what moves this order away from it.")
    bars = alt.Chart(shap).mark_bar(cornerRadiusEnd=4, size=18).encode(
        x=alt.X("days:Q", title="contribution to delay (days)"),
        y=alt.Y("factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["pushes later", "pushes earlier"],
                                                      range=[ORANGE, BLUE]), legend=alt.Legend(orient="top")),
        tooltip=["factor", alt.Tooltip("days:Q", format="+.2f")])
    st.altair_chart(bars.properties(height=330), width="stretch")

    gallium = parts[FEATURES.index("ga_shock")] + parts[FEATURES.index("tmga_at_order")]
    substrate = parts[FEATURES.index("sub_at_order")]
    top = "gallium / TMGa" if abs(gallium) > abs(substrate) else "substrate"
    st.info(f"Upstream summary: gallium/TMGa group {gallium:+.1f} days, substrate {substrate:+.1f} days "
            f"→ the explanation points mainly at **{top}**.")

    st.subheader("How far can this explanation be trusted?")
    rq4 = load_csv(result("rq4_results.csv"))
    if rq4 is not None:
        t = rq4.set_index("regime")["blame correct"]
        c1, c2, c3 = st.columns(3)
        metric(c1, "Substrate crunch (one cause)", f"{t.iloc[0]:.0%}", "orders where SHAP blamed the cause with the larger simulated effect")
        metric(c2, "Gallium shock (one cause)", f"{t.iloc[1]:.0%}", "orders where SHAP blamed the cause with the larger simulated effect")
        metric(c3, "Correlated shocks (both)", f"{t.iloc[2]:.0%}", "orders where SHAP blamed the cause with the larger simulated effect")
    st.warning("SHAP explains **what the model uses**, not the **causal effect** of a shock. Against the simulator's "
               "counterfactual effects (valid within the simulator only) it named the cause with the larger effect in only about 6 of 10 orders, and this varied "
               "widely when shock sizes or the promise policy changed. Part of each shock's effect is absorbed by "
               "the firm's own quoting (promise = 34 + 0.5 × queue). Use it to see **where** stress is building, "
               "not as 'this shock cost exactly X days'.")


def page_simulator():
    st.title("3 · Scenario Simulator")
    st.caption("RQ2 / RQ3: run the discrete-event simulator (6 years) with your own disruption settings.")
    import simulator
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Gallium export shock (tier 3)**")
        ga_on = st.toggle("Gallium shocks on (R3 and R4)", True)
        ga_lead = st.slider("TMGa supplier lead time during shock (days)", 20, 70, (30, 50))
        ga_lag = st.slider("Lag before the supplier feels it (days)", 0, 90, 30)
    with c2:
        st.markdown("**Substrate crunch (tier 2)**")
        sub_on = st.toggle("Substrate crunches on (R2 and R4)", True)
        sub_lead = st.slider("Substrate lead time during crunch (days)", 40, 120, (60, 90))
    with c3:
        st.markdown("**The factory (tier 1)**")
        reactors = st.slider("MOCVD reactors", 5, 10, 7)
        demand = st.slider("Orders per day", 1.8, 2.8, 2.3, step=0.05)
        rop = st.slider("TMGa reorder point", 100, 500, 250, step=25)
        seed = st.number_input("World (seed)", 1, 99, 1)

    if st.button("▶ Run simulation", type="primary"):
        with st.spinner("Simulating 6 years of orders..."):
            sim = importlib.reload(simulator)
            sim.TMGA_LEAD_DAYS_SHOCK, sim.GA_LAG_DAYS = ga_lead, ga_lag
            sim.SUB_LEAD_DAYS_CRUNCH, sim.N_REACTORS = sub_lead, reactors
            sim.ORDERS_PER_DAY, sim.TMGA_REORDER_POINT = demand, rop
            off = set() if ga_on else {"gallium"}
            off |= set() if sub_on else {"substrate"}
            run = sim.run(int(seed), switched_off=off)
            base = importlib.reload(simulator).run(int(seed))
        st.session_state["sim"] = (run, base)

    if "sim" in st.session_state:
        run, base = st.session_state["sim"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Orders", f"{len(run):,}")
        metric(c2, "Late orders", f"{run['late'].mean():.1%}",
               f"default world: {base['late'].mean():.1%}")
        c3.metric("Mean delay", f"{run['delay_days'].mean():+.1f} days")
        c4.metric("Worst reactor queue", f"{run['queue_at_order'].max():.0f}",
                  help="A queue that keeps growing means the factory never recovers (it runs near full capacity).")
        if run["queue_at_order"].max() > 300:
            st.error("The backlog runs away: the factory is near full capacity, so a slightly stronger shock "
                     "causes a queue that never recovers (non-linear, as queueing theory predicts).")

        def monthly(d, label):
            m = d.assign(month=(d["order_date"] // 30) * 30).groupby("month")["late"].mean().reset_index()
            return m.assign(world=label)
        both = pd.concat([monthly(run, "your scenario"), monthly(base, "default world")])
        shade = pd.DataFrame([{"start": a, "end": b, "regime": n} for n, a, b in simulator.REGIMES])
        bands = alt.Chart(shade).mark_rect(color="#f3f3f3").encode(x="start:Q", x2="end:Q")
        shade["mid"] = (shade["start"] + shade["end"]) / 2
        shade["short"] = shade["regime"].str[:2]
        names = alt.Chart(shade).mark_text(color=GREY, baseline="top", dy=4).encode(
            x="mid:Q", y=alt.value(0), text="short:N")
        lines = alt.Chart(both).mark_line(strokeWidth=2).encode(
            x=alt.X("month:Q", title="simulation day"),
            y=alt.Y("late:Q", title="late orders (30-day window)", axis=alt.Axis(format="%")),
            color=alt.Color("world:N", scale=alt.Scale(domain=["your scenario", "default world"], range=[ORANGE, BLUE]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["world", alt.Tooltip("month:Q", title="day"), alt.Tooltip("late:Q", format=".0%")])
        st.altair_chart((bands + lines + names).properties(height=320), width="stretch")
        st.caption("Grey bands: R1 demand spike · R2 substrate crunch · R3 gallium shock · R4 both together.")

        table = run.groupby("regime").agg(orders=("late", "size"), late=("late", "mean"),
                                          mean_delay=("delay_days", "mean")).reset_index()
        table["late"] = (table["late"] * 100).round(1).astype(str) + "%"
        table["mean_delay"] = table["mean_delay"].round(1)
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download this scenario's orders (CSV)", run.to_csv(index=False), "scenario_orders.csv")
    else:
        st.info("Choose settings and press **Run simulation**.")


def page_visibility():
    st.title("4 · Visibility Value")
    st.caption("RQ2: does watching tier-2 stocks and tier-3 news warn of late orders, and how many weeks ahead?")
    if missing([result("rq2_results.csv"), result("ext_past_shock_results.csv")]):
        return
    rq2, c3 = load_csv(result("rq2_results.csv")), load_csv(result("ext_past_shock_results.csv"))
    choice = st.radio("World", ["normal world", "unseen gallium shock",
                                "gallium shock, after one past shock in training"], horizontal=True)
    if choice == "normal world":
        d = rq2[rq2["world"] == "normal"]
    elif choice == "unseen gallium shock":
        d = rq2[rq2["world"] == "shock"]
    else:
        d = c3
    chart = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60)).encode(
        x=alt.X("horizon weeks:O", title="signals taken this many weeks before the order", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("PR-AUC:Q", title="PR-AUC (finding late orders; higher is better)", scale=alt.Scale(zero=False)),
        color=alt.Color("features:N", scale=alt.Scale(domain=["A internal", "B +tier2", "C +tier3"],
                                                      range=[BLUE, ORANGE, AQUA]), legend=alt.Legend(orient="top")),
        strokeDash=alt.StrokeDash("features:N", legend=None, scale=alt.Scale(
            domain=["A internal", "B +tier2", "C +tier3"], range=[[1, 0], [1, 0], [5, 3]])),
        tooltip=["features", "horizon weeks", alt.Tooltip("PR-AUC:Q", format=".3f")])
    st.altair_chart(chart.properties(height=320), width="stretch")
    a0 = d[(d["features"] == "A internal") & (d["horizon weeks"] == 0)]["PR-AUC"].iloc[0]
    b0 = d[(d["features"] == "B +tier2") & (d["horizon weeks"] == 0)]["PR-AUC"].iloc[0]
    b8 = d[(d["features"] == "B +tier2") & (d["horizon weeks"] == 8)]["PR-AUC"].iloc[0]
    c8 = d[(d["features"] == "C +tier3") & (d["horizon weeks"] == 8)]["PR-AUC"].iloc[0]
    c1, c2, c3m = st.columns(3)
    metric(c1, "Tier-2 gain at ordering time", f"{(b0 / a0 - 1):+.0%}", "B compared with A, 0 weeks ahead")
    metric(c2, "Tier-2 signal 8 weeks ahead", f"{b8:.3f}", f"PR-AUC; it was {b0:.3f} at 0 weeks")
    metric(c3m, "Tier-3 gain 8 weeks ahead", f"{(c8 / b8 - 1):+.0%}", "C compared with B")
    st.markdown("""
**What this shows**
- The task: using only the supply-chain state seen **h weeks earlier**, warn whether an order placed later will be late
  (order details such as size are not known yet, so they are not used).
- **A** = factory queue only · **B** = + tier-2 stocks (TMGa, substrate) · **C** = + tier-3 gallium news.
- Tier-2 stock visibility improves late-order detection most **at ordering time**; the gain shrinks with the horizon
  but is still significant 8 weeks ahead in normal periods.
- Gallium news adds **nothing** to a model that has never seen it fire. After **one past shock** in the history,
  it becomes the best **long-range (8-week)** warning. Keep records of past disruptions.
""")


def page_trust():
    st.title("5 · Model Performance & Trust")
    st.caption("RQ1 and RQ3: honest scores, coverage under an unseen shock, and robustness to the simulator's assumptions.")
    tab1, tab2, tab3, tab4 = st.tabs(["RQ1 · accuracy & honesty", "RQ3 · unseen shock",
                                      "RQ3 · simulator ≠ reality", "Sensitivity"])
    with tab1:
        if not missing([result("rq1_rotation_results.csv")]):
            rot = load_csv(result("rq1_rotation_results.csv"))
            cols = ["MAE days", "Brier", "PR-AUC", "coverage 80%", "width days", "disagree"]
            summary = rot.groupby("method")[cols].mean().round(3)
            st.dataframe(summary, width="stretch")
            st.markdown("Mean of 5 rotations (each replication once as the test set). Uncalibrated separate models "
                        "under-cover (about 72%). Given the same calibration (B3c), separate models reach the same "
                        "coverage and accuracy; the single distribution still gives **fewer contradictory answers**.")
    with tab2:
        if not missing([result("rq3_results.csv")]):
            r3 = load_csv(result("rq3_results.csv"))
            long = r3.melt(id_vars="regime", value_vars=["coverage static", "coverage rolling", "coverage aci"],
                           var_name="method", value_name="coverage")
            long["method"] = long["method"].str.replace("coverage ", "").str.replace("aci", "ACI")
            bars = alt.Chart(long).mark_bar(size=10, cornerRadiusEnd=3).encode(
                y=alt.Y("regime:N", title=None), yOffset="method:N",
                x=alt.X("coverage:Q", title="coverage of 80% interval", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("method:N", scale=alt.Scale(domain=["static", "rolling", "ACI"],
                                                            range=[ORANGE, BLUE, AQUA]), legend=alt.Legend(orient="top")),
                tooltip=["regime", "method", alt.Tooltip("coverage:Q", format=".0%")])
            target = alt.Chart(pd.DataFrame({"x": [0.8]})).mark_rule(color=GREY, strokeDash=[6, 4]).encode(x="x:Q")
            st.altair_chart((bars + target).properties(height=330), width="stretch")
            st.markdown("After the unseen gallium shock the static 80% range covers only about **half** of orders. "
                        "**Rolling recalibration** and **adaptive conformal inference (ACI)** repair the aftermath, "
                        "ACI at a much larger interval width. Neither catches the onset, because outcomes are only "
                        "known about one lead time later.")
    with tab3:
        if not missing([result("ext_misspecification_results.csv")]):
            st.dataframe(load_csv(result("ext_misspecification_results.csv")).set_index("real factory").round(3), width="stretch")
            st.markdown("If the real factory differs from the simulator (e.g. slower shipping), static calibration "
                        "drops to about 34–48% in the shock period, while **rolling recalibration stays at about 73–76%**. It is the "
                        "practical defence against the simulator-to-reality gap.")
    with tab4:
        if not missing([result("sensitivity_results.csv")]):
            s = load_csv(result("sensitivity_results.csv"))
            holds = pd.DataFrame({
                "finding": ["RQ1 fewer contradictions at equal coverage", "RQ2 tier-2 adds value", "RQ2 unseen tier-3 news adds nothing",
                            "RQ3 calibration collapses after shock", "RQ4 blame better than a coin flip"],
                "holds in": [s["RQ1 holds"].sum(),
                             (s["RQ2 PR-AUC B"] > s["RQ2 PR-AUC A"]).sum(),
                             ((s["RQ2 shock C"] - s["RQ2 shock B"]).abs() < 0.01).sum(),
                             (s["RQ3 cover R3 recovery"] < 0.70).sum(),
                             ((s["RQ4 blame R2"] > 0.5) & (s["RQ4 blame R3"] > 0.5)).sum()]})
            holds["of"] = len(s)
            st.dataframe(holds, hide_index=True, width="stretch")
            st.markdown("Each assumption was moved up and down on its own (21 versions), and the three most "
                        "important ones were also combined in a 2 × 2 × 2 factorial (8 versions). RQ1 and RQ2 hold "
                        "almost everywhere (**robust**); RQ3 and especially RQ4 depend on shock sizes and the promise "
                        "policy (**conditional**), and are reported with those conditions.")


PAGES = {"🏠 Home": page_home, "1 · Order Risk Predictor": page_predictor, "2 · Why is it late?": page_why,
         "3 · Scenario Simulator": page_simulator, "4 · Visibility Value": page_visibility,
         "5 · Model Performance & Trust": page_trust}

if __name__ == "__main__":
    if not os.path.exists(DATASET):
        st.error(f"{DATASET} not found. Create it with build_dataset.py.")
        st.stop()
    choice = st.sidebar.radio("Pages", list(PAGES))
    st.sidebar.markdown("---")
    st.sidebar.caption("MSc project · UWE Bristol · Simulation-grounded, probabilistic and explainable "
                       "delivery reliability for GaN epitaxial wafers.")
    PAGES[choice]()
