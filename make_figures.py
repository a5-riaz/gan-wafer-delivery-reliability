"""Thesis figures from the result files (300 dpi PNG, written to figures/)."""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from paths import DATASET, FIGURES_DIR as OUT, result

# Colour-vision-deficiency-checked categorical palette, used in fixed order
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SHADE = "#f3f3f3"
GREY_BAR = "#9a9a9a"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
    "axes.titlelocation": "left", "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(name)


def target_line(ax, y, text, horizontal=True):
    """Dashed reference line with an end label."""
    if horizontal:
        ax.axhline(y, color=TEXT2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.text(ax.get_xlim()[1], y, f" {text}", va="center", ha="left", color=TEXT2, fontsize=9)
    else:
        ax.axvline(y, color=TEXT2, lw=1.2, ls=(0, (6, 4)), zorder=1)


# Figure 1: the simulated supply chain
def fig_system():
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2)
    boxes = [
        (0.1, 1.9, "Tier 3\nGallium\n(export controls)", "R3, R4 shocks\n30-day lag"),
        (2.1, 1.9, "Tier 2a\nTMGa supplier", "lead time\n14-28 d (shock 30-50 d)"),
        (2.1, 0.2, "Tier 2b\nSubstrate supplier", "lead time\n21-42 d (crunch 60-90 d)"),
        (4.4, 1.05, "Tier 1: GaN epi house\nTMGa + substrate stores\n6 MOCVD reactors, 90% yield", "queue, regrows"),
        (7.3, 1.05, "Customer order\npromise = 34 d + 0.5 x queue\nlate = delay > 2 days", "R1 demand spikes"),
    ]
    for x, y, title, note in boxes:
        w = 2.4 if x > 4 else 1.8
        ax.add_patch(FancyBboxPatch((x, y), w, 1.05, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=BLUE, lw=1.5))
        ax.text(x + w / 2, y + 0.62, title, ha="center", va="center", fontsize=8.5, color=TEXT)
        ax.text(x + w / 2, y + 0.15, note, ha="center", va="center", fontsize=7.5, color=TEXT2)
    arrow = dict(arrowstyle="-|>", color=TEXT2, lw=1.2)
    ax.annotate("", (2.1, 2.42), (1.9, 2.42), arrowprops=arrow)
    ax.annotate("", (4.4, 1.85), (3.9, 2.3), arrowprops=arrow)
    ax.annotate("", (4.4, 1.35), (3.9, 0.75), arrowprops=arrow)
    ax.annotate("", (7.3, 1.57), (6.8, 1.57), arrowprops=arrow)
    ax.set_title("The simulated GaN epitaxial-wafer supply chain (tiers 1-3)")
    save(fig, "fig1_system.png")


# Figure 2: regime schedule and late share over time
REGIMES = [("R1", 300, 360), ("R2", 550, 630), ("R1", 900, 960), ("R2", 1150, 1230),
           ("R3", 1550, 1730), ("R4", 1950, 2030)]


def shade_regimes(ax, top_label=True):
    for name, a, b in REGIMES:
        ax.axvspan(a, b, color=SHADE, zorder=0)
        if top_label:
            ax.text((a + b) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=8, color=TEXT2)


def fig_timeline(df):
    d = df.copy()
    d["month"] = (d["order_date"] // 30) * 30
    late = d.groupby("month")["late"].mean() * 100
    fig, ax = plt.subplots(figsize=(10, 3.2))
    shade_regimes(ax)
    ax.plot(late.index, late.values, color=BLUE, lw=2)
    ax.axvline(1460, color=TEXT2, lw=1.2, ls=(0, (6, 4)))
    ax.text(1440, 0.80, "training world", transform=ax.get_xaxis_transform(), ha="right", fontsize=8, color=TEXT2)
    ax.text(1480, 0.80, "test world", transform=ax.get_xaxis_transform(), ha="left", fontsize=8, color=TEXT2)
    ax.set_xlabel("simulation day"); ax.set_ylabel("late orders (%)")
    ax.set_ylim(0, None)
    ax.set_title("Share of late orders per 30 days, all 5 seeds (shaded = disruption regimes)", pad=18)
    save(fig, "fig2_timeline.png")


# Figure 3: RQ1 coverage and contradictions over 5 rotations
def fig_rq1(rot):
    g = rot.groupby("method")
    names = {"B3 three separate": "Three separate\nmodels (B3)",
             "B3c three separate, calibrated": "Three separate,\ncalibrated (B3c)",
             "Calibrated distribution": "One calibrated\ndistribution"}
    order = list(names)
    colors = [GREY_BAR, ORANGE, BLUE]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric, label in [(axes[0], "coverage 80%", "80% interval coverage (%)"),
                              (axes[1], "disagree", "orders with contradictory outputs (%)")]:
        mean = g[metric].mean()[order] * 100
        std = g[metric].std()[order] * 100
        x = np.arange(len(order))
        ax.bar(x, mean, width=0.5, color=colors)
        ax.errorbar(x, mean, yerr=std, fmt="none", ecolor=TEXT2, capsize=4, lw=1)
        for i, v in enumerate(mean):
            ax.text(i, v * 0.05, f"{v:.1f}", ha="center", va="bottom", color="white", fontsize=9, fontweight="bold")
        ax.set_xticks(x, [names[o] for o in order], fontsize=8.5); ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, 100)
    target_line(axes[0], 80, "target 80")
    fig.suptitle("RQ1: with equal calibration, coverage is equal; the single distribution gives fewer contradictions",
                 x=0.01, ha="left", fontweight="bold", fontsize=11, color=TEXT)
    fig.tight_layout()
    save(fig, "fig3_rq1.png")


# Figure 4: RQ2 value of visibility by horizon (including the past-shock extension)
def fig_rq2(rq2, c3):
    colors = {"A internal": BLUE, "B +tier2": ORANGE, "C +tier3": AQUA}
    panels = [("normal world", rq2[rq2["world"] == "normal"]),
              ("unseen gallium shock", rq2[rq2["world"] == "shock"]),
              ("shock, with one past shock\nin training history", c3)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (title, part) in zip(axes, panels):
        for s, col in colors.items():
            p = part[part["features"] == s].sort_values("horizon weeks")
            style = (0, (3, 2)) if s == "C +tier3" else "-"
            ax.plot(p["horizon weeks"], p["PR-AUC"], color=col, lw=2, ls=style, marker="o", ms=5,
                    mec="white", mew=1.5, label=s)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([0, 2, 8]); ax.set_xlabel("weeks before the order")
    axes[0].set_ylabel("PR-AUC (late orders)")
    axes[0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("RQ2: tier-2 visibility helps most at short horizons; tier-3 news helps only once seen",
                 x=0.01, ha="left", fontweight="bold", fontsize=11, color=TEXT)
    fig.tight_layout()
    save(fig, "fig4_rq2.png")


# Figure 5: RQ3 coverage over time in the unseen shock world
def fig_rq3(df):
    from rq1_data import TRAIN_PERIOD_END
    from rq1_model import predict_distribution, three_outputs
    from rq1_calibration import spread, apply_shifts
    from rq3_shift import rolling_intervals, static_model
    te = df[(df["order_date"] >= TRAIN_PERIOD_END) & (df["seed"] == 5)].sort_values("order_date").reset_index(drop=True)
    models, shifts, _, _ = static_model(df)
    pred = apply_shifts(predict_distribution(models, te), shifts)
    _, _, lo, up = three_outputs(pred)
    lo_r, up_r = rolling_intervals(te, lo, up, spread(pred))
    y = te["delay_days"].values
    roll = lambda c: pd.Series(c.astype(float)).rolling(60, center=True, min_periods=20).mean() * 100
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for name, a, b in REGIMES[4:]:
        ax.axvspan(a, b, color=SHADE, zorder=0)
        ax.text((a + b) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=8, color=TEXT2)
    d = te["order_date"].values
    ax.plot(d, roll((y >= lo) & (y <= up)), color=ORANGE, lw=2, label="static calibration")
    ax.plot(d, roll((y >= lo_r) & (y <= up_r)), color=BLUE, lw=2, label="rolling recalibration")
    ax.set_ylim(0, 100); ax.set_xlabel("simulation day (test world, seed 5)")
    ax.set_ylabel("coverage of 80% interval (%)")
    target_line(ax, 80, "target 80")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title("RQ3: coverage collapses after the unseen shock; rolling recalibration recovers sooner",
                 pad=18)
    save(fig, "fig5_rq3_time.png")


# Figure 6: RQ3 misspecification extension
def fig_c4(c4):
    c4 = c4.set_index("real factory")
    y = np.arange(len(c4))
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    ax.barh(y + 0.17, c4["normal static"] * 100, height=0.32, color=ORANGE, label="static calibration")
    ax.barh(y - 0.17, c4["normal rolling"] * 100, height=0.32, color=BLUE, label="rolling recalibration")
    for i, (st, r) in enumerate(zip(c4["normal static"], c4["normal rolling"])):
        ax.text(2, i + 0.17, f"{st * 100:.0f}", va="center", fontsize=8, color="white", fontweight="bold")
        ax.text(2, i - 0.17, f"{r * 100:.0f}", va="center", fontsize=8, color="white", fontweight="bold")
    ax.set_yticks(y, c4.index); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("coverage of 80% interval, normal period (%)")
    target_line(ax, 80, "", horizontal=False)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.5)
    ax.set_title("RQ3 extension: when the real factory differs from the simulator")
    save(fig, "fig6_misspecification.png")


# Figure 7: RQ4 blame accuracy
def fig_rq4(rq4, sens):
    r = rq4.set_index("regime")["blame correct"] * 100
    fig, ax = plt.subplots(figsize=(8, 3.2))
    labels = ["Substrate crunch\n(one tier-2 cause)", "Gallium shock\n(one tier-3 cause)", "Correlated\n(both causes)"]
    x = np.arange(3)
    ax.bar(x, r.values, width=0.45, color=BLUE)
    ci = rq4.set_index("regime")[["blame ci low", "blame ci high"]] * 100
    ax.errorbar(x, r.values, yerr=[r.values - ci.iloc[:, 0].values, ci.iloc[:, 1].values - r.values],
                fmt="none", ecolor=TEXT2, capsize=4, lw=1)
    for j, col in [(0, "RQ4 blame R2"), (1, "RQ4 blame R3")]:
        lo, hi = sens[col].min() * 100, sens[col].max() * 100
        ax.vlines(j + 0.3, lo, hi, color=TEXT2, lw=1.2, linestyles="dotted")
        ax.text(j + 0.34, hi, f"{len(sens)} variants:\n{lo:.0f}-{hi:.0f}%", fontsize=7.5, color=TEXT2, va="top")
    for i, v in enumerate(r.values):
        ax.text(i, 2, f"{v:.0f}%", ha="center", va="bottom", color="white", fontsize=9, fontweight="bold")
    ax.set_xticks(x, labels); ax.set_ylim(0, 100); ax.set_ylabel("orders where SHAP blames\nthe true cause (%)")
    target_line(ax, 50, "coin flip 50")
    ax.grid(axis="x", visible=False)
    ax.set_title("RQ4: SHAP blames the simulated cause only modestly above chance, and unstably across variants")
    save(fig, "fig7_rq4.png")


# Figure 8: sensitivity summary
def fig_sensitivity(sens):
    holds = {"RQ1 fewer contradictions, equal coverage": sens["RQ1 holds"],
             "RQ2 tier-2 adds value": sens["RQ2 PR-AUC B"] > sens["RQ2 PR-AUC A"],
             "RQ2 unseen tier-3 news adds nothing": (sens["RQ2 shock C"] - sens["RQ2 shock B"]).abs() < 0.01,
             "RQ3 calibration collapses after shock": sens["RQ3 cover R3 recovery"] < 0.70,
             "RQ4 blame better than a coin flip": (sens["RQ4 blame R2"] > 0.5) & (sens["RQ4 blame R3"] > 0.5)}
    n = len(sens)
    vals = pd.Series({k: v.sum() for k, v in holds.items()})
    fig, ax = plt.subplots(figsize=(8, 3))
    y = np.arange(len(vals))
    ax.barh(y, vals.values, height=0.45, color=BLUE)
    for i, v in enumerate(vals.values):
        ax.text(v + 0.2, i, f"{v} of {n}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, vals.index); ax.invert_yaxis(); ax.set_xlim(0, n + 2.5)
    ax.set_xticks([0, 5, 10, 15, n])
    ax.set_xlabel("simulator variants in which the finding still holds")
    ax.grid(axis="y", visible=False)
    ax.set_title("Sensitivity analysis: robust vs conditional findings")
    save(fig, "fig8_sensitivity.png")


if __name__ == "__main__":
    df = pd.read_csv(DATASET)
    sens = pd.read_csv(result("sensitivity_results.csv"))
    fig_system()
    fig_timeline(df)
    fig_rq1(pd.read_csv(result("rq1_rotation_results.csv")))
    fig_rq2(pd.read_csv(result("rq2_results.csv")), pd.read_csv(result("ext_past_shock_results.csv")))
    fig_rq3(df)
    fig_c4(pd.read_csv(result("ext_misspecification_results.csv")))
    fig_rq4(pd.read_csv(result("rq4_results.csv")), sens)
    fig_sensitivity(sens)
