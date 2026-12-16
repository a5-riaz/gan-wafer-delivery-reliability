# Delivery reliability of GaN epitaxial wafers under upstream disruption

A simulation-based testbed, motivated by the UK compound semiconductor sector, for predicting and
explaining the delivery reliability of GaN epitaxial wafers when tier-2 suppliers (TMGa precursor,
substrates) and tier-3 gallium supply are disrupted. All data are synthetic.

MSc dissertation project, University of the West of England, Bristol.

## Research questions
| | Question | Script |
|---|---|---|
| RQ1 | Can a single calibrated predictive distribution provide consistent delay, lateness-probability and interval forecasts, compared with separate models? | `rq1_evaluate.py`, `rq1_rotation.py` |
| RQ2 | How much do tier-2 and tier-3 signals improve late-order detection, and at what lead horizon? | `rq2_signals.py`, `ext_past_shock.py` |
| RQ3 | Do accuracy and interval coverage hold under an unseen export-control regime and under simulator misspecification? | `rq3_shift.py`, `ext_misspecification.py` |
| RQ4 | Do SHAP and permutation importance recover the true upstream drivers, including under correlated shocks? | `rq4_explain.py` |

## Approach
- **Simulator** (`simulator.py`, SimPy): MOCVD epi house with reactor capacity, maintenance stops, yield and regrowth; TMGa and
  substrate stores replenished by (s, Q) policies; a gallium export shock that reaches the TMGa supplier
  after a lag. Regimes: R0 normal operation (baseline) and four disruption regimes, R1 demand spike,
  R2 substrate crunch, R3 gallium shock and R4 correlated shock. The gallium mechanism first appears in
  year 5, so models trained on years 1-4 have never seen it. Each replication runs 2,555 days: six years of
  order arrivals (the first 90 days are a warm-up and are discarded) plus a 365-day run-off with no new
  orders. Five replications. Failed growth runs are regrown until the order's runs have passed.
- **Simulated ground truth** (`ground_truth.py`), valid only within the simulator and its assumptions: for each disruption episode, the simulator is re-run with that
  episode's cause switched off, using the same random numbers (Common Random Numbers). The difference in
  delay is the counterfactual effect of the cause within the simulator. A placebo test checks that orders
  placed before a switched-off episode are exactly unchanged.
- **Model**: 19 LightGBM quantile regressors form a predictive distribution of delay (delivery date minus
  promised date); the median delay, P(late) and the 10-90% interval are read from the calibrated distribution
  (conformal shifts, then a cross-fitted isotonic correction of P(late)). Calibration uses a scaled conformal shift and isotonic regression.
  Baselines include separate models with equal calibration (conformalized quantile regression + isotonic).
  Under regime shift, rolling recalibration and adaptive conformal inference use delayed outcome feedback.
- **Statistics**: five rotations (each replication once as the test set) and block-bootstrap 95%
  confidence intervals for differences between methods (`stats_utils.py`).
- **Validation**: verification, extreme-condition and placebo tests (`verify_simulator.py`), a capacity
  report (`capacity_report.py`), a sourced assumptions register (`docs/assumptions_register.md`), and a
  sensitivity analysis with 21 one-at-a-time variants plus a 2 x 2 x 2 factorial over gallium severity,
  substrate crunch severity and promising policy (`sensitivity.py`).

## Setup
```
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Reproducing the results
Results were produced with Python 3.14 and the library versions pinned in `requirements.txt`.
Run everything in order with `python run_all.py` (about one hour; scripts run one at a time), or step by step:
```
python verify_simulator.py
python build_dataset.py
python capacity_report.py
python rq1_evaluate.py
python rq1_reliability.py
python rq1_calibration_checks.py
python rq1_rotation.py
python rq2_signals.py
python ext_past_shock.py
python rq3_shift.py
python ext_misspecification.py
python rq4_explain.py
python sensitivity.py
python make_figures.py
streamlit run app.py
```
Generated data are written to `data/`, result tables to `results/` and figures to `figures/`.
All randomness is seeded, so the simulated data are identical on every machine. Model results can
differ in the third decimal place across machines and library versions because LightGBM uses
multiple threads.

## Repository structure
| File | Purpose |
|---|---|
| `simulator.py` | Discrete-event supply-chain simulator |
| `ground_truth.py` | Counterfactual effects per order |
| `build_dataset.py` | Five replications with ground truth |
| `verify_simulator.py` | Verification, extreme-condition and placebo tests |
| `capacity_report.py` | Runs per order, regrowths, reactor utilisation and queue |
| `run_all.py` | Runs every step in order |
| `rq1_data.py` | Features, leakage exclusions, replication-based splits |
| `rq1_model.py` | Quantile-distribution model and evaluation metrics |
| `rq1_calibration.py` | Conformal shift and isotonic calibration |
| `rq1_evaluate.py`, `rq1_rotation.py`, `rq1_reliability.py`, `rq1_calibration_checks.py` | RQ1 evaluation against baselines; P(late) reliability; comparison of calibration designs and tail rules |
| `rq2_signals.py`, `ext_past_shock.py` | RQ2 |
| `rq3_shift.py`, `ext_misspecification.py` | RQ3 |
| `rq4_explain.py` | RQ4 |
| `sensitivity.py` | Sensitivity analysis |
| `stats_utils.py` | Block-bootstrap confidence intervals |
| `docs/assumptions_register.md` | Parameter values, classification and sources |
| `make_figures.py` | Figures |
| `app.py` | Streamlit application |
| `paths.py` | Output locations |

## Application
`streamlit run app.py` opens a five-page application: order risk prediction, explanation with a
reliability panel, a live scenario simulator, the value of upstream visibility, and model performance
under regime shift and misspecification.
