"""Locations of generated data, results and figures."""
import os

DATA_DIR, RESULTS_DIR, FIGURES_DIR = "data", "results", "figures"
DATASET = os.path.join(DATA_DIR, "dataset_final.csv")
DATASET_PAST_SHOCK = os.path.join(DATA_DIR, "dataset_past_shock.csv")

for _d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR):
    os.makedirs(_d, exist_ok=True)


def result(name):
    return os.path.join(RESULTS_DIR, name)
