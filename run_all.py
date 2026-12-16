"""Regenerate every dataset, result table and figure in the order used for the report.
Run: python run_all.py        (about 45-60 minutes; scripts run one at a time)
"""
import subprocess
import sys
import time

STEPS = ["verify_simulator.py", "build_dataset.py", "capacity_report.py", "rq1_evaluate.py", "rq1_reliability.py", "rq1_calibration_checks.py",
         "rq1_rotation.py", "rq2_signals.py", "ext_past_shock.py", "rq3_shift.py",
         "ext_misspecification.py", "rq4_explain.py", "sensitivity.py", "make_figures.py"]

if __name__ == "__main__":
    for step in STEPS:
        t0 = time.time()
        print(f"\n===== {step} =====", flush=True)
        subprocess.run([sys.executable, step], check=True)
        print(f"----- {step} finished in {time.time() - t0:.0f} s", flush=True)
