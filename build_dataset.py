"""Five independent replications (seeds), each with counterfactual ground truth."""
import pandas as pd

from ground_truth import ground_truth
from paths import DATASET

SEEDS = [1, 2, 3, 4, 5]


def build(seeds=SEEDS):
    parts = []
    for seed in seeds:
        df = ground_truth(seed)
        df.insert(0, "seed", seed)
        parts.append(df)
        print(f"seed {seed}: {len(df)} orders, {df['late'].mean():.1%} late")
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    data = build()
    data.to_csv(DATASET, index=False)
    print(f"\n{DATASET}: {len(data)} orders, {data.shape[1]} columns, {data['late'].mean():.1%} late")
    print(data.groupby("regime")["late"].mean().round(3).to_string())
