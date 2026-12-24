import pathlib

import numpy as np
import pandas as pd

df = (
    pd.read_csv("data/source/train.csv")
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)
out = pathlib.Path("data/raw")
out.mkdir(parents=True, exist_ok=True)

for month, idx in enumerate(np.array_split(np.arange(len(df)), 12), 1):
    batch = df.iloc[idx].copy()
    if month in (10, 11):  # drift
        batch["overtime_hours_per_week"] *= 1.25
    if month == 12:  # contract break
        batch = batch.drop(columns="burnout_score")
    batch.to_parquet(out / f"2026-{month:02d}.parquet", index=False)
