"""analyze.py - turn evaluation CSVs into the numbers for the poster (Data Analysis section).

Usage:
    python analyze.py results/eval_s0.csv results/eval_sim.csv

Prints, for every method: mean burned-area reduction with a 95% bootstrap
confidence interval, mean planning time, and the speed-up of the JEPA planner
over the simulator planner. Then paired Wilcoxon signed-rank tests of the JEPA
planner against each other method on the same scenarios, with Holm correction.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

df = pd.concat([pd.read_csv(f).fillna({"run": ""}) for f in sys.argv[1:]])
# A run that was stopped and restarted can leave a second header line or a cut-off
# row in the middle of a file. Turn number columns into numbers and drop such rows.
for col in ["landscape_id", "burned", "no_break_burned", "reduction_pct", "plan_seconds"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["landscape_id", "burned", "reduction_pct"])
df = df.drop_duplicates(["landscape_id", "method", "run"])
# Name each model variant by its run folder without the seed, e.g. runs/jepa_spatial_s1 ->
# "jepa[spatial]", so different variants are never averaged together. Seeds of one
# variant ARE averaged (that is what training 3 seeds is for).
variant = (df["run"].astype(str).str.split("/").str[-1]
           .str.replace(r"_s\d+$", "", regex=True).str.replace(r"^(jepa|pixel)_?", "", regex=True))
df["method"] = [m if v in ("", "nan", "simfire") else f"{m}[{v}]"
                for m, v in zip(df["method"], variant)]
rng = np.random.default_rng(0)


def bootstrap_ci(x, n=10000):
    """95% CI of the mean: resample the scenarios with replacement many times."""
    x = np.asarray(x)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


print(f"{'method':16s} {'n':>4s} {'reduction %':>12s} {'95% CI':>17s} {'plan s':>9s}")
summary = {}
for m, g in df.groupby("method"):
    lo, hi = bootstrap_ci(g["reduction_pct"])
    summary[m] = g
    print(f"{m:16s} {len(g):4d} {g['reduction_pct'].mean():12.1f}   [{lo:6.1f}, {hi:6.1f}] "
          f"{g['plan_seconds'].mean():9.3f}")

jepas = [m for m in summary if m.startswith("jepa") and "check" not in m]
for j in jepas:
    if "sim" in summary:
        speedup = summary["sim"]["plan_seconds"].mean() / summary[j]["plan_seconds"].mean()
        ratio = summary[j]["reduction_pct"].mean() / summary["sim"]["reduction_pct"].mean()
        print(f"H2 {j}: keeps {ratio * 100:.0f}% of the simulator planner's reduction, "
              f"plans {speedup:.0f}x faster")

for j in jepas:
    # paired tests: same scenarios, this JEPA variant vs each other method
    wide = df.pivot_table(index="landscape_id", columns="method", values="burned")
    others = [m for m in wide.columns if m != j]
    tests = []
    for m in others:
        both = wide[[j, m]].dropna()
        if len(both) >= 5 and (both[j] != both[m]).any():
            stat, pval = wilcoxon(both[j], both[m])
            tests.append((m, len(both), pval, (both[j] - both[m]).median()))
    # Holm correction: sort p-values, multiply the k-th smallest by (number left), keep monotone
    tests.sort(key=lambda t: t[2])
    adjusted, running = [], 0.0
    for k, t in enumerate(tests):
        running = max(running, min(1.0, t[2] * (len(tests) - k)))
        adjusted.append(running)
    print(f"\n{j} vs   n   median burned difference (cells)   Holm p")
    for (m, n, _, med), padj in zip(tests, adjusted):
        print(f"{m:16s} {n:4d}   {med:+10.0f}                         {padj:.4g}")
