"""paired.py - a paired test between any two methods on the same test fires.

analyze.py only tests each plain JEPA version against the others. This compares any
pair, e.g. the two "+ SimFire check" methods:
    python paired.py "jepa_check[r3]" "pixel_check[agg]" "jepa_check[r3_ens_k20]" "pixel_check[agg_ens_k20]"
(arguments come in pairs: A B A B ...). Names are the ones analyze.py prints.

For each method, seeds are averaged per fire first (one number per fire), then a
Wilcoxon signed-rank test compares burned cells fire by fire, with Holm correction
over the pairs asked for.
"""
import glob
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

df = pd.concat([pd.read_csv(f).fillna({"run": ""}) for f in sorted(glob.glob("results/eval_*.csv"))])
for col in ["landscape_id", "burned", "reduction_pct"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")       # stray header rows -> NaN
df = df.dropna(subset=["landscape_id", "burned"]).drop_duplicates(["landscape_id", "method", "run"])
variant = (df["run"].astype(str).str.split("/").str[-1]      # same naming as analyze.py
           .str.replace(r"_s\d+$", "", regex=True).str.replace(r"^(jepa|pixel)_?", "", regex=True))
df["method"] = [m if v in ("", "nan", "simfire") else f"{m}[{v}]" for m, v in zip(df["method"], variant)]
per_fire = df.groupby(["method", "landscape_id"])[["burned", "reduction_pct"]].mean()

names = sys.argv[1:]
rows = []
for a, b in zip(names[::2], names[1::2]):
    x, y = per_fire.loc[a], per_fire.loc[b]
    common = x.index.intersection(y.index)                   # fires both methods have
    d = x.loc[common, "burned"] - y.loc[common, "burned"]    # negative = A burns less
    p = wilcoxon(d).pvalue
    rows.append([a, b, len(common), x.loc[common, "reduction_pct"].mean(),
                 y.loc[common, "reduction_pct"].mean(), float(np.median(d)), p])
order = np.argsort([r[-1] for r in rows])                   # Holm: smallest p first
m, running = len(rows), 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (m - rank) * rows[i][-1]))
    rows[i].append(running)
print(f"{'A':26s} {'B':28s} {'n':>4s} {'A %':>6s} {'B %':>6s} {'median A-B cells':>17s} {'Holm p':>10s}")
for a, b, n, ra, rb, med, p, holm in rows:
    print(f"{a:26s} {b:28s} {n:4d} {ra:6.1f} {rb:6.1f} {med:17.0f} {holm:10.3g}")
