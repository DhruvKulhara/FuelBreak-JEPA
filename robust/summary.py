"""summary.py - table of all results. Usage: python summary.py results/*.csv [--vs cross]

Mean reduction with a 95% bootstrap interval over landscapes, then a paired Wilcoxon
test of every method against --vs on the same landscapes, with Holm correction.
`diff` is the average difference to --vs in percentage points, with its own 95% interval
(d_low to d_high), landscape by landscape. If d_low is above -1, the method is at most
1 point worse than --vs.
Names ending in _s0, _s1, ... are training seeds; they are averaged per landscape first.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+")
p.add_argument("--vs", default="cross")
args = p.parse_args()
df = pd.concat([pd.read_csv(f) for f in args.files])
df["method"] = df["method"].str.replace(r"_s\d+$", "", regex=True)
g = df.groupby(["method", "landscape"])[["reduction_pct", "plan_seconds", "layouts"]].mean().reset_index()
wide = g.pivot(index="landscape", columns="method", values="reduction_pct")
rng, rows = np.random.default_rng(0), []
for m in wide:
    x = wide[m].dropna().to_numpy()
    ci = np.percentile(x[rng.integers(len(x), size=(10000, len(x)))].mean(1), [2.5, 97.5])
    both = wide[[m, args.vs]].dropna() if m != args.vs else None
    if both is not None and len(both) > 1:
        d = (both[m] - both[args.vs]).to_numpy()
        dci = [d.mean(), *np.percentile(d[rng.integers(len(d), size=(10000, len(d)))].mean(1), [2.5, 97.5])]
    else:
        dci = [np.nan] * 3
    pval = wilcoxon(both[m], both[args.vs]).pvalue if both is not None and len(both) > 5 else np.nan
    q = g[g.method == m]
    rows.append([m, len(x), x.mean(), *ci, q.plan_seconds.mean(), q.layouts.mean(), *dci, pval])
t = pd.DataFrame(rows, columns=["method", "n", "reduction_%", "low", "high", "plan_s", "layouts", "diff", "d_low", "d_high", f"p_vs_{args.vs}"])
c, run = t.columns[-1], 0.0
order = t[c].dropna().sort_values().index
for i, k in enumerate(order):                            # Holm: smallest p gets the biggest penalty
    run = max(run, min(1.0, (len(order) - i) * t.loc[k, c]))
    t.loc[k, c] = run
print(t.sort_values("reduction_%").to_string(index=False, float_format=lambda v: f"{v:.3g}"))
