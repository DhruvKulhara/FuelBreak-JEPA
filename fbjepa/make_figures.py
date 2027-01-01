"""make_figures.py - draw the three poster charts from the evaluation CSVs.

Usage (PC or Mac, from the fbjepa folder; needs only pandas, numpy, matplotlib):
    python make_figures.py

It reads results/eval_*.csv (the 300 test fires) and results/val_*.csv (the 200
validation fires) and writes three PNG files to figures/:
  1_test_reduction.png   every method's burned-area reduction on the test fires, with 95% CIs
  2_speed_vs_accuracy.png  planning time (log scale) against reduction: the trade-off
  3_dagger_climb.png     validation reduction after each round of data aggregation

Method names follow analyze.py: the run folder becomes a label, e.g. runs/jepa_r3_s1
-> "jepa[r3]", and the seeds of one variant are pooled. Only the final variants and
the baselines are drawn; the dropped experiments (spatial, agg, ...) stay in analyze.py.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")                        # write files, never open a window
import matplotlib.pyplot as plt              # noqa: E402
import numpy as np                           # noqa: E402
import pandas as pd                          # noqa: E402

# Colours: one per family, so a colour always means the same kind of planner.
JEPA, PIXEL, SIM, BASE = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, INK2 = "#191919", "#666666"             # text colours (never the series colour)

# What to draw on the test chart: (label in the CSVs, name on the poster, family colour).
TEST_METHODS = [
    ("none", "No breaks", BASE),
    ("random", "Random", BASE),
    ("rule_hv", "Rule of thumb", BASE),            # straight-line version (diagonal lines leak)
    ("jepa[r3]", "JEPA (ours)", JEPA),
    ("pixel[agg]", "Pixel model", PIXEL),          # retrained on the same fires as JEPA r3
    ("jepa_check[r3]", "JEPA + SimFire check", JEPA),
    ("pixel_check[agg]", "Pixel + SimFire check", PIXEL),
    ("jepa_check[r3_ens_k20]", "JEPA ensemble + top-20 check", JEPA),
    ("pixel_check[agg_ens_k20]", "Pixel ensemble + top-20 check", PIXEL),
    ("sim", "Simulator planner", SIM),
]
# Where to put a label beside its point in the speed chart (points apart, text below/left
# when two points sit close together): name -> (x offset, y offset, alignment)
LABEL_POS = {
    "JEPA (ours)": (0, -16, "center"),
    "Pixel model": (8, -4, "left"),
    "JEPA + SimFire check": (-8, -4, "right"),
    "Pixel + SimFire check": (8, -12, "left"),
    "JEPA ensemble + top-20 check": (-8, 6, "right"),
}
# The DAgger chart: model versions in order, and what each is called on the poster.
ROUNDS = [("roll", "No aggregation"), ("rollagg", "Round 1"), ("r2", "Round 2"), ("r3", "Round 3")]


def load(pattern):
    """Read every CSV matching the pattern and label each row by method + model variant."""
    files = sorted(glob.glob(pattern))
    if not files:
        return pd.DataFrame(columns=["method", "reduction_pct", "plan_seconds"])
    df = pd.concat([pd.read_csv(f).fillna({"run": ""}) for f in files])
    for col in ["landscape_id", "reduction_pct", "plan_seconds"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")       # stray header rows -> NaN
    df = df.dropna(subset=["landscape_id", "reduction_pct"])
    df = df.drop_duplicates(["landscape_id", "method", "run"])  # same rule as analyze.py
    variant = (df["run"].astype(str).str.split("/").str[-1]
               .str.replace(r"_s\d+$", "", regex=True)
               .str.replace(r"^(jepa|pixel)_?", "", regex=True))
    df["method"] = [m if v in ("", "nan", "simfire") else f"{m}[{v}]"
                    for m, v in zip(df["method"], variant)]
    return df


def mean_ci(x, rng, n=10000):
    """Mean and 95% bootstrap CI, resampling scenarios with replacement (as in analyze.py)."""
    x = np.asarray(x)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return x.mean(), lo, hi


def style(ax):
    """Quiet axes: no top/right frame, light grid, grey tick labels."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c8c8c8")
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    rng = np.random.default_rng(0)                    # fixed seed: same CIs every run
    os.makedirs("figures", exist_ok=True)
    test, val = load("results/eval_*.csv"), load("results/val_*.csv")

    # The simulator planner was first timed while other jobs shared the CPU. If the solo
    # re-timing exists (results/time_sim.csv), use its time for the simulator.
    retime = load("results/time_sim.csv")
    sim_secs = retime.loc[retime["method"] == "sim", "plan_seconds"].mean() \
        if len(retime) else np.nan

    stats = []                                        # (name, colour, mean, lo, hi, seconds)
    for key, name, colour in TEST_METHODS:
        g = test[test["method"] == key]
        if g.empty:
            print(f"skipped {key}: no test rows")
            continue
        m, lo, hi = mean_ci(g["reduction_pct"], rng)
        secs = g["plan_seconds"].mean()
        if key == "sim" and not np.isnan(sim_secs):
            secs = sim_secs
        stats.append((name, colour, m, lo, hi, secs))

    # ---- 1: reduction on the test fires -------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(stats))[::-1]                   # first method at the top
    for yi, (name, colour, m, lo, hi, _) in zip(y, stats):
        ax.barh(yi, m, height=0.6, color=colour)
        ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, capsize=3, lw=1)
        ax.text(hi + 1.5, yi, f"{m:.1f}%", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, [s[0] for s in stats], fontsize=10, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Burned area reduced vs. no breaks (%), mean with 95% CI", color=INK2)
    ax.set_title("Test set: 300 unseen landscapes", loc="left", color=INK, fontsize=12)
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig("figures/1_test_reduction.png", dpi=200)
    plt.close(fig)

    # ---- 2: speed vs accuracy -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, colour, m, lo, hi, secs in stats:
        if secs <= 0.01:                              # none/random/rule take no planning time
            continue
        ax.errorbar(secs, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=8, color=colour,
                    ecolor=colour, capsize=3, mec="white", mew=1.5)
        dx, dy, ha = LABEL_POS.get(name, (8, -4, "left"))   # nudge labels that would overlap
        ax.annotate(name, (secs, m), xytext=(dx, dy), textcoords="offset points",
                    fontsize=9, color=INK, ha=ha)
    ax.set_xscale("log")
    ax.set_xlim(0.08, 1000)                           # room for the simulator's label
    ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_xlabel("Planning time per fire (seconds, log scale)", color=INK2)
    ax.set_ylabel("Burned area reduced (%)", color=INK2)
    ax.set_ylim(0, 100)
    ax.set_title("Faster planners lose some accuracy; a short SimFire check wins most of it back",
                 loc="left", color=INK, fontsize=11)
    style(ax)
    fig.tight_layout()
    fig.savefig("figures/2_speed_vs_accuracy.png", dpi=200)
    plt.close(fig)

    # ---- 3: DAgger climb on the validation fires -----------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(ROUNDS))
    # both lines are JEPA, so both are blue; dashed + squares tell the check version apart
    for prefix, name, ls, marker in [("jepa", "JEPA alone", "-", "o"),
                                     ("jepa_check", "JEPA + SimFire check", "--", "s")]:
        means = []
        for key, _ in ROUNDS:
            g = val[val["method"] == f"{prefix}[{key}]"]
            means.append(mean_ci(g["reduction_pct"], rng)[0] if len(g) else np.nan)
        ax.plot(x, means, color=JEPA, lw=2, ls=ls, marker=marker, ms=8, mec="white", mew=1.5)
        for xi, m in zip(x, means):
            if not np.isnan(m):
                ax.annotate(f"{m:.1f}%", (xi, m), xytext=(0, 10), textcoords="offset points",
                            ha="center", fontsize=9, color=INK)
        last = next((m for m in reversed(means) if not np.isnan(m)), None)
        if last is not None:                          # name each line at its end, no legend needed
            ax.annotate(name, (x[-1], last), xytext=(14, -4), textcoords="offset points",
                        fontsize=10, color=INK)
    ax.set_xticks(x, [r[1] for r in ROUNDS], color=INK)
    ax.set_xlim(-0.3, len(ROUNDS) - 1 + 1.3)          # room for the line names on the right
    ax.set_ylim(0, 100)
    ax.set_ylabel("Burned area reduced (%), validation", color=INK2)
    ax.set_title("Each round of planner-chosen training fires improves the model",
                 loc="left", color=INK, fontsize=12)
    style(ax)
    fig.tight_layout()
    fig.savefig("figures/3_dagger_climb.png", dpi=200)
    plt.close(fig)
    print("saved figures/1_test_reduction.png, 2_speed_vs_accuracy.png, 3_dagger_climb.png")


if __name__ == "__main__":
    main()
