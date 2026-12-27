"""demo_app.py - the interactive demo (Research Plan step 9).

You draw fuel breaks on a test landscape, the JEPA predicts how much will burn, and
you compare your layout with the planner's. If SimFire is installed, one button burns
every layout in the real simulator, to see who was right.
Usage (from the fbjepa folder):
    streamlit run demo_app.py

Streamlit runs this whole file again from top to bottom every time you click something.
So anything slow is either cached (@st.cache_...: computed once and remembered) or kept
in st.session_state (a dictionary that survives the re-runs).
"""
import base64
import glob
import io
import os
import threading
import time

import matplotlib
matplotlib.use("Agg")                                    # draw into memory, no window
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402
import streamlit as st                                   # noqa: E402
import streamlit.components.v1 as components             # noqa: E402
import torch                                             # noqa: E402

from common import (BURNED, BURNING, DIRECTIONS, GRID, NEAR, SEG_LEN, SEGMENTS,  # noqa: E402
                    downwind_vector, make_observation, pick_device)
from layouts import render, rule_of_thumb                # noqa: E402
from models import Readout, load_jepa                    # noqa: E402
from planner import EnsembleScorer, JepaScorer, cem_plan, score_once  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ACRES = 50.0 ** 2 / 43560.0                              # one 50 ft x 50 ft cell in acres
CHECK_K = 20                                             # layouts SimFire checks in "JEPA + SimFire check"
BREAK_COLOUR = "#1f3fbf"                                 # blue: stands out from both ground and fire
draw_breaks = components.declare_component("draw_breaks", path=os.path.join(HERE, "draw_breaks"))


# --------------------------------------------------------------------------
# Loading (each of these runs once, then Streamlit remembers the answer)
# --------------------------------------------------------------------------
@st.cache_resource
def load_scenarios():
    return dict(np.load(os.path.join(HERE, "demo_data.npz")))


@st.cache_resource(show_spinner="Loading the JEPA models...")
def load_scorer(paths):
    """One JEPA + readout head per path; several paths are averaged (an ensemble)."""
    device = pick_device()                               # "mps" = the Mac's GPU
    members = []
    for path in paths:
        head = Readout().to(device).eval()
        head.load_state_dict(torch.load(os.path.join(os.path.dirname(path), "readout.pt"),
                                        map_location=device)["model"])
        members.append(JepaScorer(load_jepa(path, device), head, device))
    scorer = members[0] if len(members) == 1 else EnsembleScorer(members)
    # one warm-up plan, so GPU start-up isn't counted in the planning time (as in evaluate.py)
    cem_plan(scorer, start_picture(0), ignition_of(0), iters=1)
    return scorer


@st.cache_resource
def simfire_problem():
    """None if SimFire works on this computer, otherwise the reason it doesn't."""
    try:
        import simfire_tools                             # noqa: F401
        return None
    except Exception as e:                               # not installed, or a broken install
        return f"{type(e).__name__}: {e}"


@st.cache_resource
def simfire_lock():
    """SimFire can burn only one fire at a time; with two browser tabs open, one must wait."""
    return threading.Lock()


@st.cache_resource(max_entries=3, show_spinner="Rebuilding this landscape in SimFire...")
def rebuild_landscape(row):
    """Return (sim, True if its no-break fire burns exactly as many cells as the saved one)."""
    from simfire_tools import rebuild
    with simfire_lock():
        sim, _, burned = rebuild(int(load_scenarios()["land_id"][row]))
    return sim, burned == int(load_scenarios()["burned"][row])


@st.cache_data(max_entries=500, show_spinner=False)
def simfire_burn(row, mask):
    """Burn this layout in SimFire. Returns (burned cells, the fire map at minute 30)."""
    import generate_data as gd                           # simfire_tools put the repo root on the path
    sim, _ = rebuild_landscape(row)
    with simfire_lock():
        frames, burned = gd.run_fire(sim, mask > 0.5)
    return burned, frames[-1]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def ignition_of(row):
    return tuple(int(v) for v in load_scenarios()["ignition"][row])


def start_picture(row):
    """The (1, 1, 6, 64, 64) minute-0 picture the planner starts from."""
    d = load_scenarios()
    one = slice(row, row + 1)                            # keeps the batch dimension of size 1
    return make_observation(torch.from_numpy(d["start_frame"][one][:, None]),
                            torch.from_numpy(d["elevation"][one]),
                            torch.from_numpy(d["wind_speed"][one]),
                            torch.from_numpy(d["wind_dir"][one]),
                            torch.from_numpy(d["moisture"][one]))


def draw_map(row, mask=None, fire=None, for_drawing=False):
    """Ground height in the background, then fire, fuel breaks, ignition point and wind arrow."""
    d = load_scenarios()
    fig = plt.figure(figsize=(4, 4), dpi=160)
    ax = fig.add_axes([0, 0, 1, 1])                      # the map fills the whole picture
    ax.imshow(d["elevation"][row], cmap="Greys", alpha=0.25)  # darker = higher
    if fire is not None:
        burnt = (fire == BURNING) | (fire == BURNED)     # what we count as burned area
        ax.imshow(np.ma.masked_where(~burnt, burnt), cmap="autumn", vmin=-1, vmax=2, alpha=0.75)
    if mask is not None:
        breaks = matplotlib.colors.ListedColormap([BREAK_COLOUR])
        ax.imshow(np.ma.masked_where(mask < 0.5, mask), cmap=breaks)
    x, y = ignition_of(row)
    ax.plot(x, y, "*", color="red", markeredgecolor="white", markersize=15)
    vx, vy = downwind_vector(float(d["wind_dir"][row]))  # the way the wind pushes the fire
    ax.annotate("", xy=(7 + 5 * vx, 7 + 5 * vy), xytext=(7 - 5 * vx, 7 - 5 * vy),
                arrowprops=dict(arrowstyle="-|>", lw=2.5, color="black", mutation_scale=18))
    if for_drawing:                                      # where a break is allowed to start
        ax.add_patch(plt.Rectangle((x - NEAR - 0.5, y - NEAR - 0.5), 2 * NEAR + 1, 2 * NEAR + 1,
                                   fill=False, ls="--", lw=1.2, color="black", alpha=0.6))
    ax.set_xlim(-0.5, GRID - 0.5)
    ax.set_ylim(GRID - 0.5, -0.5)                        # row 0 at the top, like the grid
    ax.axis("off")
    out = io.BytesIO()
    fig.savefig(out, format="png")
    plt.close(fig)
    return out.getvalue()


def acres(cells):
    return f"{cells * ACRES:.0f} acres"


def show_burn(column, title, cells, no_break_cells):
    """One big number, with the change compared with no breaks underneath."""
    change = -round(less_burned(cells, no_break_cells))  # negative = less burned = good (green)
    column.metric(title, acres(cells), f"{change:+d}% burned" if change else "no change",
                  delta_color="inverse" if change else "off", delta_arrow="auto" if change else "off")


def less_burned(cells, no_break_cells):
    """Burned-area reduction in %, the main measure of the project."""
    return 100 * (no_break_cells - cells) / max(no_break_cells, 1)


# --------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------
st.set_page_config(page_title="FuelBreak-JEPA demo", layout="wide")
st.title("Can you beat the planner?")
st.write("A fire starts at the red star and burns for 30 minutes. Place 4 fuel breaks to stop it, "
         "then see how your layout compares with our AI planner's.")

data = load_scenarios()
checkpoints = sorted(glob.glob(os.path.join(HERE, "runs", "jepa_r3_s*", "best.pt")))
if not checkpoints:
    st.error("No trained models found. Unpack fbj_mac.tar.gz in the repo folder, so that "
             "fbjepa/runs/jepa_r3_s0/best.pt exists (see the demo section of fbjepa/README.md).")
    st.stop()
no_simfire = simfire_problem()

with st.sidebar:
    row = st.selectbox("Landscape", range(len(data["land_id"])),
                       format_func=lambda r: f"Test landscape {r + 1}")
    st.write(f"Wind: {data['wind_speed'][row]:.0f} mph (arrow on the map)  \n"
             f"Fuel moisture: {100 * data['moisture'][row]:.0f}%  \n"
             f"Map: {GRID * 50:,} ft wide, {acres(GRID * GRID)}")
    st.caption("Darker cells are higher ground. SimFire's random terrain is rough: the height changes "
               "from cell to cell. These landscapes were never used in training.")
    names = ["All seeds averaged"] * (len(checkpoints) > 1) + \
            [os.path.basename(os.path.dirname(c)) for c in checkpoints]
    picked = st.selectbox("JEPA model", names)
    modes = ["JEPA alone"] + [f"JEPA, then SimFire checks its top {CHECK_K}"] * (no_simfire is None)
    mode = st.radio("Planner", modes)
    if no_simfire:
        st.caption(f"SimFire isn't available here, so only predictions are shown. ({no_simfire})")

paths = tuple(checkpoints) if picked == "All seeds averaged" else \
    tuple(c for c in checkpoints if os.path.basename(os.path.dirname(c)) == picked)
scorer = load_scorer(paths)
ign, obs0 = ignition_of(row), start_picture(row)

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Your fuel breaks")
    st.caption(f"Drag on the map to place a break. Each one is {SEG_LEN} cells ({SEG_LEN * 50} ft) long, "
               "snaps to the nearest of 4 directions, and starts inside the dashed box.")
    background = "data:image/png;base64," + base64.b64encode(draw_map(row, for_drawing=True)).decode()
    drawn = draw_breaks(background=background, ignition=list(ign), grid=GRID, near=NEAR,
                        seg_len=SEG_LEN, segments=SEGMENTS, directions=DIRECTIONS,
                        break_colour=BREAK_COLOUR, key=f"draw_{row}", default=[])

# Every layout we compare: name -> (64, 64) mask
layouts = {"No breaks": torch.zeros(GRID, GRID)}
if drawn:
    layouts["You"] = render(torch.tensor(drawn)[None], ign)[0]

plan_key = f"plan_{row}_{picked}_{mode}"                 # a plan belongs to these exact settings
with right:
    st.subheader("JEPA's prediction")
    none_pred = score_once(scorer, obs0, layouts["No breaks"])
    a, b = st.columns(2)
    a.metric("No breaks", acres(none_pred))
    if drawn:
        you_pred = score_once(scorer, obs0, layouts["You"])
        show_burn(b, "Your breaks", you_pred, none_pred)
    else:
        b.metric("Your breaks", "draw one")
    st.caption("The JEPA predicts how much burns, not a picture of where.")

    if st.button("Run the planner", type="primary"):
        with st.spinner("Planning..."):
            t0 = time.time()
            # the same settings and random seed as evaluate.py
            seed = int(data["land_id"][row])
            if mode == "JEPA alone":
                mask, _, evals, _ = cem_plan(scorer, obs0, ign, seed=seed)
            else:
                rebuild_landscape(row)                   # setting up SimFire isn't planning time
                t0 = time.time()
                _, _, evals, _, top = cem_plan(scorer, obs0, ign, seed=seed, top_k=CHECK_K)
                burns = [simfire_burn(row, m.numpy())[0] for m in top]
                mask = top[int(np.argmin(burns))]
            st.session_state[plan_key] = (mask, evals, time.time() - t0)
    if plan_key in st.session_state:
        mask, evals, secs = st.session_state[plan_key]
        layouts["Planner"] = mask
        plan_pred = score_once(scorer, obs0, mask)
        c, d = st.columns(2)
        show_burn(c, "Planner's breaks", plan_pred, none_pred)
        d.metric("Planning time", f"{secs:.2f} s", f"{evals} layouts tried",
                 delta_color="off", delta_arrow="off")

layouts["Rule of thumb"] = render(rule_of_thumb(ign, float(data["wind_dir"][row])), ign)[0]

st.divider()
st.subheader("Compare")
truth = False
if no_simfire is None:
    truth = st.toggle("Burn every layout in SimFire (the real simulator)")
    if truth and not rebuild_landscape(row)[1]:
        st.warning("SimFire rebuilt this landscape slightly differently from the one on our PC, so its "
                   "numbers can differ from our test results. All layouts below still use the same one.")
none_true = simfire_burn(row, layouts["No breaks"].numpy())[0] if truth else None
for col, (name, mask) in zip(st.columns(4), layouts.items()):
    with col:
        predicted = score_once(scorer, obs0, mask)
        fire = None
        lines = f"JEPA predicts **{acres(predicted)}** burned"
        if truth:
            burned, fire = simfire_burn(row, mask.numpy())
            lines += f"  \nSimFire: **{acres(burned)}** burned"
            if name != "No breaks":
                lines += f" ({less_burned(burned, none_true):.0f}% less)"
        st.markdown(f"**{name}**")
        st.image(draw_map(row, mask.numpy(), fire), width="stretch")
        st.markdown(lines)
if truth:
    st.caption("Orange is what SimFire burned in 30 minutes.")
