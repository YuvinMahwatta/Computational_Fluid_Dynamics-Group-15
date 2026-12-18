# Group 15 - dashboard that compares the three eras:
#   Era 2 = U-Net, Era 4 = FNO, Era 5 = Poseidon-T.
#
# Run it from the project folder with:
#   streamlit run app/app.py
#
# The app only READS saved result files. It never trains or changes anything.
#
# How Streamlit works (useful for the viva):
#   - Streamlit runs this whole file from top to bottom every time the user clicks something.
#   - Each st.xxx(...) call puts one thing on the web page (text, chart, table, button).
#   - Slow work (reading files) is wrapped in @st.cache_data so it happens only once.
#
# Layout of this file:
#   1. Where the data is      - find the folder with the result files
#   2. Read the files         - load the CSV / JSON / NPZ results into tables
#   3. Look and feel          - colours, CSS and small helper functions for charts
#   4. The page               - hero banner, era cards, key findings, scorecard, then 9 tabs
#
# Where the numbers come from:
#   notebook 04 -> U-Net and FNO results       notebook 07 -> Poseidon-T results
#   notebook 08 -> three-model comparison and the resize (interpolation) experiment

import json
import os
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap


# ---------------------------------------------------------------------------
# 1. Where the data is
# ---------------------------------------------------------------------------
# The app looks in three places, in this order:
#   1. the folder given in the DASHBOARD_DATA_DIR environment variable
#   2. app/data inside the repo (if the group moves the data there later)
#   3. Documents/Group15_dashboard_data (the local copy)
# Why not inside Git: the team keeps result files out of the repository, so the data lives in a
# separate folder and the code only needs to know where to find it.
def find_data_dir():
    candidates = []
    if os.environ.get("DASHBOARD_DATA_DIR"):
        candidates.append(Path(os.environ["DASHBOARD_DATA_DIR"]))
    candidates.append(Path(__file__).parent / "data")
    candidates.append(Path.home() / "Documents" / "Group15_dashboard_data")
    # Use the first folder that really contains the main results table.
    for folder in candidates:
        if (folder / "results" / "metrics" / "three_model_comparison.csv").is_file():
            return folder
    return None   # nothing found: the page shows an error message instead of crashing


DATA_DIR = find_data_dir()
METRICS = DATA_DIR / "results" / "metrics" if DATA_DIR else None
HISTORIES = DATA_DIR / "results" / "histories" if DATA_DIR else None

# Training seeds: every model was trained 3 times with different random starts.
# We show the mean of the 3 runs, and the spread between them ("± across seeds").
# (This is different from the split seed, 42, which only decides which samples are train/val/test.)
SEEDS = [42, 43, 44]
MODELS = ["U-Net", "FNO", "Poseidon-T"]   # always shown in this order (oldest era first)

# Facts about each era, shown on the era cards.
ERAS = {
    "U-Net": {"era": "Era 2", "year": "2015", "kind": "Convolutional network",
              "idea": "Learns local patterns with small filters on a fixed pixel grid."},
    "FNO": {"era": "Era 4", "year": "2020", "kind": "Neural operator",
            "idea": "Learns in Fourier space, so the same weights also run directly on 128 × 128."},
    "Poseidon-T": {"era": "Era 5", "year": "2024", "kind": "Foundation model",
                   "idea": "Pretrained on many flow problems, then fine-tuned on ours."},
}

# One fixed colour per model, used on every chart (checked for colour-blind safety).
# Why fixed: the same model always has the same colour, so a reader never has to re-learn the key.
COLORS = {"U-Net": "#e76624", "FNO": "#338ced", "Poseidon-T": "#00a888"}
COLOR_SCALE = alt.Scale(domain=MODELS, range=[COLORS[m] for m in MODELS])

# Colours of the dark page.
PAGE = "#0d1117"
CARD = "#161b26"
LINE = "#262d3d"
TEXT = "#e8ecf3"
MUTED = "#8b95a8"


# ---------------------------------------------------------------------------
# 2. Read the files
# ---------------------------------------------------------------------------
# st.cache_data means each file is read only once, not on every click.
@st.cache_data
def load_tables(metrics_dir):
    metrics_dir = Path(metrics_dir)
    tables = {}

    # Headline table from notebook 08 (mean over 3 seeds).
    # One row per model + training grid + test grid, with the mean error, the SD across seeds,
    # the parameter count and the time per prediction.
    summary = pd.read_csv(metrics_dir / "three_model_comparison.csv")
    # "64x64" -> 64, so the grids can be used as numbers.
    summary["train_grid"] = summary["trained_on"].str.split("x").str[0].astype(int)
    summary["test_grid"] = summary["tested_on"].str.split("x").str[0].astype(int)
    tables["summary"] = summary

    # Error on 128 x 128 minus error on 64 x 64, for each model (close to 0 = keeps its accuracy).
    change = pd.read_csv(metrics_dir / "three_model_resolution_change.csv")
    change["train_grid"] = change["trained_on"].str.split("x").str[0].astype(int)
    tables["change"] = change

    # One row per model, seed and test grid.
    # U-Net/FNO (notebook 04) and Poseidon-T (notebook 07) are saved in separate files,
    # so we join them into one table here (pd.concat = stack the rows).
    baseline_seeds = pd.read_csv(metrics_dir / "real_per_seed.csv")
    baseline_seeds["train_resolution"] = 64  # U-Net and FNO were trained on 64x64
    poseidon_seeds = pd.read_csv(metrics_dir / "poseidon_training_grids" /
                                 "training_grid_comparison_three_seeds_per_seed.csv")
    tables["per_seed"] = pd.concat([baseline_seeds, poseidon_seeds], ignore_index=True)

    # One row per test case (200 cases x seeds x grids).
    # The split file is the same one notebook 00 saved, so every model is matched on the same cases.
    split = json.loads((metrics_dir / "split_seed42_train1000_val200_test200.json").read_text())
    baseline_cases = pd.read_csv(metrics_dir / "real_per_sample.csv")
    baseline_cases["train_resolution"] = 64
    # Turn the position in the test set into the dataset sample ID.
    baseline_cases["sample_id"] = [split["test"][i] for i in baseline_cases["sample"]]
    poseidon_cases = pd.read_csv(metrics_dir / "poseidon_dashboard" / "poseidon_per_sample.csv")
    tables["per_case"] = pd.concat([baseline_cases, poseidon_cases], ignore_index=True)

    tables["timing_runs"] = pd.read_csv(metrics_dir / "real_timing_runs.csv")   # repeated speed tests
    tables["test_ids"] = split["test"]   # the 200 test case IDs (0 to 199)
    return tables


# Which history file belongs to which model and training grid.
# A history file is the training log of one run: train and validation error for every epoch.
# These are the files notebook 00's save_history_csv writes.
HISTORY_RUNS = {
    ("U-Net", 64): "unet_base4_seed{seed}",
    ("FNO", 64): "fno_v1_repeat_more_modes_seed{seed}",
    ("Poseidon-T", 64): "poseidon_t_train64_seed{seed}",
    ("Poseidon-T", 128): "poseidon_t_seed{seed}",
}


@st.cache_data
def load_histories(histories_dir):
    histories_dir = Path(histories_dir)
    curves, runs = [], []
    for (model, grid), pattern in HISTORY_RUNS.items():
        for seed in SEEDS:
            stem = pattern.format(seed=seed)
            # Loss for each epoch.
            curve = pd.read_csv(histories_dir / f"{stem}.csv")
            curve["model"], curve["train_resolution"], curve["seed"] = model, grid, seed
            curves.append(curve)
            # Training time, device and size of the run.
            record = json.loads((histories_dir / f"{stem}.json").read_text())
            runs.append({
                "model": model,
                "train_resolution": grid,
                "seed": seed,
                "training_seconds": record["training_seconds"],
                "parameters": record.get("parameters"),
                "device": record.get("device"),
            })
    return pd.concat(curves, ignore_index=True), pd.DataFrame(runs)


def prediction_file(model, seed, test_grid, poseidon_train_grid):
    """Path of the saved example predictions for one model, seed and test grid."""
    if model == "Poseidon-T":
        name = f"poseidon_t_train{poseidon_train_grid}_seed{seed}_{test_grid}.npz"
        return METRICS / "poseidon_dashboard" / "predictions" / name
    return METRICS / "real_examples" / f"real_{model}_seed{seed}_{test_grid}.npz"


@st.cache_data
def load_prediction(path):
    # An .npz file is a zip of NumPy arrays (forcing, true vorticity, prediction for 4 cases).
    # allow_pickle=False: only plain number arrays are read, never Python code (safer).
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files}


# Interpolation experiment from notebook 08: one file per model and seed.
# Each file holds 4 error values for each of the 200 test cases:
#   direct_64         = model run on 64 x 64, scored on 64 x 64 (its training grid)
#   direct_128        = model given the 128 x 128 input directly, scored on 128 x 128
#   resized_128       = model run on 64 x 64, answer enlarged to 128 x 128, scored on 128 x 128
#   truth_resized_128 = the TRUE 64 x 64 field enlarged to 128 x 128 (the best any resize can do)
INTERPOLATION_COLUMNS = ["direct_64", "direct_128", "resized_128", "truth_resized_128"]


@st.cache_data
def load_interpolation(folder):
    """Errors per case and the saved example fields. Returns None if any of the 9 files is missing."""
    folder = Path(folder)
    paths = {(model, seed): folder / f"{model}_seed{seed}.npz" for model in MODELS for seed in SEEDS}
    # Why return None: an older data bundle has no interpolation files. The tab then shows a
    # message, and the other 8 tabs still work.
    if not all(path.is_file() for path in paths.values()):
        return None
    rows, examples = [], {}
    for (model, seed), path in paths.items():
        with np.load(path, allow_pickle=False) as data:
            part = pd.DataFrame({key: data[key].astype(np.float64) for key in INTERPOLATION_COLUMNS})
            part["sample_id"] = data["sample_id"].astype(int)
            part["model"], part["seed"] = model, seed
            rows.append(part)
            examples[model, seed] = {key: data[key] for key in
                                     ("example_id", "target", "prediction_direct", "prediction_resized")}
    return pd.concat(rows, ignore_index=True), examples


# ---------------------------------------------------------------------------
# 3. Look and feel
# ---------------------------------------------------------------------------
# All the styling of the page is in this one block of CSS.
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
    background: {PAGE};
    color: {TEXT};
    font-family: 'Inter', sans-serif;
}}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
h1, h2, h3, h4 {{ font-family: 'Inter', sans-serif; color: {TEXT}; letter-spacing: -0.02em; }}
p, li, label, .stMarkdown {{ color: {TEXT}; }}
[data-testid="stCaptionContainer"] {{ color: {MUTED}; }}

/* hero banner */
.hero {{
    position: relative; overflow: hidden;
    padding: 2.4rem 2.6rem; border-radius: 22px; margin-bottom: 1.6rem;
    background:
        radial-gradient(1200px 400px at 10% -20%, rgba(51,140,237,0.35), transparent 60%),
        radial-gradient(900px 400px at 95% 120%, rgba(0,168,136,0.30), transparent 60%),
        radial-gradient(700px 300px at 60% -40%, rgba(231,102,36,0.22), transparent 60%),
        {CARD};
    border: 1px solid {LINE};
}}
.hero .kicker {{ font-size: 0.78rem; font-weight: 700; letter-spacing: 0.16em;
                 text-transform: uppercase; color: #9db7ff; }}
.hero h1 {{ font-size: 2.7rem; font-weight: 800; margin: 0.35rem 0 0.6rem 0; line-height: 1.1; }}
.hero h1 span.grad {{
    background: linear-gradient(90deg, {COLORS['U-Net']}, {COLORS['FNO']} 50%, {COLORS['Poseidon-T']});
    -webkit-background-clip: text; background-clip: text; color: transparent;
}}
.hero p {{ color: #c2c9d6; font-size: 1.05rem; max-width: 820px; margin: 0 0 1.1rem 0; }}
.chip {{ display: inline-block; padding: 0.32rem 0.8rem; margin: 0 0.4rem 0.4rem 0;
         border-radius: 999px; font-size: 0.82rem; color: #d6dbe6;
         background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.10); }}

/* era cards */
.era-card {{
    background: {CARD}; border: 1px solid {LINE}; border-radius: 18px;
    padding: 1.3rem 1.4rem 1.2rem 1.4rem; height: 100%;
    border-top: 4px solid var(--accent);
    box-shadow: 0 10px 30px rgba(0,0,0,0.25);
}}
.era-card .top {{ display: flex; justify-content: space-between; align-items: center; }}
.era-card .era {{ font-size: 0.75rem; font-weight: 700; letter-spacing: 0.14em;
                  text-transform: uppercase; color: var(--accent); }}
.era-card .year {{ font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; color: {MUTED}; }}
.era-card .name {{ font-size: 1.55rem; font-weight: 800; margin: 0.35rem 0 0 0; }}
.era-card .kind {{ font-size: 0.85rem; color: {MUTED}; margin-bottom: 0.9rem; }}
.era-card .big {{ font-size: 2.6rem; font-weight: 800; line-height: 1; color: {TEXT}; }}
.era-card .unit {{ font-size: 0.8rem; color: {MUTED}; margin: 0.3rem 0 0.9rem 0; }}
.era-card .badge {{ display: inline-block; font-size: 0.72rem; font-weight: 700;
                    padding: 0.18rem 0.55rem; border-radius: 999px; margin-left: 0.4rem;
                    vertical-align: middle; background: var(--accent); color: #0d1117; }}
.era-card .stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.5rem;
                    border-top: 1px solid {LINE}; padding-top: 0.8rem; }}
.era-card .stat .v {{ font-weight: 700; font-size: 1.0rem; }}
.era-card .stat .k {{ font-size: 0.72rem; color: {MUTED}; }}
.era-card .idea {{ font-size: 0.86rem; color: #c2c9d6; margin-top: 0.9rem; }}

/* finding cards */
.finding {{
    background: linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.0)), {CARD};
    border: 1px solid {LINE}; border-radius: 16px; padding: 1.05rem 1.15rem; height: 100%;
}}
.finding .label {{ font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em;
                   text-transform: uppercase; color: {MUTED}; }}
.finding .head {{ font-size: 1.5rem; font-weight: 800; margin: 0.25rem 0; }}
.finding .body {{ font-size: 0.86rem; color: #c2c9d6; }}

/* section titles */
.section {{ margin: 2.2rem 0 0.8rem 0; }}
.section .t {{ font-size: 1.45rem; font-weight: 800; }}
.section .s {{ color: {MUTED}; font-size: 0.92rem; }}

/* scorecard table */
table.score {{ width: 100%; border-collapse: separate; border-spacing: 0;
               background: {CARD}; border: 1px solid {LINE}; border-radius: 16px; overflow: hidden; }}
table.score th {{ text-align: right; font-size: 0.74rem; font-weight: 700; letter-spacing: 0.06em;
                  text-transform: uppercase; color: {MUTED}; padding: 0.85rem 1rem;
                  border-bottom: 1px solid {LINE}; }}
table.score th:first-child, table.score td:first-child {{ text-align: left; }}
table.score td {{ text-align: right; padding: 0.85rem 1rem; border-bottom: 1px solid {LINE};
                  font-variant-numeric: tabular-nums; color: {TEXT}; }}
table.score tr:last-child td {{ border-bottom: none; }}
table.score td.best {{ background: rgba(0,168,136,0.14); font-weight: 700; }}
table.score td.best::after {{ content: " ★"; color: #36d6b0; }}
.dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%;
        margin-right: 0.55rem; vertical-align: middle; }}

/* tabs as pills */
.stTabs [data-baseweb="tab-list"] {{ gap: 0.4rem; border-bottom: none; flex-wrap: wrap; }}
.stTabs [data-baseweb="tab"] {{
    background: {CARD}; border: 1px solid {LINE}; border-radius: 999px;
    padding: 0.45rem 1rem; height: auto; color: #c2c9d6;
}}
.stTabs [aria-selected="true"] {{ background: #1f2a44; border-color: #3b5bdb; color: #ffffff; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* widgets and tables */
[data-testid="stExpander"] {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; }}
[data-baseweb="select"] > div {{ background: {CARD}; border-color: {LINE}; color: {TEXT}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 12px; }}
.footer {{ color: {MUTED}; font-size: 0.82rem; margin-top: 2.5rem; padding-top: 1rem;
           border-top: 1px solid {LINE}; }}
</style>
"""


def html(text):
    """Show a piece of our own HTML (cards, tables) on the page."""
    st.markdown(text, unsafe_allow_html=True)


def section(title, subtitle=""):
    html(f'<div class="section"><div class="t">{title}</div><div class="s">{subtitle}</div></div>')


def show(chart, height=360):
    """Give every Altair chart the same dark style, then draw it."""
    chart = chart.properties(height=height, background="transparent").configure_view(
        strokeWidth=0
    ).configure_axis(
        labelColor=MUTED, titleColor=MUTED, gridColor=LINE, domainColor=LINE, tickColor=LINE,
        labelFont="Inter", titleFont="Inter", labelFontSize=12, titleFontSize=12, titleFontWeight=500,
    ).configure_legend(
        labelColor=TEXT, titleColor=MUTED, labelFont="Inter", titleFont="Inter", labelFontSize=12,
        orient="top", direction="horizontal", symbolSize=140,
    ).configure_title(color=TEXT, font="Inter", fontSize=14, anchor="start")
    st.altair_chart(chart, width="stretch", theme=None)


def label(model, train_grid):
    """Name shown on charts, e.g. 'Poseidon-T (fine-tuned 128)'."""
    if model == "Poseidon-T" and train_grid == 128:
        return "Poseidon-T (fine-tuned 128)"
    return model


def value_labels(data, column, fmt=".1f"):
    """Number above each model's bar."""
    return alt.Chart(data).mark_text(dy=-12, fontSize=13, fontWeight=600, color=TEXT).encode(
        x=alt.X("model:N", sort=MODELS), y=f"{column}:Q",
        text=alt.Text(f"{column}:Q", format=fmt))


def model_bars(data, column, y_title, tooltip):
    """Rounded bars, one per model, in the model's colour."""
    return alt.Chart(data).mark_bar(size=64, cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("model:N", sort=MODELS, title=None,
                axis=alt.Axis(labelAngle=0, labelFontSize=13, labelColor=TEXT, ticks=False)),
        y=alt.Y(f"{column}:Q", title=y_title),
        color=alt.Color("model:N", scale=COLOR_SCALE, legend=None),
        tooltip=tooltip)


# ---------------------------------------------------------------------------
# 4. The page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Three eras of neural PDE solvers", page_icon="🌀", layout="wide")
html(CSS)

if DATA_DIR is None:
    st.error("Result files not found. Put the dashboard data in app/data or in "
             "Documents/Group15_dashboard_data, or set DASHBOARD_DATA_DIR.")
    st.stop()

tables = load_tables(str(METRICS))
curves, runs = load_histories(str(HISTORIES))
summary, per_seed, per_case = tables["summary"], tables["per_seed"], tables["per_case"]
# "main" = the fair three-way comparison: every model trained (or fine-tuned) on 64 x 64.
# The extra Poseidon-T run fine-tuned on 128 x 128 is shown only in the Poseidon grids tab.
main_summary = summary[summary["train_grid"] == 64]
main_seeds = per_seed[per_seed["train_resolution"] == 64]

# --- Hero -------------------------------------------------------------------
html(f"""
<div class="hero">
  <div class="kicker">CM4604 · Group 15 · Navier–Stokes benchmark</div>
  <h1>Three eras of learning fluid flow:<br><span class="grad">U-Net → FNO → Poseidon</span></h1>
  <p>Each model learns the same task: given the forcing of a 2D Navier–Stokes flow, predict the
     vorticity at T = 5. All three see the same data and are tested on the same 200 held-out cases,
     on the grid they trained on (64 × 64) and on a finer grid they never saw (128 × 128).</p>
  <span class="chip">1,000 train · 200 val · 200 test</span>
  <span class="chip">Split seed 42</span>
  <span class="chip">3 training seeds: 42 · 43 · 44</span>
  <span class="chip">20 epochs</span>
  <span class="chip">NVIDIA RTX 4060 Laptop GPU</span>
</div>
""")

# --- Test-grid switch -------------------------------------------------------
# 64 x 64 = the grid the models trained on. 128 x 128 = a finer grid they never saw.
# Changing this re-runs the script, and every card, table and chart (except the resize tab)
# then shows results for the chosen test grid.
left, right = st.columns([1.2, 3])
with left:
    test_grid = st.segmented_control("Test grid", [64, 128], default=64,
                                     format_func=lambda g: f"{g} × {g}") or 64
with right:
    html(f'<div style="color:{MUTED}; font-size:0.9rem; padding-top:1.9rem;">'
         'All three models trained (or fine-tuned) on <b style="color:#e8ecf3">64 × 64</b>. '
         'Switch to <b style="color:#e8ecf3">128 × 128</b> to see how they cope with a finer grid '
         'they never trained on.</div>')

# --- Era cards --------------------------------------------------------------
# "now" = one row per model for the test grid chosen above.
now = main_summary[main_summary["test_grid"] == test_grid].set_index("model")
best_model = now["rel_l2_mean"].idxmin()   # lowest error gets the "Lowest error" badge
# Mean training time of the 3 seeds, in minutes (for Poseidon-T: fine-tuning only, not pretraining).
train_minutes = runs[runs["train_resolution"] == 64].groupby("model")["training_seconds"].mean() / 60

cards = st.columns(3, gap="medium")
for column, model in zip(cards, MODELS):
    row, era = now.loc[model], ERAS[model]
    badge = '<span class="badge">Lowest error</span>' if model == best_model else ""
    with column:
        html(f"""
        <div class="era-card" style="--accent:{COLORS[model]}">
          <div class="top"><span class="era">{era['era']}</span><span class="year">{era['year']}</span></div>
          <div class="name">{model}</div>
          <div class="kind">{era['kind']}</div>
          <div class="big">{row['rel_l2_mean']:.4f}{badge}</div>
          <div class="unit">relative L2 error on {test_grid} × {test_grid} · ± {row['std_across_seeds']:.4f} across seeds</div>
          <div class="stats">
            <div class="stat"><div class="v">{int(row['parameters']):,}</div><div class="k">parameters</div></div>
            <div class="stat"><div class="v">{row['inference_ms_per_sample']:.1f} ms</div><div class="k">per prediction</div></div>
            <div class="stat"><div class="v">{train_minutes[model]:.1f} min</div><div class="k">{'fine-tuning' if model == 'Poseidon-T' else 'training'}</div></div>
          </div>
          <div class="idea">{era['idea']}</div>
        </div>""")

# --- Key findings -----------------------------------------------------------
section("Key findings", "Worked out from the saved results, mean of three training seeds.")
at64 = main_summary[main_summary["test_grid"] == 64].set_index("model")["rel_l2_mean"]
at128 = main_summary[main_summary["test_grid"] == 128].set_index("model")["rel_l2_mean"]
change = tables["change"]
change_main = change[change["train_grid"] == 64].set_index("model")["change_128_minus_64"]
params = main_summary.drop_duplicates("model").set_index("model")["parameters"]
ms = now["inference_ms_per_sample"]

# Each finding = (small label, big headline, explanation, colour of the left border).
# All numbers are calculated from the files, not typed in, so they always match the results.
findings = [
    # 1. Accuracy: Poseidon-T has the lowest error on the training grid.
    ("Most accurate on its own grid", f"{at64['FNO'] / at64['Poseidon-T']:.1f}× lower error",
     f"Poseidon-T reaches {at64['Poseidon-T']:.3f} on 64 × 64, against {at64['FNO']:.3f} for the FNO "
     f"and {at64['U-Net']:.3f} for the U-Net.", COLORS["Poseidon-T"]),
    # 2. Grid transfer: all three models can RUN on 128 x 128, but only the FNO keeps its error.
    # Why the FNO can: its layers work on Fourier modes (wave patterns), which mean the same thing
    # on any grid. The U-Net's small filters cover fewer physical units on a finer grid.
    ("Only FNO keeps its accuracy on 128", "FNO: nearly unchanged",
     f"Run directly on the finer grid, the U-Net error rises by {change_main['U-Net']:+.3f} and "
     f"Poseidon-T's by {change_main['Poseidon-T']:+.3f}. The FNO stays at {at128['FNO']:.3f} "
     f"(change {change_main['FNO']:.1e}).",
     COLORS["FNO"]),
    # 3. Cost: Poseidon-T is far bigger and slower than the FNO.
    ("The price of a foundation model", f"{params['Poseidon-T'] / params['FNO']:.0f}× the size",
     f"Poseidon-T has {params['Poseidon-T'] / 1e6:.1f} M parameters and needs "
     f"{ms['Poseidon-T'] / ms['FNO']:.0f}× the FNO's time per prediction.", COLORS["U-Net"]),
    # 4. Fix for Poseidon-T: fine-tune it on 128 x 128 instead, and it is accurate on both grids.
    ("Fine-tune on the target grid", "0.057 on 128 × 128",
     "Fine-tuned on 128 × 128 instead, Poseidon-T is accurate on both grids "
     "(see the Poseidon grids tab).", "#9887ef"),
]
for column, (label_text, head, body, color) in zip(st.columns(4, gap="small"), findings):
    with column:
        html(f'<div class="finding" style="border-left:4px solid {color}">'
             f'<div class="label">{label_text}</div><div class="head">{head}</div>'
             f'<div class="body">{body}</div></div>')

# --- Scorecard --------------------------------------------------------------
# One row per model, one column per measure. Lower is better everywhere, so the best
# value in each column is simply the smallest (for "Change" it is the one closest to 0).
section("Scorecard", "Lower is better in every column. ★ marks the best model for each measure.")
score = pd.DataFrame({
    "Error 64 × 64": at64,
    "Error 128 × 128": at128,
    "Change 64 → 128": change_main,
    "ms / prediction": main_summary[main_summary["test_grid"] == test_grid].set_index("model")["inference_ms_per_sample"],
    "Training (min)": train_minutes,
    "Parameters": params,
}).loc[MODELS]
formats = {"Error 64 × 64": "{:.4f}", "Error 128 × 128": "{:.4f}", "Change 64 → 128": "{:+.3f}",
           "ms / prediction": "{:.1f}", "Training (min)": "{:.1f}", "Parameters": "{:,.0f}"}
rows_html = ""
for model in MODELS:
    cells = f'<td><span class="dot" style="background:{COLORS[model]}"></span>{model}</td>'
    for name, fmt in formats.items():
        # For the change, the best is the value closest to zero.
        values = score[name].abs() if name.startswith("Change") else score[name]
        best = " class='best'" if values[model] == values.min() else ""
        value = score.loc[model, name]
        text = fmt.format(value)
        if text in ("-0.000", "+0.000"):
            text = "0.000"  # the FNO change is about 0.000002
        cells += f"<td{best}>{text}</td>"
    rows_html += f"<tr>{cells}</tr>"
header = "".join(f"<th>{name}</th>" for name in ["Model"] + list(formats))
html(f'<table class="score"><tr>{header}</tr>{rows_html}</table>')

# --- Detailed tabs ----------------------------------------------------------
section("Explore the results", "Every chart follows the test-grid switch at the top. Hover for exact values.")
tabs = st.tabs(["📊 Accuracy", "🔍 64 → 128 transfer", "🎯 Every test case", "📈 Training",
                "⚡ Cost", "🌀 Predictions", "🧪 Poseidon grids", "↔️ Resize vs direct", "ℹ️ Data"])

# Accuracy ---------------------------------------------------------------
# Bar = mean error of the 3 training runs. Line = ± one standard deviation across the runs.
# White dots = each run, so you can see how much the result changes with the seed.
with tabs[0]:
    data = now.reset_index()
    data["low"] = data["rel_l2_mean"] - data["std_across_seeds"]
    data["high"] = data["rel_l2_mean"] + data["std_across_seeds"]
    seeds_now = main_seeds[main_seeds["resolution"] == test_grid]
    bars = model_bars(data, "rel_l2_mean", "Relative L2 error (lower is better)",
                      [alt.Tooltip("model:N", title="Model"),
                       alt.Tooltip("rel_l2_mean:Q", title="Mean error", format=".4f"),
                       alt.Tooltip("std_across_seeds:Q", title="SD across seeds", format=".4f")])
    whiskers = alt.Chart(data).mark_rule(strokeWidth=2, color=TEXT).encode(
        x=alt.X("model:N", sort=MODELS), y="low:Q", y2="high:Q")
    dots = alt.Chart(seeds_now).mark_circle(size=110, color="#ffffff", opacity=1,
                                            stroke=PAGE, strokeWidth=2).encode(
        x=alt.X("model:N", sort=MODELS), y="rel_l2_mean:Q",
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("seed:N", title="Seed"),
                 alt.Tooltip("rel_l2_mean:Q", title="Error", format=".4f")])
    # The mean is written to the right of each bar, so it never hits the whisker.
    numbers = alt.Chart(data).mark_text(align="left", dx=40, fontSize=15, fontWeight=700, color=TEXT).encode(
        x=alt.X("model:N", sort=MODELS), y="rel_l2_mean:Q", text=alt.Text("rel_l2_mean:Q", format=".3f"))
    show(bars + whiskers + dots + numbers, 400)
    st.caption("Bar = mean of three training runs · line = ± one SD across runs · white dots = each run.")

# Transfer ---------------------------------------------------------------
# A slope chart: one line per model from its 64 x 64 error to its 128 x 128 error.
# Flat line = the model keeps its accuracy on the finer grid (only the FNO).
with tabs[1]:
    slope = main_summary.copy()
    slope["grid"] = slope["test_grid"].map({64: "64 × 64 (trained)", 128: "128 × 128 (unseen)"})
    order = ["64 × 64 (trained)", "128 × 128 (unseen)"]
    lines = alt.Chart(slope).mark_line(strokeWidth=3, point=alt.OverlayMarkDef(size=160, filled=True)).encode(
        x=alt.X("grid:N", sort=order, title=None,
                axis=alt.Axis(labelAngle=0, labelFontSize=13, labelColor=TEXT), scale=alt.Scale(padding=0.35)),
        y=alt.Y("rel_l2_mean:Q", title="Relative L2 error (lower is better)"),
        color=alt.Color("model:N", scale=COLOR_SCALE, legend=None),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("grid:N", title="Test grid"),
                 alt.Tooltip("rel_l2_mean:Q", title="Mean error", format=".4f")])
    ends = slope[slope["test_grid"] == 128].copy()
    # U-Net and Poseidon-T end close together: move their names apart a little.
    ends["label_y"] = ends["rel_l2_mean"] + ends["model"].map({"U-Net": 0.018, "FNO": 0, "Poseidon-T": -0.018})
    ends["text"] = [f"{m}  {v:.3f}" for m, v in zip(ends["model"], ends["rel_l2_mean"])]
    names = alt.Chart(ends).mark_text(align="left", dx=14, fontSize=13, fontWeight=700).encode(
        x=alt.X("grid:N", sort=order), y="label_y:Q", text="text:N",
        color=alt.Color("model:N", scale=COLOR_SCALE, legend=None))
    starts = slope[slope["test_grid"] == 64].copy()
    starts["text"] = [f"{v:.3f}" for v in starts["rel_l2_mean"]]
    start_labels = alt.Chart(starts).mark_text(align="right", dx=-14, fontSize=12, color=MUTED).encode(
        x=alt.X("grid:N", sort=order), y="rel_l2_mean:Q", text="text:N")
    show(lines + names + start_labels, 420)
    st.caption("Each model is trained on 64 × 64 and run directly on 128 × 128 without retraining. "
               "All three run on the finer grid, but only the FNO keeps its accuracy (flat line). "
               "We tested only these two grid sizes.")
    st.caption("Poseidon-T was pretrained on 128 × 128 data and always works at 128 × 128 inside: "
               "a 64 × 64 input is first Fourier-resampled up to 128 × 128 (notebook 07).")

# Every test case ------------------------------------------------------------
# The mean can hide things, so this tab shows all 200 test cases.
# Box plot: the box holds the middle half of the cases, the white line is the median,
# and the dots are unusual cases. The table lists the 10 hardest cases for a chosen model.
with tabs[2]:
    choice = st.radio("Which runs", ["Mean of the 3 seeds", "Seed 42", "Seed 43", "Seed 44"],
                      horizontal=True)
    cases = per_case[(per_case["train_resolution"] == 64) & (per_case["resolution"] == test_grid)]
    if choice.startswith("Mean"):
        cases = cases.groupby(["model", "sample_id"], as_index=False)["rel_l2"].mean()
    else:
        cases = cases[cases["seed"] == int(choice.split()[-1])]

    left, right = st.columns([3, 2], gap="large")
    with left:
        box = alt.Chart(cases).mark_boxplot(size=70, extent=1.5,
                                            median={"color": "#ffffff", "strokeWidth": 2},
                                            rule={"color": MUTED}, outliers={"size": 30}).encode(
            x=alt.X("model:N", sort=MODELS, title=None,
                    axis=alt.Axis(labelAngle=0, labelFontSize=13, labelColor=TEXT)),
            y=alt.Y("rel_l2:Q", title="Relative L2 error per case (lower is better)"),
            color=alt.Color("model:N", scale=COLOR_SCALE, legend=None))
        show(box, 400)
        st.caption(f"Each box holds the 200 test cases on {test_grid} × {test_grid}. "
                   "White line = median; dots = unusual cases.")
    with right:
        wide = cases.pivot_table(index="sample_id", columns="model", values="rel_l2").reset_index()
        wide = wide[["sample_id"] + MODELS]
        sort_by = st.selectbox("Hardest cases for", MODELS)
        st.dataframe(wide.sort_values(sort_by, ascending=False).head(10), hide_index=True,
                     width="stretch", height=380,
                     column_config={"sample_id": st.column_config.NumberColumn("Case ID", format="%d"),
                                    **{m: st.column_config.ProgressColumn(m, format="%.3f", min_value=0,
                                                                          max_value=float(wide[MODELS].max().max()))
                                       for m in MODELS}})

# Training -------------------------------------------------------------------
# Learning curves: error after each of the 20 epochs.
# Log scale on the y-axis, because errors fall quickly at first and slowly later.
# If validation error stays close to training error, the model is not overfitting.
with tabs[3]:
    column_name = st.radio("Curve", ["val_rel_l2", "train_rel_l2"], horizontal=True,
                           format_func=lambda c: "Validation error" if c.startswith("val") else "Training error")
    main_curves = curves[curves["train_resolution"] == 64]
    mean_curves = main_curves.groupby(["model", "epoch"], as_index=False)[column_name].mean()
    y = alt.Y(f"{column_name}:Q", title="Relative L2 error (log scale)", scale=alt.Scale(type="log"))
    x = alt.X("epoch:Q", title="Epoch", scale=alt.Scale(domain=[1, 20]), axis=alt.Axis(format="d", tickCount=20))
    thin = alt.Chart(main_curves).mark_line(strokeWidth=1, opacity=0.3).encode(
        x=x, y=y, color=alt.Color("model:N", scale=COLOR_SCALE, legend=alt.Legend(title=None)), detail="seed:N")
    thick = alt.Chart(mean_curves).mark_line(strokeWidth=3).encode(
        x=x, y=y, color=alt.Color("model:N", scale=COLOR_SCALE, legend=alt.Legend(title=None)),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("epoch:Q", title="Epoch"),
                 alt.Tooltip(f"{column_name}:Q", title="Mean of 3 seeds", format=".4f")])
    show(thin + thick, 420)
    st.caption("Thick line = mean of the three runs; thin lines = each run. Poseidon-T starts from "
               "pretrained weights and uses a 10× smaller learning rate (1e-4).")

# Cost -----------------------------------------------------------------------
# Accuracy is not everything: this tab shows training time, time per prediction and model size.
# Time per prediction was measured with batch size 1 on the same GPU for every model.
with tabs[4]:
    time_table = runs[runs["train_resolution"] == 64].groupby("model", as_index=False).agg(
        minutes=("training_seconds", lambda s: s.mean() / 60))
    left, right = st.columns(2, gap="large")
    with left:
        html('<div class="section" style="margin-top:0.5rem"><div class="t" style="font-size:1.1rem">'
             'Training time per run</div><div class="s">Minutes, mean of 3 seeds. Poseidon-T: '
             'fine-tuning only, pretraining not included.</div></div>')
        bars = model_bars(time_table, "minutes", "Minutes",
                          [alt.Tooltip("model:N", title="Model"),
                           alt.Tooltip("minutes:Q", title="Minutes", format=".2f")])
        show(bars + value_labels(time_table, "minutes"), 320)
    with right:
        html(f'<div class="section" style="margin-top:0.5rem"><div class="t" style="font-size:1.1rem">'
             f'Time per prediction</div><div class="s">Milliseconds on {test_grid} × {test_grid}, '
             f'batch size 1.</div></div>')
        data = now.reset_index()
        bars = model_bars(data, "inference_ms_per_sample", "ms",
                          [alt.Tooltip("model:N", title="Model"),
                           alt.Tooltip("inference_ms_per_sample:Q", title="ms", format=".2f")])
        show(bars + value_labels(data, "inference_ms_per_sample"), 320)

    html('<div class="section"><div class="t" style="font-size:1.1rem">Size against accuracy</div>'
         f'<div class="s">Bubble area grows with time per prediction · {test_grid} × {test_grid} test grid.</div></div>')
    data = now.reset_index()
    bubbles = alt.Chart(data).mark_circle(opacity=0.9, stroke=PAGE, strokeWidth=2).encode(
        x=alt.X("parameters:Q", title="Trainable parameters (log scale)",
                scale=alt.Scale(type="log", domain=[5e4, 1e8])),
        y=alt.Y("rel_l2_mean:Q", title="Relative L2 error (lower is better)", scale=alt.Scale(zero=True)),
        size=alt.Size("inference_ms_per_sample:Q", scale=alt.Scale(range=[300, 2400]), legend=None),
        color=alt.Color("model:N", scale=COLOR_SCALE, legend=None),
        tooltip=[alt.Tooltip("model:N", title="Model"),
                 alt.Tooltip("parameters:Q", title="Parameters", format=","),
                 alt.Tooltip("rel_l2_mean:Q", title="Mean error", format=".4f"),
                 alt.Tooltip("inference_ms_per_sample:Q", title="ms / prediction", format=".1f")])
    data["dy"] = data["model"].map({"U-Net": 0.012, "FNO": -0.012, "Poseidon-T": 0})
    data["label_y"] = data["rel_l2_mean"] + data["dy"]
    names = alt.Chart(data).mark_text(align="left", dx=26, fontSize=13, fontWeight=700).encode(
        x=alt.X("parameters:Q", scale=alt.Scale(type="log", domain=[5e4, 1e8])), y="label_y:Q",
        text="model:N", color=alt.Color("model:N", scale=COLOR_SCALE, legend=None))
    show(bubbles + names, 360)

    with st.expander("Repeated timing runs for U-Net and FNO (notebook 04)"):
        st.dataframe(tables["timing_runs"], hide_index=True, width="stretch")

# Predictions ----------------------------------------------------------------
# Pictures of real predictions: forcing (input), true vorticity, prediction and the error map,
# for one of the 4 test cases that were saved with full fields.
with tabs[5]:
    c1, c2, c3 = st.columns(3)
    seed = c1.selectbox("Training seed", SEEDS, index=0)
    case_ids = tables["test_ids"][:4]  # the 4 saved example cases
    case_id = c2.selectbox("Test case", case_ids, format_func=lambda i: f"Case {i}")
    poseidon_grid = c3.radio("Poseidon-T fine-tuned on", [64, 128], horizontal=True,
                             format_func=lambda g: f"{g} × {g}")
    index = case_ids.index(case_id)

    fields = {}
    for model in MODELS:
        data = load_prediction(str(prediction_file(model, seed, test_grid, poseidon_grid)))
        fields[model] = {key: data[key][index, 0] for key in ("forcing", "target", "prediction")}

    # Same colour limits for the truth and all predictions, and for all error maps.
    # Why: if each picture had its own scale, a bad prediction could look as good as a good one.
    # RdBu_r = red for positive vorticity (one spin direction), blue for negative, white for 0.
    limit = max(np.abs(fields["U-Net"]["target"]).max(),
                *(np.abs(f["prediction"]).max() for f in fields.values()))
    error_limit = max(np.abs(f["prediction"] - f["target"]).max() for f in fields.values())
    error_map = LinearSegmentedColormap.from_list("error", [CARD, "#9887ef", "#f2eaff"])

    plt.rcParams.update({"text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.size": 10})
    figure, axes = plt.subplots(3, 4, figsize=(13, 9.4), facecolor=PAGE)
    for row, model in enumerate(MODELS):
        f = fields[model]
        panels = [(f["forcing"], "Forcing (input)", "RdBu_r", -np.abs(f["forcing"]).max(), np.abs(f["forcing"]).max()),
                  (f["target"], "True vorticity", "RdBu_r", -limit, limit),
                  (f["prediction"], "Prediction", "RdBu_r", -limit, limit),
                  (np.abs(f["prediction"] - f["target"]), "|Prediction − truth|", error_map, 0, error_limit)]
        for col, (image, title, cmap, low, top) in enumerate(panels):
            axis = axes[row, col]
            shown = axis.imshow(image, cmap=cmap, vmin=low, vmax=top, origin="lower")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color(LINE)
            if row == 0:
                axis.set_title(title, fontsize=12, color=TEXT, pad=10)
            if col == 0:
                axis.set_ylabel(label(model, poseidon_grid if model == "Poseidon-T" else 64),
                                fontsize=12, color=COLORS[model], fontweight="bold")
            bar = figure.colorbar(shown, ax=axis, fraction=0.046, pad=0.03)
            bar.outline.set_edgecolor(LINE)
            bar.ax.tick_params(colors=MUTED, labelsize=8)
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)

    case_errors = per_case[(per_case["resolution"] == test_grid) & (per_case["seed"] == seed) &
                           (per_case["sample_id"] == case_id) &
                           (((per_case["model"] != "Poseidon-T") & (per_case["train_resolution"] == 64)) |
                            (per_case["train_resolution"] == poseidon_grid))]
    chips = "".join(f'<span class="chip"><span class="dot" style="background:{COLORS[r.model]}"></span>'
                    f'{r.model}: {r.rel_l2:.4f}</span>' for r in case_errors.itertuples())
    html(f'<div style="margin-top:0.6rem">Error on this case: {chips}</div>')

# Poseidon grids -------------------------------------------------------------
# Poseidon-T was fine-tuned twice: once on 64 x 64 (the fair comparison) and once on 128 x 128.
# This tab compares the two. Fine-tuned on 128 x 128, it is accurate on both test grids.
with tabs[6]:
    poseidon = summary[summary["model"] == "Poseidon-T"].copy()
    poseidon["Fine-tuned on"] = poseidon["trained_on"].str.replace("x", " × ")
    poseidon["Test grid"] = poseidon["tested_on"].str.replace("x", " × ")
    order = ["64 × 64", "128 × 128"]
    bars = alt.Chart(poseidon).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("Test grid:N", sort=order, title="Test grid",
                axis=alt.Axis(labelAngle=0, labelFontSize=13, labelColor=TEXT)),
        xOffset=alt.XOffset("Fine-tuned on:N", sort=order),
        y=alt.Y("rel_l2_mean:Q", title="Relative L2 error (lower is better)"),
        color=alt.Color("Fine-tuned on:N", sort=order, scale=alt.Scale(range=["#00a888", "#9887ef"]),
                        legend=alt.Legend(title="Fine-tuned on")),
        tooltip=[alt.Tooltip("Fine-tuned on:N"), alt.Tooltip("Test grid:N"),
                 alt.Tooltip("rel_l2_mean:Q", title="Mean error", format=".4f"),
                 alt.Tooltip("std_across_seeds:Q", title="SD across seeds", format=".4f")])
    numbers = alt.Chart(poseidon).mark_text(dy=-12, fontSize=13, fontWeight=700, color=TEXT).encode(
        x=alt.X("Test grid:N", sort=order), xOffset=alt.XOffset("Fine-tuned on:N", sort=order),
        y="rel_l2_mean:Q", text=alt.Text("rel_l2_mean:Q", format=".3f"))
    show(bars + numbers, 400)
    left, right = st.columns(2, gap="medium")
    left.markdown("**Fine-tuned on 128 × 128:** accurate on both grids "
                  "(0.054 on 64, 0.057 on 128).")
    right.markdown("**Fine-tuned on 64 × 64:** the error jumps on the 128 grid. Notebook 07 (seed 42) "
                   "finds 98.5% of that squared error lies in frequencies the 64 grid cannot show; "
                   "filtering them out brings the error from 0.509 down to 0.058.")

# Resize vs direct (interpolation experiment, notebook 08) --------------------
# Question: to get a 128 x 128 answer from a model trained on 64 x 64, is it better to
#   (a) give it the 128 x 128 input directly, or
#   (b) let it predict on 64 x 64 and then enlarge the answer (periodic bilinear interpolation)?
# Answer from the data: (b) is much better for U-Net and Poseidon-T; for the FNO both are about the same.
# "Periodic" because the flow wraps around at the edges (the domain repeats like a tile).
with tabs[7]:
    interpolation = load_interpolation(str(METRICS / "interpolation"))
    if interpolation is None:
        st.info("The interpolation results are missing. Copy the `interpolation` folder from the latest "
                f"dashboard ZIP into `{METRICS}`. It needs 9 files: "
                + ", ".join(f"`{m}_seed{s}.npz`" for m in MODELS for s in SEEDS) + ".")
    else:
        cases, examples = interpolation
        cases["change"] = cases["resized_128"] - cases["direct_128"]
        st.markdown("Each model was trained on **64 × 64**. There are two ways to get a **128 × 128** answer: "
                    "**direct** = give the model the 128 × 128 input, or **resize** = predict on 64 × 64 and "
                    "enlarge the answer to 128 × 128 (periodic bilinear interpolation). "
                    "Both are scored against the same true 128 × 128 vorticity.")

        # Mean and SD over the three seed means, like notebook 08.
        # Step 1: average the 200 cases for each seed. Step 2: mean and SD of those 3 numbers.
        seed_means = cases.groupby(["model", "seed"], as_index=False)[INTERPOLATION_COLUMNS + ["change"]].mean()
        stats = seed_means.groupby("model")[INTERPOLATION_COLUMNS + ["change"]].agg(["mean", "std"]).loc[MODELS]
        # A case counts as "resize wins" when resizing lowers its error averaged over the three seeds.
        wins = (cases.groupby(["model", "sample_id"])["change"].mean() < 0).groupby("model").sum()
        case_count = cases["sample_id"].nunique()
        truth_floor = cases["truth_resized_128"].mean()

        # Bar chart: two paths for each model.
        paths = {"direct_128": "Direct 128 × 128", "resized_128": "Resize 64 → 128"}
        path_order = list(paths.values())
        bars_data = pd.DataFrame([{"model": m, "path": paths[k], "mean": stats.loc[m, (k, "mean")],
                                   "sd": stats.loc[m, (k, "std")]} for m in MODELS for k in paths])
        bars_data["low"] = bars_data["mean"] - bars_data["sd"]
        bars_data["high"] = bars_data["mean"] + bars_data["sd"]
        # minExtent leaves room on the left so "Poseidon-T" is not cut off.
        y = alt.Y("model:N", sort=MODELS, title=None,
                  axis=alt.Axis(labelFontSize=13, labelColor=TEXT, ticks=False, minExtent=95, labelPadding=8))
        y_offset = alt.YOffset("path:N", sort=path_order)
        bars = alt.Chart(bars_data).mark_bar(height=22, cornerRadiusTopRight=5, cornerRadiusBottomRight=5).encode(
            y=y, yOffset=y_offset,
            x=alt.X("mean:Q", title="Relative L2 error on 128 × 128 (lower is better)"),
            color=alt.Color("path:N", sort=path_order, scale=alt.Scale(range=["#7d8799", "#9887ef"]),
                            legend=alt.Legend(title=None)),
            tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("path:N", title="Path"),
                     alt.Tooltip("mean:Q", title="Mean error", format=".6f"),
                     alt.Tooltip("sd:Q", title="SD across seeds", format=".6f")])
        whiskers = alt.Chart(bars_data).mark_rule(strokeWidth=1.5, color=TEXT).encode(
            y=y, yOffset=y_offset, x="low:Q", x2="high:Q")
        numbers = alt.Chart(bars_data).mark_text(align="left", dx=8, fontSize=12, fontWeight=600, color=TEXT).encode(
            y=y, yOffset=y_offset, x="high:Q", text=alt.Text("mean:Q", format=".4f"))
        floor = alt.Chart(pd.DataFrame({"x": [truth_floor]})).mark_rule(strokeDash=[5, 4], color=MUTED).encode(
            x="x:Q", tooltip=[alt.Tooltip("x:Q", title="Resizing the true 64 × 64 field", format=".4f")])
        show(bars + whiskers + numbers + floor, 340)
        st.caption(f"Bars = mean of three training runs · line = ± one SD across runs · dashed line = "
                   f"error from resizing the true 64 × 64 vorticity ({truth_floor:.4f}), the best any "
                   "resize can do. This tab does not follow the test-grid switch.")

        # Table with the exact numbers.
        rows_html = ""
        for model in MODELS:
            direct, resized = stats.loc[model, ("direct_128", "mean")], stats.loc[model, ("resized_128", "mean")]
            best = "direct" if direct < resized else "resized"
            cells = f'<td><span class="dot" style="background:{COLORS[model]}"></span>{model}</td>'
            cells += f'<td>{stats.loc[model, ("direct_64", "mean")]:.6f}</td>'
            cells += f'<td{" class=best" if best == "direct" else ""}>{direct:.6f}</td>'
            cells += f'<td{" class=best" if best == "resized" else ""}>{resized:.6f}</td>'
            cells += f'<td>{stats.loc[model, ("change", "mean")]:+.6f}</td>'
            cells += f"<td>{wins[model]} / {case_count}</td>"
            rows_html += f"<tr>{cells}</tr>"
        header = "".join(f"<th>{name}</th>" for name in
                         ["Model", "Direct 64", "Direct 128", "Resize 64 → 128", "Resize − direct", "Resize wins"])
        html(f'<table class="score"><tr>{header}</tr>{rows_html}</table>')
        st.caption("★ = the better of the two 128 × 128 paths for that model. "
                   "Resize wins = cases where resizing gives a lower error (each case averaged over the three seeds). "
                   "Six decimals show the very small FNO difference.")

        # Change for every case.
        html('<div class="section"><div class="t" style="font-size:1.1rem">Change for every test case</div>'
             '<div class="s">Resize − direct for each case, averaged over three seeds and sorted. '
             'Below the dashed zero line, resizing is better. Each model has its own vertical scale.</div></div>')
        per_case_change = cases.groupby(["model", "sample_id"], as_index=False)["change"].mean()
        per_case_change["rank"] = per_case_change.groupby("model")["change"].rank(method="first")
        columns = st.columns(3, gap="medium")
        for column, model in zip(columns, MODELS):
            data = per_case_change[per_case_change["model"] == model]
            dots = alt.Chart(data).mark_circle(size=28, color=COLORS[model], opacity=0.9).encode(
                x=alt.X("rank:Q", title="Cases, sorted", scale=alt.Scale(domain=[0, case_count + 1])),
                y=alt.Y("change:Q", title="Resize − direct", axis=alt.Axis(format=".2~g")),
                tooltip=[alt.Tooltip("sample_id:Q", title="Case ID"),
                         alt.Tooltip("change:Q", title="Resize − direct", format=".6f")])
            zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[5, 4], color=MUTED).encode(y="y:Q")
            with column:
                html(f'<div style="font-weight:700;color:{COLORS[model]}">{model} · resize wins '
                     f'{wins[model]} of {case_count}</div>')
                show(dots + zero, 260)

        # Example fields.
        html('<div class="section"><div class="t" style="font-size:1.1rem">See it on one case</div>'
             '<div class="s">Same colour limits in every row.</div></div>')
        c1, c2 = st.columns(2)
        example_seed = c1.selectbox("Training seed", SEEDS, key="interp_seed")
        example_ids = examples[MODELS[0], example_seed]["example_id"].tolist()
        example_id = c2.selectbox("Test case", example_ids, format_func=lambda i: f"Case {i}", key="interp_case")
        rows = []
        for model in MODELS:
            saved = examples[model, example_seed]
            index = saved["example_id"].tolist().index(example_id)
            target, direct, resized = (saved[key][index, 0] for key in
                                       ("target", "prediction_direct", "prediction_resized"))
            rows.append([target, direct, resized, np.abs(direct - target), np.abs(resized - target)])
        limit = max(np.abs(image).max() for row in rows for image in row[:3])
        error_limit = max(image.max() for row in rows for image in row[3:])
        error_map = LinearSegmentedColormap.from_list("error", [CARD, "#9887ef", "#f2eaff"])
        titles = ["True vorticity", "Direct 128", "Resize 64 → 128", "|Direct − truth|", "|Resize − truth|"]

        plt.rcParams.update({"text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                             "ytick.color": MUTED, "font.size": 10})
        figure, axes = plt.subplots(3, 5, figsize=(15, 9.2), facecolor=PAGE)
        for row_index, (model, row) in enumerate(zip(MODELS, rows)):
            for col, image in enumerate(row):
                axis = axes[row_index, col]
                if col < 3:
                    shown = axis.imshow(image, cmap="RdBu_r", vmin=-limit, vmax=limit, origin="lower")
                else:
                    shown = axis.imshow(image, cmap=error_map, vmin=0, vmax=error_limit, origin="lower")
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_color(LINE)
                if row_index == 0:
                    axis.set_title(titles[col], fontsize=12, color=TEXT, pad=10)
                if col == 0:
                    axis.set_ylabel(model, fontsize=12, color=COLORS[model], fontweight="bold")
                bar = figure.colorbar(shown, ax=axis, fraction=0.046, pad=0.03)
                bar.outline.set_edgecolor(LINE)
                bar.ax.tick_params(colors=MUTED, labelsize=8)
        figure.tight_layout()
        st.pyplot(figure, width="stretch")
        plt.close(figure)

# Data -----------------------------------------------------------------------
# Where every number on the page comes from, so anyone can check it against the notebooks.
with tabs[8]:
    st.markdown(f"""
**Data folder used:** `{DATA_DIR}`

| What | Comes from |
|---|---|
| Headline table and 64 → 128 change | notebook 08 |
| U-Net and FNO per-seed, per-case, examples, timing | notebook 04 (full benchmark run) |
| Poseidon-T results, per-case errors, examples | notebook 07 |
| Resize vs direct (interpolation experiment) | notebook 08 (`results/metrics/interpolation`) |
| Training curves and training times | run histories (`results/histories`) |
| Data split | notebook 00 (split seed 42) |

- Error = relative L2 in physical units; lower is better.
- "± across seeds" = how much the mean error changes between the three training runs.
- U-Net and FNO: trained from scratch on 64 × 64, learning rate 1e-3. Poseidon-T: pretrained,
  then fine-tuned with learning rate 1e-4.
- All timings: one NVIDIA RTX 4060 Laptop GPU, batch size 1.
- Three seeds give only a rough idea of the run-to-run spread.
""")

html('<div class="footer">CM4604 Group 15 · Results from notebooks 04, 07 and 08 · '
     'Dashboard reads saved files only; nothing is retrained.</div>')
