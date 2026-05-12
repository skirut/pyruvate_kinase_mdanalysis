#!/usr/bin/env python3
"""
Purpose:
    Performs t-SNE and UMAP dimensionality reduction
    using protein–ligand binding energy trajectories.

Where to run:
    Run after binding energy calculations have been completed
    for all ligand-bound systems.

Required input:
    ligand_bound_structure/*/prod/binding_energy.dat

Outputs:
    - Global t-SNE plots
    - Global UMAP plots
    - Enzyme-wise clustering panels
    - pH-wise clustering panels

Output directory:
    analysis/tsne_umap_binding_energy_clean/

Usage:
    python tsne_umap_binding_energy_clean_adjusttext_safe.py

Dependencies:
    scikit-learn
    UMAP
    adjustText
    matplotlib
"""
# =========================
# SAFE BACKEND (prevents crashes)
# =========================
import matplotlib
matplotlib.use("Agg")

import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from scipy.interpolate import interp1d
import umap
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from adjustText import adjust_text
import logging

# Silence adjustText debug output
logging.getLogger("adjustText").setLevel(logging.ERROR)

# =========================
# USER SETTINGS
# =========================
BASE = Path("/media/simulations/pyruvatekinase")
SEARCH_ROOT = BASE / "ligand_bound_structure"
OUT = BASE / "analysis/tsne_umap_binding_energy_clean"

N_TIME = 300
DPI = 600
RANDOM_STATE = 42

# =========================
# MAPS
# =========================
ENZYME_MAP = {
    "1t5a": "PKM2",
    "3srf": "PKM1",
    "2vgb": "PKR",
    "7frx": "PKL"
}

PH_MARKERS = {"2.0": "o", "3.0": "^", "5.0": "s", "7.0": "D"}
ENZ_COLORS = {"PKM2": "red", "PKM1": "blue", "PKR": "green", "PKL": "orange"}

MUT_PATTERN = re.compile(r"[A-Z]\d+[A-Z]")
PH_PATTERN = re.compile(r"_pH(\d+\.\d)", re.I)

# =========================
def parse_info(folder):
    tmpl = folder.split("_")[0]
    enzyme = ENZYME_MAP.get(tmpl, tmpl)
    pH = PH_PATTERN.search(folder).group(1)
    mut = MUT_PATTERN.search(folder)
    return enzyme, pH, "Bound", mut.group(0) if mut else "WT"

def interp(arr, n):
    x = np.linspace(0, 1, len(arr))
    return interp1d(
        x, arr,
        bounds_error=False,
        fill_value="extrapolate"
    )(np.linspace(0, 1, n))

# =========================
def load_systems():
    systems = []
    files = sorted(SEARCH_ROOT.glob("*_bound_pH*/prod/binding_energy.dat"))
    if not files:
        raise RuntimeError("No binding_energy.dat files found")

    for f in files:
        folder = f.parents[1].name
        enzyme, pH, state, mut = parse_info(folder)
        systems.append(dict(
            name=folder,
            csv=f,
            enzyme=enzyme,
            pH=pH,
            state=state,
            mut=mut
        ))

    print(f"[INFO] Loaded {len(systems)} binding energy systems")
    return systems

# =========================
def compute_features(systems):
    feats, meta = [], []

    for s in systems:
        df = pd.read_csv(s["csv"], delim_whitespace=True)
        df = df[df["Frame"] != 0]

        y = (df["Elec"] + df["VdW"]).values
        feats.append(interp(y, N_TIME))
        meta.append(s)

    X = StandardScaler().fit_transform(np.array(feats))
    return X, meta

# =========================
def run_tsne(X):
    perplexity = min(30, max(5, (X.shape[0] - 1) // 3))
    return TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=RANDOM_STATE
    ).fit_transform(X)

def run_umap(X):
    return umap.UMAP(
        n_components=2,
        n_neighbors=10,
        min_dist=0.15,
        random_state=RANDOM_STATE
    ).fit_transform(X)

# =========================
def scatter(ax, x, y, m):
    ax.scatter(
        x, y,
        marker=PH_MARKERS[m["pH"]],
        s=150,
        facecolors=ENZ_COLORS[m["enzyme"]],
        edgecolors="black",
        linewidth=2.0,
        zorder=3
    )

# =========================
def annotate_adjusttext(ax, coords, meta):
    texts = []
    for i, m in enumerate(meta):
        x, y = coords[i]
        label = f"{m['enzyme']}_pH{m['pH']}_{m['mut']}"
        texts.append(ax.text(x, y, label, fontsize=7))

    adjust_text(
        texts,
        ax=ax,
        expand_text=(1.2, 1.3),
        expand_points=(1.5, 1.5),
        force_text=0.7,
        force_points=0.5,
        lim=120,   # hard safety cap
        arrowprops=dict(
            arrowstyle="-",
            lw=0.5,
            alpha=0.6,
            shrinkA=6,
            shrinkB=4
        )
    )

# =========================
def plot_panel(ax, coords, meta, title, label):
    for i, m in enumerate(meta):
        scatter(ax, coords[i, 0], coords[i, 1], m)

    annotate_adjusttext(ax, coords, meta)

    ax.set_title(title, fontsize=12)
    ax.grid(alpha=0.3)
    ax.text(
        0.02, 0.98, label,
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        va="top"
    )

# =========================
def finalize(fig, out, suptitle):
    fig.suptitle(suptitle, fontsize=16, y=0.985)
    fig.legend(
        handles=[Patch(facecolor="grey", edgecolor="black", label="Bound")],
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.5, 0.955)
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=DPI)
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)

# =========================
def enzyme_panel(coords, meta, out, title):
    order = ["PKL", "PKR", "PKM1", "PKM2"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True)

    for ax, enz, lab in zip(axes.flat, order, "ABCD"):
        idx = [i for i, m in enumerate(meta) if m["enzyme"] == enz]
        plot_panel(ax, coords[idx], [meta[i] for i in idx], enz, lab)

    finalize(fig, out, title)

def ph_panel(coords, meta, out, title):
    order = ["2.0", "3.0", "5.0", "7.0"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True)

    for ax, ph, lab in zip(axes.flat, order, "ABCD"):
        idx = [i for i, m in enumerate(meta) if m["pH"] == ph]
        plot_panel(ax, coords[idx], [meta[i] for i in idx], f"pH {ph}", lab)

    finalize(fig, out, title)

def global_panel(coords, meta, out, title):
    fig, ax = plt.subplots(figsize=(9, 9))
    plot_panel(ax, coords, meta, title, "")
    finalize(fig, out, title)

# =========================
def main():
    systems = load_systems()
    X, meta = compute_features(systems)

    for name, embedder in [("tSNE", run_tsne), ("UMAP", run_umap)]:
        coords = embedder(X)

        enzyme_panel(coords, meta, OUT / f"panels/{name}_by_enzyme",
                     f"Binding Energy {name} — enzyme basis")
        ph_panel(coords, meta, OUT / f"panels/{name}_by_pH",
                 f"Binding Energy {name} — pH basis")
        global_panel(coords, meta, OUT / f"panels/{name}_global",
                     f"Binding Energy {name} — global")

    print("[DONE] Binding Energy t-SNE + UMAP — fully labelled, safe, and clean")

# =========================
if __name__ == "__main__":
    main()

