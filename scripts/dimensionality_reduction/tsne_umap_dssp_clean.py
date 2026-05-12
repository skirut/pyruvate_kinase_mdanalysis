#!/usr/bin/env python3
"""
Purpose:
    Performs t-SNE and UMAP analysis
    using DSSP secondary-structure trajectories.

Secondary structure features analyzed:
    - Helix
    - Sheet
    - Coil

Where to run:
    Run after DSSP analysis has been completed.

Required input:
    analysis/dssp/per_system/*/dssp_fraction_timeseries.csv

Outputs:
    - DSSP-based t-SNE plots
    - DSSP-based UMAP plots
    - Enzyme-wise clustering panels
    - pH-wise clustering panels

Output directory:
    analysis/tsne_umap_dssp_clean/

Usage:
    python tsne_umap_dssp_clean.py
"""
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


# =========================
# USER SETTINGS
# =========================
BASE = Path("/media/simulations/pyruvatekinase")
DSSP_DIR = BASE / "analysis/dssp/per_system"
OUT = BASE / "analysis/tsne_umap_dssp_clean"

N_TIME = 300
DPI = 600
RANDOM_STATE = 42

MIN_VARIANCE = 1e-6
MAX_NAN_FRAC = 0.05


# =========================
# MAPS
# =========================
ENZYME_MAP = {
    "1t5a": "PKM2",
    "3srf": "PKM1",
    "2vgb": "PKR",
    "7frx": "PKL",
}

FEATURE_MAP = {
    "helix": ["helix", "alpha", "H"],
    "sheet": ["sheet", "beta", "E"],
    "coil":  ["coil", "loop", "C"],
}

PH_MARKERS = {
    "2.0": "o",
    "3.0": "^",
    "5.0": "s",
    "7.0": "D",
}

ENZ_COLORS = {
    "PKM2": "red",
    "PKM1": "blue",
    "PKR":  "green",
    "PKL":  "orange",
}

MUT_PATTERN = re.compile(r"[A-Z]\d+[A-Z]")
PH_PATTERN = re.compile(r"_pH(\d+)", re.I)


# =========================
def parse_info(name):
    tmpl = name.split("_")[0].lower()
    enzyme = ENZYME_MAP.get(tmpl, tmpl.upper())

    ph = PH_PATTERN.search(name)
    pH = ph.group(1) + ".0" if ph else None

    state = "Bound" if "bound" in name.lower() else "Unbound"
    mut = MUT_PATTERN.search(name)

    return enzyme, pH, state, mut.group(0) if mut else "WT"


def interp(arr):
    x = np.linspace(0, 1, len(arr))
    return interp1d(
        x,
        arr,
        bounds_error=False,
        fill_value="extrapolate"
    )(np.linspace(0, 1, N_TIME))


# =========================
def load_systems():
    systems = []

    for d in sorted(DSSP_DIR.iterdir()):
        csv = d / "dssp_fraction_timeseries.csv"
        if not csv.exists():
            continue

        enzyme, pH, state, mut = parse_info(d.name)
        systems.append({
            "name": d.name,
            "csv": csv,
            "enzyme": enzyme,
            "pH": pH,
            "state": state,
            "mut": mut,
        })

    print(f"[INFO] Loaded {len(systems)} DSSP systems")
    return systems


# =========================
def read_feature(csv, feature):
    df = pd.read_csv(csv)
    col = next(
        (
            c for c in df.columns
            if any(k.lower() in c.lower() for k in FEATURE_MAP[feature])
        ),
        None
    )
    return None if col is None else df[col].astype(float).values


# =========================
def compute_features(systems, feature):
    feats, meta = [], []

    for s in systems:
        y = read_feature(s["csv"], feature)
        if y is None:
            continue

        y = interp(y)

        if np.isnan(y).mean() > MAX_NAN_FRAC:
            continue
        if np.nanvar(y) < MIN_VARIANCE:
            continue

        feats.append(y)
        meta.append(s)

    X = StandardScaler().fit_transform(np.array(feats))
    return X, meta


# =========================
def run_tsne(X):
    p = min(30, max(5, (X.shape[0] - 1) // 3))
    return TSNE(
        n_components=2,
        perplexity=p,
        learning_rate="auto",
        init="random",
        random_state=RANDOM_STATE,
    ).fit_transform(X)


def run_umap(X):
    return umap.UMAP(
        n_components=2,
        n_neighbors=10,
        min_dist=0.15,
        random_state=RANDOM_STATE,
    ).fit_transform(X)


# =========================
def scatter(ax, x, y, m):
    bound = m["state"] == "Bound"
    ax.scatter(
        x,
        y,
        marker=PH_MARKERS[m["pH"]],
        s=150,
        facecolors=ENZ_COLORS[m["enzyme"]] if bound else "none",
        edgecolors="black" if bound else ENZ_COLORS[m["enzyme"]],
        linewidth=2.0,
        zorder=3,
    )


# =========================
def annotate_with_adjusttext(ax, coords, meta):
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
        force_text=0.8,
        force_points=0.5,
        arrowprops=dict(
            arrowstyle="-",
            lw=0.5,
            alpha=0.6,
        ),
    )


# =========================
def plot_panel(ax, coords, meta, title, label):
    for i, m in enumerate(meta):
        scatter(ax, coords[i, 0], coords[i, 1], m)

    annotate_with_adjusttext(ax, coords, meta)

    ax.set_title(title, fontsize=12)
    ax.grid(alpha=0.3)

    ax.text(
        0.02,
        0.98,
        label,
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        va="top",
    )


# =========================
def enzyme_panel(coords, meta, out, feature, method):
    order = ["PKL", "PKR", "PKM1", "PKM2"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True)

    for ax, enz, lab in zip(axes.flat, order, "ABCD"):
        idx = [i for i, m in enumerate(meta) if m["enzyme"] == enz]
        plot_panel(ax, coords[idx], [meta[i] for i in idx], enz, lab)

    finalize(fig, out, f"DSSP {feature.upper()} {method} — enzyme basis")


def ph_panel(coords, meta, out, feature, method):
    order = ["2.0", "3.0", "5.0", "7.0"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True)

    for ax, ph, lab in zip(axes.flat, order, "ABCD"):
        idx = [i for i, m in enumerate(meta) if m["pH"] == ph]
        plot_panel(ax, coords[idx], [meta[i] for i in idx], f"pH {ph}", lab)

    finalize(fig, out, f"DSSP {feature.upper()} {method} — pH basis")


# =========================
def finalize(fig, out, title):
    fig.suptitle(title, fontsize=16, y=0.985)

    fig.legend(
        handles=[
            Patch(facecolor="grey", edgecolor="black", label="Bound"),
            Patch(facecolor="none", edgecolor="black", label="Unbound (colored border)"),
        ],
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.5, 0.955),
        ncol=2,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=DPI)
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)


# =========================
def main():
    systems = load_systems()

    for feature in FEATURE_MAP:
        X, meta = compute_features(systems, feature)
        if len(meta) < 5:
            continue

        for method, embedder in [("t-SNE", run_tsne), ("UMAP", run_umap)]:
            coords = embedder(X)

            enzyme_panel(
                coords,
                meta,
                OUT / feature / "panels" / f"{method}_by_enzyme",
                feature,
                method,
            )

            ph_panel(
                coords,
                meta,
                OUT / feature / "panels" / f"{method}_by_pH",
                feature,
                method,
            )

    print("[DONE] DSSP t-SNE + UMAP — all points labelled, no overlap")


# =========================
if __name__ == "__main__":
    main()

