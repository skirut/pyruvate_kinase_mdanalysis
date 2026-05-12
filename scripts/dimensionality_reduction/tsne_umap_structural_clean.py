#!/usr/bin/env python3
"""
Purpose:
    Performs structural conformational landscape analysis
    using molecular dynamics trajectories.

Structural metrics analyzed:
    - RMSD
    - RMSF
    - Radius of Gyration (Rg)

Dimensionality reduction:
    - t-SNE
    - UMAP

Where to run:
    Run after completion of apo and ligand-bound
    molecular dynamics simulations.

Required trajectory structure:
    structures/*/prod/
    G6P_structure/*/prod/

Required files:
    structure.prmtop or structure.pdb
    output.xtc

Outputs:
    - RMSD t-SNE/UMAP landscapes
    - RMSF t-SNE/UMAP landscapes
    - Rg t-SNE/UMAP landscapes
    - Combined mega portrait grids
    - Publication-ready PNG figures

Output directory:
    analysis/tsne_umap_structural_extracted/

Usage:
    python tsne_umap_structural_clean.py

Dependencies:
    MDAnalysis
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
import umap.umap_ as umap
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
import logging
import concurrent.futures
import multiprocessing

try:
    from adjustText import adjust_text
    HAS_ADJUST_TEXT = True
except ImportError:
    HAS_ADJUST_TEXT = False

import MDAnalysis as mda
from MDAnalysis.analysis.rms import RMSD

# Silence adjustText debug output to prevent console spam
logging.getLogger("adjustText").setLevel(logging.ERROR)
import warnings
warnings.filterwarnings("ignore")

# =========================
# USER SETTINGS
# =========================
BASE = Path("/media/simulations/hexokinase")
OUT = BASE / "analysis/tsne_umap_structural_extracted"

CORE_START, CORE_END = 1, 950
N_TIME = 300
N_RES  = 300
DPI = 300  
RANDOM_STATE = 42

MIN_VARIANCE = 1e-6
MAX_NAN_FRAC = 0.05

# =========================
# MAPS
# =========================
PH_MARKERS = {"3.0": "o", "5.0": "^", "7.0": "s"}
ENZ_COLORS = {"HK1": "#e41a1c", "HK2": "#377eb8", "HK3": "#4daf4a", "HK4": "#984ea3"}
PH_COLORS  = {"3.0": "#e41a1c", "5.0": "#377eb8", "7.0": "#4daf4a"}

MUT_PATTERN = re.compile(r"([A-Z]\d+[A-Z])")
PH_PATTERN = re.compile(r"pH(\d+\.\d)", re.I)

# =========================
def parse_info(folder, root_name):
    name_lower = folder.lower()
    if '1qha' in name_lower: enzyme = 'HK1'
    elif '2nzt' in name_lower: enzyme = 'HK2'
    elif '3hm8' in name_lower: enzyme = 'HK3'
    elif '1v4s' in name_lower: enzyme = 'HK4'
    else: enzyme = 'Unknown'

    ph_match = PH_PATTERN.search(folder)
    pH = ph_match.group(1) if ph_match else "7.0"
    
    state = "Bound" if "g6p" in folder.lower() or "g6p" in root_name.lower() else "Unbound"
    
    mut = MUT_PATTERN.search(folder)
    mut_val = mut.group(1) if mut else "WT"
    
    global_key = f"{enzyme} pH {pH}"
    
    return enzyme, pH, state, mut_val, global_key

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
    for root in ["structures", "G6P_structure"]:
        search_path = BASE / root
        if not search_path.exists():
            continue
            
        for s in sorted(search_path.glob("*")):
            pdb = s / "prod/structure.prmtop"
            xtc = s / "prod/output.xtc"
            
            if not pdb.exists():
                pdb = s / "prod/structure.pdb"
                
            if pdb.exists() and xtc.exists():
                enzyme, pH, state, mut, global_key = parse_info(s.name, root)
                systems.append(dict(
                    name=s.name,
                    pdb=pdb,
                    xtc=xtc,
                    enzyme=enzyme,
                    pH=pH,
                    state=state,
                    mut=mut,
                    global_key=global_key
                ))

    print(f"[INFO] Loaded {len(systems)} valid structural trajectories")
    return systems

# =========================
# PARALLEL PROCESSING WORKER
# =========================
def process_single_system(s):
    try:
        u = mda.Universe(str(s["pdb"]), str(s["xtc"]))
        ca = u.select_atoms(f"name CA and resid {CORE_START}:{CORE_END}")
        
        if len(ca) == 0:
            return None

        R = RMSD(ca, ca, ref_frame=0).run()
        rmsd_val = interp(R.results.rmsd[:, 2], N_TIME)

        coords = np.array([ca.positions.copy() for _ in u.trajectory])
        mean = coords.mean(axis=0)
        rmsf_raw = np.sqrt(((coords - mean) ** 2).mean(axis=0))[:, 0]
        rmsf_val = interp(rmsf_raw, N_RES)

        rg_ts = [ca.radius_of_gyration() for _ in u.trajectory]
        rg_val = interp(np.array(rg_ts), N_TIME)

        return (rmsd_val, rmsf_val, rg_val, s)
    except Exception as e:
        print(f"[WARNING] Failed processing {s['name']}: {e}")
        return None

def compute_features(systems):
    rmsd, rmsf, rg, meta = [], [], [], []
    num_cores = max(1, multiprocessing.cpu_count() - 1)
    print(f"[INFO] Computing RMSD, RMSF, Rg in PARALLEL using {num_cores} CPU cores...")

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
        results = list(executor.map(process_single_system, systems))

    for res in results:
        if res is not None:
            rmsd_val, rmsf_val, rg_val, meta_val = res
            rmsd.append(rmsd_val)
            rmsf.append(rmsf_val)
            rg.append(rg_val)
            meta.append(meta_val)

    return np.array(rmsd), np.array(rmsf), np.array(rg), meta

# =========================
def safe_prepare_all(data_list, meta):
    """Synchronizes filtering across all metrics so lengths match perfectly for the mega plot."""
    keep = []
    for i in range(len(meta)):
        bad = False
        for X in data_list:
            if np.isnan(X[i]).mean() > MAX_NAN_FRAC or np.nanvar(X[i]) < MIN_VARIANCE:
                bad = True
                break
        if not bad:
            keep.append(i)

    if not keep:
        return [np.array([]) for _ in data_list], []

    processed = []
    for X in data_list:
        processed.append(StandardScaler().fit_transform(X[keep]))
    
    meta_filtered = [meta[i] for i in keep]
    return processed, meta_filtered

# =========================
def run_tsne(X):
    perplexity = min(30, max(5, (X.shape[0] - 1) // 3))
    return TSNE(n_components=2, perplexity=perplexity, learning_rate="auto", 
                init="random", random_state=RANDOM_STATE, n_jobs=-1).fit_transform(X)

def run_umap(X):
    return umap.UMAP(n_components=2, n_neighbors=min(10, X.shape[0]-1), 
                     min_dist=0.15, random_state=RANDOM_STATE, n_jobs=-1).fit_transform(X)

# =========================
def scatter(ax, x, y, m, color_val):
    is_bound = m["state"] == "Bound"
    face_color = color_val if is_bound else "none"
    edge_color = "black" if is_bound else color_val
    lw = 1.0 if is_bound else 2.5
    
    ax.scatter(x, y, marker=PH_MARKERS.get(m["pH"], "o"), s=150, 
               facecolors=face_color, edgecolors=edge_color, linewidths=lw, zorder=3 if is_bound else 2)

def annotate_adjusttext(ax, coords, meta):
    texts = []
    for i, m in enumerate(meta):
        x, y = coords[i]
        label = f"{m['enzyme']}_{m['state'][:3]}_pH{m['pH']}_{m['mut']}"
        texts.append(ax.text(x, y, label, fontsize=6))

    if HAS_ADJUST_TEXT:
        adjust_text(texts, ax=ax, expand_text=(1.2, 1.3), expand_points=(1.5, 1.5),
                    force_text=0.7, force_points=0.5, lim=150, 
                    arrowprops=dict(arrowstyle="-", lw=0.5, alpha=0.6, shrinkA=6, shrinkB=4))

def plot_panel(ax, coords, meta, col_title, row_label, xlim, ylim, color_dict, color_key):
    for i, m in enumerate(meta):
        c_val = color_dict.get(m[color_key], "gray")
        scatter(ax, coords[i, 0], coords[i, 1], m, c_val)

    annotate_adjusttext(ax, coords, meta)
    
    if col_title:
        ax.set_title(col_title, fontsize=20, fontweight='bold', pad=15)
    if row_label:
        ax.set_ylabel(row_label, fontsize=20, fontweight='bold', labelpad=15)
        
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xticks([]); ax.set_yticks([])

def get_limits(coords):
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
    x_pad, y_pad = (x_max - x_min) * 0.1, (y_max - y_min) * 0.1
    return (x_min - x_pad, x_max + x_pad), (y_min - y_pad, y_max + y_pad)

def add_master_legend(fig):
    leg_elements = [
        Line2D([0], [0], color='none', label='STATE:'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', markeredgecolor='k', markersize=12, label='Bound (G6P)'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='none', markeredgecolor='gray', markeredgewidth=2.5, markersize=12, label='Unbound (Apo)'),
        Line2D([0], [0], color='none', label='   |   '),
        Line2D([0], [0], color='none', label='ISOFORM:')
    ]
    for enz, col in ENZ_COLORS.items():
        leg_elements.append(Line2D([0], [0], marker='o', color='w', markerfacecolor=col, markeredgecolor='k', markersize=12, label=enz))
    
    leg_elements.append(Line2D([0], [0], color='none', label='   |   '))
    leg_elements.append(Line2D([0], [0], color='none', label='pH CONDITION:'))
    for ph, mark in PH_MARKERS.items():
        leg_elements.append(Line2D([0], [0], marker=mark, color='w', markerfacecolor='gray', markeredgecolor='k', markersize=12, label=f"pH {ph}"))

    fig.legend(handles=leg_elements, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=len(leg_elements), frameon=False, fontsize=16)

# =========================
# PORTRAIT GENERATORS (MATRIX LAYOUT)
# =========================
def get_row_definitions(global_colors):
    return [
        ("Global Overview", lambda m: True, global_colors, "global_key"),
        ("pH 3.0", lambda m: m["pH"] == "3.0", PH_COLORS, "pH"),
        ("pH 5.0", lambda m: m["pH"] == "5.0", PH_COLORS, "pH"),
        ("pH 7.0", lambda m: m["pH"] == "7.0", PH_COLORS, "pH"),
        ("HK1", lambda m: m["enzyme"] == "HK1", ENZ_COLORS, "enzyme"),
        ("HK2", lambda m: m["enzyme"] == "HK2", ENZ_COLORS, "enzyme"),
        ("HK3", lambda m: m["enzyme"] == "HK3", ENZ_COLORS, "enzyme"),
        ("HK4", lambda m: m["enzyme"] == "HK4", ENZ_COLORS, "enzyme"),
    ]

def plot_portrait_metric(coords_dict, meta, out_path, metric_name, global_colors):
    """Generates an 8x2 portrait layout for a single metric (tSNE left, UMAP right)."""
    fig = plt.figure(figsize=(14, 30))
    gs = GridSpec(8, 2, figure=fig, hspace=0.1, wspace=0.05)

    row_defs = get_row_definitions(global_colors)
    methods = ["tSNE", "UMAP"]

    for row_idx, (row_name, condition, color_dict, color_key) in enumerate(row_defs):
        for col_idx, method in enumerate(methods):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            idx = [j for j, m in enumerate(meta) if condition(m)]
            
            col_title = f"{method}" if row_idx == 0 else ""
            row_label = f"{row_name}" if col_idx == 0 else ""
            
            if idx:
                c_sub = coords_dict[method][idx]
                m_sub = [meta[j] for j in idx]
                xl, yl = get_limits(coords_dict[method])
                plot_panel(ax, c_sub, m_sub, col_title, row_label, xl, yl, color_dict, color_key)
            else:
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values(): spine.set_visible(False)
                if row_label: ax.set_ylabel(row_label, fontsize=20, fontweight='bold', labelpad=15)

    add_master_legend(fig)
    fig.suptitle(f"{metric_name} Structural Dynamics (t-SNE & UMAP)", fontsize=28, fontweight='bold', y=0.92)
    fig.subplots_adjust(top=0.89, bottom=0.04, left=0.10, right=0.98)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[SUCCESS] Metric Portrait saved: {out_path.name}")

def plot_portrait_mega(mega_coords, meta, out_path, global_colors):
    """Generates a massive 8x6 portrait layout mapping ALL metrics and methods in one go."""
    fig = plt.figure(figsize=(32, 34))
    gs = GridSpec(8, 6, figure=fig, hspace=0.1, wspace=0.05)

    row_defs = get_row_definitions(global_colors)
    metrics = ["RMSD", "RMSF", "Rg"]
    methods = ["tSNE", "UMAP"]

    for row_idx, (row_name, condition, color_dict, color_key) in enumerate(row_defs):
        for met_idx, metric in enumerate(metrics):
            for meth_idx, method in enumerate(methods):
                col_idx = met_idx * 2 + meth_idx
                ax = fig.add_subplot(gs[row_idx, col_idx])
                
                idx = [j for j, m in enumerate(meta) if condition(m)]
                
                col_title = f"{metric} | {method}" if row_idx == 0 else ""
                row_label = f"{row_name}" if col_idx == 0 else ""
                
                if idx:
                    c_sub = mega_coords[metric][method][idx]
                    m_sub = [meta[j] for j in idx]
                    xl, yl = get_limits(mega_coords[metric][method])
                    plot_panel(ax, c_sub, m_sub, col_title, row_label, xl, yl, color_dict, color_key)
                else:
                    ax.set_xticks([]); ax.set_yticks([])
                    for spine in ax.spines.values(): spine.set_visible(False)
                    if row_label: ax.set_ylabel(row_label, fontsize=20, fontweight='bold', labelpad=15)

    add_master_legend(fig)
    fig.suptitle("Comprehensive Structural Dynamics Landscape (RMSD, RMSF, Rg)", fontsize=40, fontweight='bold', y=0.92)
    fig.subplots_adjust(top=0.89, bottom=0.03, left=0.05, right=0.98)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[SUCCESS] Mega Portrait saved: {out_path.name}")

# =========================
def main():
    systems = load_systems()
    if not systems: return
        
    rmsd, rmsf, rg, meta = compute_features(systems)

    # Synchronize filtering across all 3 metrics so lengths match perfectly
    (X_rmsd, X_rmsf, X_rg), meta_f = safe_prepare_all([rmsd, rmsf, rg], meta)
    if len(meta_f) < 6:
        print("[SKIP] Not enough valid overlapping points across all metrics.")
        return

    global_labels = list(set([m["global_key"] for m in meta_f]))
    cmap_global = plt.get_cmap('tab20')
    GLOBAL_COLORS = {lbl: mcolors.to_hex(cmap_global(i / len(global_labels))) for i, lbl in enumerate(global_labels)}

    mega_coords = {"RMSD": {}, "RMSF": {}, "Rg": {}}

    print("\n--- Running Dimensionality Reduction ---")
    for metric_name, X in [("RMSD", X_rmsd), ("RMSF", X_rmsf), ("Rg", X_rg)]:
        print(f"Projecting {metric_name}...")
        mega_coords[metric_name]["tSNE"] = run_tsne(X)
        mega_coords[metric_name]["UMAP"] = run_umap(X)

    print("\n--- Generating Portrait Landscapes ---")
    # 1. Generate the individual metric portrait plots (8x2 Grids)
    for metric_name in ["RMSD", "RMSF", "Rg"]:
        metric_out = OUT / f"Compiled_{metric_name}_Portrait.png"
        plot_portrait_metric(mega_coords[metric_name], meta_f, metric_out, metric_name, GLOBAL_COLORS)

    # 2. Generate the GOD-MODE mega portrait plot (8x6 Grid)
    mega_out = OUT / "Compiled_MEGA_ALL_Portrait.png"
    plot_portrait_mega(mega_coords, meta_f, mega_out, GLOBAL_COLORS)

    print("\n[DONE] All 300-DPI publication grids successfully generated in Portrait!")

# =========================
if __name__ == "__main__":
    main()
