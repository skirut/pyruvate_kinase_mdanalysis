#!/usr/bin/env python3

"""
Purpose:
    Performs Radius of Gyration (Rg) analysis
    for apo and ligand-bound pyruvate kinase systems.

Where to run:
    Run after completion of molecular dynamics simulations.

Required trajectory structure:
    Apo:
        /structures/*/prod/

    Bound:
        /ligand_bound_structure/*/prod/

Required files:
    structure.prmtop
    output.xtc

Outputs:
    - Rg time-series plots
    - KDE distribution plots
    - Statistical comparisons
    - Master summary figures

Usage:
    python rg_master.py
"""
"""
RG Analysis (apo vs bound pairs)

Produces:
 - per-pair Rg time series (nm)
 - statistics (paired/unpaired t-test, Cohen's d)
 - MASTER Rg figure per base and global
 - PKL/CSV outputs

Usage: python rg_analysis.py
"""
from __future__ import annotations
import os, sys, math, warnings, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy.stats import ttest_rel, ttest_ind, gaussian_kde
from statsmodels.stats.multitest import multipletests

import MDAnalysis as mda

# --------------------
# CONFIG (edit paths)
# --------------------
APO_DIR   = "/media/simulations/pyruvatekinase/structures"
BOUND_DIR = "/media/simulations/pyruvatekinase/ligand_bound_structure"
OUTDIR    = "/media/simulations/pyruvatekinase/analysis/rg_master"
os.makedirs(OUTDIR, exist_ok=True)

# map PDB ids to enzyme names for titles
ENZYME_NAMES = {
    "1t5a": "PKM2",
    "3srf": "PKM1",
    "2vgb": "PKR",
    "7frx": "PKL",
}

# parallelism
N_JOBS = max(22, (os.cpu_count() or 2) - 1)

# selection for Rg calculation (change to "protein" or "protein and name CA")
SELECTION = "protein"   # default whole-protein; use "protein and name CA" for CA-only

# sampling window / fallback dt like your other scripts not strictly necessary here
FALLBACK_DT_PS = 10.0   # used if frame.time missing (ps)

warnings.filterwarnings("ignore", category=UserWarning)

# --------------------
# HELPERS
# --------------------
def ok_file(path):
    return os.path.exists(path) and os.path.getsize(path) > 0

def load_universe_from_dir(dirpath: str):
   
    # common locations
    cand_top = Path(dirpath) / "prod" / "structure.prmtop"
    cand_traj = Path(dirpath) / "prod" / "output.xtc"
    if not (ok_file(cand_top) and ok_file(cand_traj)):
        # try top/traj at root
        cand_top = Path(dirpath) / "structure.prmtop"
        cand_traj = Path(dirpath) / "output.xtc"
        if not (ok_file(cand_top) and ok_file(cand_traj)):
            return None
    try:
        return mda.Universe(str(cand_top), str(cand_traj))
    except Exception:
        return None

def parse_pair_names(apo_folder_name: str):
    """
    Parse names like:
      '1t5a_P517H_pH2.0'  -> base='1t5a', mut='P517H', ph='2.0', bound_folder='1t5a_P517H_bound_pH2.0'
      '1t5a_pH2.0'        -> base='1t5a', mut='WT', ph='2.0', bound_folder='1t5a_bound_pH2.0'
    """
    if "_pH" not in apo_folder_name:
        return None
    prefix, _, ph = apo_folder_name.partition("_pH")
    parts = prefix.split("_", 1)
    base = parts[0]
    mut = parts[1] if len(parts) == 2 else "WT"
    bound_folder = f"{prefix}_bound_pH{ph}"
    return base, mut, ph, bound_folder

def significance_stars(p):
    if p is None or np.isnan(p): return "ns"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 5e-2: return "*"
    return "ns"

def cohens_d(x, y):
    x = np.asarray(x); y = np.asarray(y)
    if x.size < 2 or y.size < 2: return np.nan
    nx = x.size; ny = y.size
    sx2 = np.var(x, ddof=1); sy2 = np.var(y, ddof=1)
    pooled = math.sqrt(((nx-1)*sx2 + (ny-1)*sy2) / (nx + ny - 2))
    if pooled == 0: return np.nan
    return (np.mean(y) - np.mean(x)) / pooled

def compute_rg_for_universe(U: mda.Universe, selection: str = SELECTION):
    """
    Compute Rg (nm) per frame for a universe and selection.
    Returns times_ns array and rg_nm array.
    """
    sel = U.select_atoms(selection)
    if sel.n_atoms == 0:
        return np.array([]), np.array([])
    masses = sel.masses  # numpy array of masses
    times_ns = []
    rg_vals = []
    for ts in U.trajectory:
        # time handling
        t_ps = ts.time if hasattr(ts, "time") else None
        if t_ps is None or np.isnan(t_ps):
            t_ns = ts.frame * (FALLBACK_DT_PS / 1000.0)
        else:
            t_ns = float(t_ps) / 1000.0
        coords = sel.positions.astype(float)  # in Angstrom typically
        # convert Å -> nm
        coords_nm = coords / 10.0
        # center of mass weighted by masses
        com = np.average(coords_nm, axis=0, weights=masses)
        dif = coords_nm - com
        rg2 = np.average(np.sum(dif**2, axis=1), weights=masses)
        rg = float(np.sqrt(rg2))
        times_ns.append(t_ns)
        rg_vals.append(rg)
    return np.asarray(times_ns), np.asarray(rg_vals)

# --------------------
# CORE: analyze one apo/bound pair
# --------------------
def analyze_one_pair(apo_dir, bound_dir, base, mut, ph):
    try:
        uA = load_universe_from_dir(apo_dir)
        uB = load_universe_from_dir(bound_dir)
        if uA is None or uB is None:
            return {"ok": False, "base": base, "mut": mut, "pH": ph, "msg": "missing topology/trajectory"}

        # compute Rg time series
        ta, rga = compute_rg_for_universe(uA)
        tb, rgb = compute_rg_for_universe(uB)

        # align lengths for paired test if possible
        n = min(len(rga), len(rgb))
        if n >= 5:
            if len(rga) == len(rgb):
                p_raw = ttest_rel(rga, rgb).pvalue
            else:
                p_raw = ttest_ind(rga[:n], rgb[:n], equal_var=False).pvalue
        else:
            p_raw = np.nan

        d = cohens_d(rga[:n], rgb[:n]) if n >= 2 else np.nan
        stars = significance_stars(p_raw)

        return {
            "ok": True,
            "base": base, "mut": mut, "pH": ph,
            "time_ns_apo": ta, "rg_apo": rga,
            "time_ns_bnd": tb, "rg_bnd": rgb,
            "p_raw": p_raw, "cohens_d": d, "stars": stars,
        }
    except Exception as e:
        return {"ok": False, "base": base, "mut": mut, "pH": ph, "msg": str(e)}

# --------------------
# Discovery
# --------------------
def discover_pairs():
    pairs = []
    for name in sorted(os.listdir(APO_DIR)):
        apo_dir = os.path.join(APO_DIR, name)
        if not os.path.isdir(apo_dir):
            continue
        parsed = parse_pair_names(name)
        if not parsed: continue
        base, mut, ph, bound_folder = parsed
        bnd_dir = os.path.join(BOUND_DIR, bound_folder)
        if os.path.isdir(bnd_dir):
            pairs.append((apo_dir, bnd_dir, base, mut, ph))
        else:
            print(f"[skip] No bound match for {name}")
    return pairs

# --------------------
# Plotting
# --------------------
def add_stats_legend(fig):
    txt = (
        "P-value stars:\n"
        "  ns: p ≥ 0.05\n"
        "   *: p < 0.05\n"
        "  **: p < 0.01\n"
        " ***: p < 0.001\n\n"
        "Cohen's d (effect size):\n"
        "  ~0.2 small, ~0.5 medium, ~0.8 large\n"
        "  sign: + (bound > apo), − (apo > bound)"
    )
    fig.text(0.98, 0.5, txt, va="center", ha="left",
             bbox=dict(facecolor="white", alpha=0.9, edgecolor="#ddd"), fontsize=9)

def plot_master_rg_grid(df: pd.DataFrame, outfile: str, per_base: bool = False):
    """
    Produces 2-column grid per row:
      Left: time-series Rg (apo vs bound) — with identical y-limits across all rows
      Right: KDE/hist overlay + summary vertical mean lines
    """
    if df.empty:
        print(f"[warn] nothing to plot for {outfile}")
        return

    # order rows
    if per_base:
        df = df.sort_values(["base", "pH", "mut"])
    else:
        df = df.sort_values(["base", "pH", "mut"])

    groups = [row for _, row in df.iterrows()]
    nrows = len(groups)
    if nrows == 0:
        print("[warn] nothing to plot")
        return

    # compute global y-limits for Rg timeseries (across all arrays)
    all_rg_vals = []
    for row in groups:
        if len(row["rg_apo"]) > 0:
            all_rg_vals.append(np.nanmin(row["rg_apo"]))
            all_rg_vals.append(np.nanmax(row["rg_apo"]))
        if len(row["rg_bnd"]) > 0:
            all_rg_vals.append(np.nanmin(row["rg_bnd"]))
            all_rg_vals.append(np.nanmax(row["rg_bnd"]))
    if all_rg_vals:
        ymin = max(0.0, float(np.nanmin(all_rg_vals) - 0.02))  # small margin
        ymax = float(np.nanmax(all_rg_vals) + 0.02)
    else:
        ymin, ymax = 0.0, 1.0

    fig_w = 12
    fig_h = max(3.0, 1.8 * nrows)
    fig, axes = plt.subplots(nrows, 2, figsize=(fig_w, fig_h), constrained_layout=False)
    if nrows == 1:
        axes = np.array([axes])

    for i, row in enumerate(groups):
        ax_ts = axes[i, 0]
        ta = np.asarray(row["time_ns_apo"]); rga = np.asarray(row["rg_apo"])
        tb = np.asarray(row["time_ns_bnd"]); rgb = np.asarray(row["rg_bnd"])
        if ta.size:
            ax_ts.plot(ta, rga, label="apo", linewidth=1.0)
        if tb.size:
            ax_ts.plot(tb, rgb, label="bound", linewidth=1.0)
        ax_ts.set_xlim(left=0)
        ax_ts.set_ylim(ymin, ymax)  # identical y across rows
        ax_ts.set_ylabel("Rg (nm)")
        ax_ts.set_xlabel("Time (ns)")
        ax_ts.grid(True, alpha=0.25)
        title = f"{row['base']} ({ENZYME_NAMES.get(row['base'],'')})  {row['pH']}  [{row['mut']}]"
        ax_ts.set_title(title, fontsize=9, loc="left")

        # annotate stats
        p = row.get("p_raw", np.nan); d = row.get("cohens_d", np.nan); stars = row.get("stars", "ns")
        stat_txt = f"{stars} p={p:.2e}" if (not np.isnan(p)) else "ns"
        if not np.isnan(d):
            stat_txt += f", d={d:+.2f}"
        ax_ts.text(0.99, 0.02, stat_txt, transform=ax_ts.transAxes,
                   ha="right", va="bottom", fontsize=8,
                   bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#ddd", alpha=0.9))

        if i == 0:
            ax_ts.legend(fontsize=8, frameon=False, loc="upper left")

        # right panel: KDE/hist overlay
        ax_k = axes[i, 1]
        # collect distributions
        vals = []
        labels = []
        if rga.size:
            vals.append(rga)
            labels.append("apo")
        if rgb.size:
            vals.append(rgb)
            labels.append("bound")
        colors = {"apo": "#1f77b4", "bound": "#ff7f0e"}
        for v, lab in zip(vals, labels):
            # histogram (normalized)
            try:
                density = gaussian_kde(v)
                xs = np.linspace(np.nanmin(v), np.nanmax(v), 200)
                ax_k.plot(xs, density(xs), label=f"{lab} (KDE)", color=colors[lab])
            except Exception:
                # fallback to histogram
                ax_k.hist(v, density=True, alpha=0.4, bins=20, label=lab, color=colors[lab])
            ax_k.axvline(np.nanmean(v), color=colors[lab], linestyle="--", linewidth=1)
        ax_k.set_xlabel("Rg (nm)"); ax_k.set_ylabel("Density")
        ax_k.grid(True, alpha=0.25)
        if i == 0:
            ax_k.legend(fontsize=8, frameon=False, loc="upper left")

    plt.tight_layout(rect=[0, 0, 0.88, 1.0])
    add_stats_legend(fig)
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {outfile}")

# --------------------
# MAIN
# --------------------
def main():
    pairs = discover_pairs()
    print(f"[INFO] Found {len(pairs)} apo–bound pairs")

    if len(pairs) == 0:
        print("[INFO] nothing to do"); return

    results = Parallel(n_jobs=N_JOBS)(
        delayed(analyze_one_pair)(apo, bnd, base, mut, ph) for (apo, bnd, base, mut, ph) in pairs
    )

    rows = []
    for r in results:
        if not r.get("ok", False):
            print(f"[skip] {r.get('base','?')}_{r.get('mut','?')}_pH{r.get('pH','?')}: {r.get('msg','?')}")
            continue
        rows.append(r)

    if not rows:
        print("[warn] No successful analyses; exiting.")
        return

    df = pd.DataFrame(rows)

    # FDR correction
    mask = df["p_raw"].notna()
    if mask.sum() > 0:
        df.loc[mask, "p_fdr"] = multipletests(df.loc[mask, "p_raw"], method="fdr_bh")[1]
        df.loc[mask, "stars_fdr"] = df.loc[mask, "p_fdr"].apply(significance_stars)
    else:
        df["p_fdr"] = np.nan
        df["stars_fdr"] = "ns"

    # Save results (pickle for arrays)
    pkl = Path(OUTDIR) / "rg_pairs.pkl"
    df.to_pickle(str(pkl))
    print(f"[saved] {pkl}")

    stats_csv = Path(OUTDIR) / "rg_stats.csv"
    df_stats = df[["base","mut","pH","p_raw","p_fdr","cohens_d","stars","stars_fdr"]].copy()
    df_stats.to_csv(str(stats_csv), index=False)
    print(f"[saved] {stats_csv}")

    # Per-base plots
    for base, sub in df.groupby("base"):
        out = Path(OUTDIR) / f"MASTER_RG_{base}.png"
        plot_master_rg_grid(sub, str(out), per_base=True)

    # Global plot (all pairs)
    out_all = Path(OUTDIR) / "MASTER_RG_all.png"
    plot_master_rg_grid(df, str(out_all), per_base=False)

if __name__ == "__main__":
    main()

