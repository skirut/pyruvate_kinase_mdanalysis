#!/usr/bin/env python3
"""
Purpose:
    Performs RMSD and RMSF analysis for apo and ligand-bound
    pyruvate kinase systems across different pH conditions.

Where to run:
    Run from the project directory after all MD simulations
    have completed successfully.

Required inputs:
    Apo systems:
        /structures/*/prod/

    Bound systems:
        /ligand_bound_structure/*/prod/

Required files:
    structure.prmtop
    output.xtc

Outputs:
    - RMSD plots
    - RMSF plots
    - Statistical analyses
    - Master comparison figures

Usage:
    python analyse_rmsd_rmsf_grouped.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

import MDAnalysis as mda
from MDAnalysis.analysis import rms, align
from joblib import Parallel, delayed
from scipy.stats import ttest_rel, ttest_ind
from statsmodels.stats.multitest import multipletests

# --------------------
# CONFIG
# --------------------
APO_DIR   = "/media/simulations/pyruvatekinase/structures"
BOUND_DIR = "/media/simulations/pyruvatekinase/ligand_bound_structure"
OUTDIR    = "/media/simulations/pyruvatekinase/analysis/rmsd_rmsf_master"
os.makedirs(OUTDIR, exist_ok=True)

# map PDB ids to enzyme names for titles
ENZYME_NAMES = {
    "1t5a": "PKM2",
    "3srf": "PKM1",
    "2vgb": "PKR",
    "7frx": "PKL",
}

# parallel workers (leave a few cores free)
N_JOBS = 20
LIGAND_RESNAME = "UNL"  # heavy-atom ligand selection: resname UNL and not name H*

warnings.filterwarnings("ignore", category=RuntimeWarning)

# --------------------
# HELPERS
# --------------------
def ok_file(path): return os.path.exists(path) and os.path.getsize(path) > 0

def load_universe(dirpath):
    top  = os.path.join(dirpath, "prod", "structure.prmtop")
    traj = os.path.join(dirpath, "prod", "output.xtc")
    if not (ok_file(top) and ok_file(traj)):
        return None
    return mda.Universe(top, traj)

def parse_pair_names(apo_folder_name):
    """
    Input: '1t5a_P517H_pH2.0'  → base='1t5a', mut='P517H', pH='2.0'
           '1t5a_pH2.0'        → base='1t5a', mut='WT',    pH='2.0'
    Bound name is formed by inserting '_bound' before '_pH'.
    """
    if "_pH" not in apo_folder_name: return None
    prefix, _, ph = apo_folder_name.partition("_pH")
    parts = prefix.split("_", 1)
    base = parts[0]
    mut  = parts[1] if len(parts) == 2 else "WT"
    bound_folder = f"{prefix}_bound_pH{ph}"
    return base, mut, ph, bound_folder

def significance_stars(p):
    if p is None or np.isnan(p): return "ns"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 5e-2: return "*"
    return "ns"

def effect_size_cohens_d(x, y):
    x = np.asarray(x); y = np.asarray(y)
    if x.size < 2 or y.size < 2: return np.nan
    sx2 = np.var(x, ddof=1); sy2 = np.var(y, ddof=1)
    denom = np.sqrt((sx2 + sy2) / 2.0)
    if denom == 0: return np.nan
    return (np.mean(y) - np.mean(x)) / denom  # positive means bound > apo

# --------------------
# CORE ANALYSIS (one pair)
# --------------------
def analyze_one_pair(apo_dir, bound_dir, base, mut, ph):
    """
    Returns dict with arrays and stats for one apo–bound pair.
    Protein RMSD (apo vs bound), Ligand RMSD (bound only), Protein RMSF/ΔRMSF.
    All RMSDs are in nm, time in ns for plotting.
    """
    try:
        uA = load_universe(apo_dir)
        uB = load_universe(bound_dir)
        if uA is None or uB is None:
            return {"ok": False, "base": base, "mut": mut, "pH": ph, "msg": "missing topology/trajectory"}

        # ---- Protein selections (Cα for speed/stability)
        sel_prot = "protein and name CA"
        protA = uA.select_atoms(sel_prot)
        protB = uB.select_atoms(sel_prot)

        if protA.n_atoms == 0 or protB.n_atoms == 0:
            return {"ok": False, "base": base, "mut": mut, "pH": ph, "msg": "no protein CA atoms"}

        # ---- PROTEIN RMSD vs frame 0 (paired by frame index)
        RA = rms.RMSD(uA, select=sel_prot, ref_frame=0).run()
        RB = rms.RMSD(uB, select=sel_prot, ref_frame=0).run()
        tA_ps, pRMSD_A = RA.results.rmsd[:,1], RA.results.rmsd[:,2]
        tB_ps, pRMSD_B = RB.results.rmsd[:,1], RB.results.rmsd[:,2]
        # convert time to ns for plotting
        tA_ns = tA_ps / 1000.0
        tB_ns = tB_ps / 1000.0

        # ---- LIGAND RMSD (bound only) vs ligand's own frame 0
        ligB = uB.select_atoms(f"resname {LIGAND_RESNAME} and not name H*")
        if ligB.n_atoms > 0:
            # use the same API as for protein: select=ligand, ref_frame=0
            RL = rms.RMSD(uB, select=f"resname {LIGAND_RESNAME} and not name H*", ref_frame=0).run()
            lRMSD = RL.results.rmsd[:,2]
            tl_ns = RL.results.rmsd[:,1] / 1000.0
        else:
            lRMSD, tl_ns = None, None

        # ---- PROTEIN RMSF (align each trajectory on backbone for fair comparison)
        # Align each universe to its own first frame (backbone)
        align.AlignTraj(uA, uA, select="protein and backbone", in_memory=True).run()
        align.AlignTraj(uB, uB, select="protein and backbone", in_memory=True).run()

        FA = rms.RMSF(protA).run()
        FB = rms.RMSF(protB).run()
        RMSF_A = FA.results.rmsf
        RMSF_B = FB.results.rmsf
        dRMSF  = RMSF_B - RMSF_A

        # ---- Stats on protein RMSD time series
        # Prefer paired test if same length; else Welch’s t-test on matched prefix
        n = min(len(pRMSD_A), len(pRMSD_B))
        if n >= 5:
            if len(pRMSD_A) == len(pRMSD_B):
                p_raw = ttest_rel(pRMSD_A, pRMSD_B).pvalue
            else:
                p_raw = ttest_ind(pRMSD_A[:n], pRMSD_B[:n], equal_var=False).pvalue
        else:
            p_raw = np.nan
        d_val = effect_size_cohens_d(pRMSD_A[:n], pRMSD_B[:n]) if n >= 5 else np.nan

        return {
            "ok": True,
            "base": base, "mut": mut, "pH": ph,
            "time_ns_apo": tA_ns, "prot_rmsd_apo": pRMSD_A,
            "time_ns_bnd": tB_ns, "prot_rmsd_bnd": pRMSD_B,
            "lig_time_ns": tl_ns, "lig_rmsd": lRMSD,
            "rmsf_apo": RMSF_A, "rmsf_bnd": RMSF_B, "delta_rmsf": dRMSF,
            "p_raw": p_raw, "cohens_d": d_val,
            "stars": significance_stars(p_raw),
        }
    except Exception as e:
        return {"ok": False, "base": base, "mut": mut, "pH": ph, "msg": str(e)}

# --------------------
# DISCOVERY & PARALLEL RUN
# --------------------
def discover_pairs():
    pairs = []
    for name in sorted(os.listdir(APO_DIR)):
        apo_dir = os.path.join(APO_DIR, name)
        if not os.path.isdir(apo_dir): continue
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
# PLOTTING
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
    fig.text(1.02, 0.5, txt, va="center", ha="left",
             bbox=dict(facecolor="white", alpha=0.9, edgecolor="#ddd"), fontsize=9)

def plot_master_grid(df, outfile, per_base=False):
    """Grid with two panels per row: [Protein+Ligand RMSD]  [Protein RMSF + ΔRMSF]"""
    if df.empty:
        print(f"[warn] nothing to plot for {outfile}"); return

    groups = []
    titles = []
    if per_base:
        for base, sub in df.groupby("base", sort=True):
            # inside each base, sort by pH numeric if possible
            try:
                sub = sub.copy()
                sub["pH_float"] = sub["pH"].astype(float)
                sub = sub.sort_values("pH_float")
            except Exception:
                pass
            for _, row in sub.iterrows():
                groups.append(row)
                titles.append(f"{base} ({ENZYME_NAMES.get(base,'')})  pH {row['pH']}  [{row['mut']}]")
    else:
        # all pairs; sort by base then pH
        try:
            df = df.copy()
            df["pH_float"] = df["pH"].astype(float)
            df = df.sort_values(["base","pH_float","mut"])
        except Exception:
            pass
        for _, row in df.iterrows():
            groups.append(row)
            titles.append(f"{row['base']} ({ENZYME_NAMES.get(row['base'],'')})  pH {row['pH']}  [{row['mut']}]")

    nrows = len(groups)
    if nrows == 0:
        print(f"[warn] nothing to plot for {outfile}"); return

    fig, axes = plt.subplots(nrows, 2, figsize=(12, 2.8*nrows), constrained_layout=False)
    if nrows == 1:
        axes = np.array([axes])
    for i, row in enumerate(groups):
        # left: RMSD
        ax = axes[i,0]
        # protein RMSD (apo & bound)
        ta = np.asarray(row["time_ns_apo"]); ya = np.asarray(row["prot_rmsd_apo"])
        tb = np.asarray(row["time_ns_bnd"]); yb = np.asarray(row["prot_rmsd_bnd"])
        if ta.size > 0 and ya.size > 0:
            ax.plot(ta, ya, label="Protein (apo)")
        if tb.size > 0 and yb.size > 0:
            ax.plot(tb, yb, label="Protein (bound)")
        # ligand RMSD (bound only)
        if row["lig_rmsd"] is not None and row["lig_time_ns"] is not None:
            tl = np.asarray(row["lig_time_ns"]); yl = np.asarray(row["lig_rmsd"])
            if tl.size > 0 and yl.size > 0:
                ax.plot(tl, yl, linestyle="--", label=f"Ligand ({LIGAND_RESNAME})")
        ax.set_ylabel("RMSD (nm)")
        ax.set_xlabel("Time (ns)")
        # annotate stats compactly
        p = row["p_raw"]; d = row["cohens_d"]; stars = row["stars"]
        stat_txt = f"{stars}  p={p:.2e}" if (p is not None and not np.isnan(p)) else "ns"
        if d is not None and not np.isnan(d):
            stat_txt += f", d={d:+.2f}"
        ax.text(0.99, 0.02, stat_txt, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#ddd", alpha=0.9))
        ax.set_title(titles[i], fontsize=10)
        ax.grid(True, alpha=0.3)

        # right: RMSF + ΔRMSF
        ax2 = axes[i,1]
        ra = np.asarray(row["rmsf_apo"]); rb = np.asarray(row["rmsf_bnd"]); dr = np.asarray(row["delta_rmsf"])
        if ra.size > 0: ax2.plot(ra, label="Protein RMSF (apo)")
        if rb.size > 0: ax2.plot(rb, label="Protein RMSF (bound)")
        if dr.size > 0: ax2.plot(dr, linestyle="--", label="ΔRMSF (bound−apo)")
        ax2.set_ylabel("RMSF (nm)")
        ax2.set_xlabel("Residue index")
        ax2.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(fontsize=8, frameon=False, loc="upper left")
            ax2.legend(fontsize=8, frameon=False, loc="upper left")

    plt.tight_layout(rect=[0, 0, 0.82, 1])  # leave room on the right for legend box
    add_stats_legend(fig)
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {outfile}")

# --------------------
# MAIN
# --------------------
def main():
    from joblib import Parallel, delayed

    pairs = discover_pairs()
    print(f"[INFO] Found {len(pairs)} apo–bound pairs")

    if len(pairs) == 0:
        print("[INFO] nothing to do"); return

    results = Parallel(n_jobs=N_JOBS)(
        delayed(analyze_one_pair)(apo, bnd, base, mut, ph) for (apo, bnd, base, mut, ph) in pairs
    )

    # collect rows
    rows = []
    for r in results:
        if not r.get("ok", False):
            msg = r.get("msg","")
            print(f"[skip] {r.get('base','?')}_{r.get('mut','?')}_pH{r.get('pH','?')}: {msg}")
            continue
        rows.append(r)

    if not rows:
        print("[warn] No successful analyses; exiting.")
        return

    df = pd.DataFrame(rows)

    # FDR correction across all RMSD comparisons (one p per row)
    mask = df["p_raw"].notna()
    if mask.sum() > 0:
        df.loc[mask, "p_fdr"] = multipletests(df.loc[mask, "p_raw"], method="fdr_bh")[1]
        df.loc[mask, "stars_fdr"] = df.loc[mask, "p_fdr"].apply(significance_stars)
    else:
        df["p_fdr"] = np.nan
        df["stars_fdr"] = "ns"

    # Save the numeric summary (arrays stored as object lists for traceability)
    df.to_pickle(os.path.join(OUTDIR, "rmsd_rmsf_pairs.pkl"))
    # also a lightweight CSV of just stats
    df_stats = df[["base","mut","pH","p_raw","p_fdr","cohens_d","stars","stars_fdr"]].copy()
    df_stats.to_csv(os.path.join(OUTDIR, "rmsd_rmsf_stats.csv"), index=False)
    print(f"[saved] stats → {os.path.join(OUTDIR,'rmsd_rmsf_stats.csv')}")

    # Per-base master plots
    for base, sub in df.groupby("base"):
        outfile = os.path.join(OUTDIR, f"MASTER_RMSD_RMSF_{base}.png")
        plot_master_grid(sub, outfile, per_base=True)

    # Global master plot
    outfile_all = os.path.join(OUTDIR, "MASTER_RMSD_RMSF_all.png")
    plot_master_grid(df, outfile_all, per_base=False)

if __name__ == "__main__":
    main()

