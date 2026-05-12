#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Purpose:
    Performs DSSP-based secondary structure analysis
    on molecular dynamics trajectories for
    pyruvate kinase isoforms.

Features analyzed:
    - Helix fraction
    - Beta-sheet fraction
    - Coil fraction
    - Per-residue secondary structure propensity
    - Time-resolved secondary structure dynamics

Workflow:
    - Automatically detects trajectories
    - Loads trajectories using MDAnalysis or MDTraj
    - Computes DSSP assignments
    - Generates per-system outputs
    - Creates publication-quality plots

Supported backends:
    - MDAnalysis DSSP
    - MDTraj + mkdssp

Where to run:
    Run after completion of molecular dynamics simulations.

Required directory structure:
    /media/simulations/pyruvatekinase/
        ├── structures/
        └── ligand_bound_structure/

Required trajectory files:
    structure.prmtop
    output.xtc

Outputs:
    analysis/dssp/
        ├── per_system/
        ├── aggregated/
        ├── stats/
        ├── plots/
        └── logs/

Generated files:
    - DSSP assignment matrices
    - Secondary structure fraction trajectories
    - Per-residue propensities
    - Timeline heatmaps
    - Publication-ready figures

Usage:
    python dssp.py

Dependencies:
    MDAnalysis
    MDTraj
    NumPy
    Pandas
    Matplotlib
    mkdssp
"""
"""
DSSP Publication Pipeline (parallel, robust, cached)
Reworked: single-run DSSP (MDAnalysis fix), per-system caching, auto stride,
publication plotting defaults.

Outputs under: /media/simulations/pyruvatekinase/analysis/dssp/
"""

from __future__ import annotations
import os, sys, json, re, shutil, traceback, time
from pathlib import Path
from typing import Optional, Tuple, List, Dict
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

# ================= USER SETTINGS =================
ROOTS = [
    Path("/media/simulations/pyruvatekinase/structures"),
    Path("/media/simulations/pyruvatekinase/ligand_bound_structure"),
]

ANALYSIS_ROOT = Path("/media/simulations/pyruvatekinase/analysis/dssp")

# sampling window & stride
START_NS: float = 20.0           # desired start; will auto-relax if traj shorter
MAX_NS: Optional[float] = None   # cap; None = full after start
STRIDE: Optional[int] = None     # frame thinning; if None auto-select (~300 frames)
TARGET_SAMPLE_FRAMES = 300      # used if STRIDE is None

FALLBACK_DT_PS: float = 10.0     # if times missing

SELECTION: str = "protein"
GUESS_HS: bool = True
BACKEND_PREFERENCE: str = "auto"  # 'auto' | 'mdanalysis' | 'mdtraj'
N_WORKERS: Optional[int] = None
MAKE_PREVIEW_PLOTS: bool = True
PUBLISH_PLOTS: bool = True
FORCE_RECOMPUTE: bool = False     # set True to force DSSP recompute even if cache exists

# Skip typical setup/short stages:
SKIP_DIRNAMES = {"build-amber", "equil", "min", "heat", "npt", "nvt", "rest"}

# parse isoform & pH
RE_PH = re.compile(r"pH(\d+(?:\.\d+)?)", re.IGNORECASE)
REFERENCE_PH: str = "7.0"
# =================================================

# Directory scaffold
PER_SYS_DIR   = ANALYSIS_ROOT / "per_system"
AGG_DIR       = ANALYSIS_ROOT / "aggregated"
STATS_DIR     = ANALYSIS_ROOT / "stats"
PLOTS_DIR     = ANALYSIS_ROOT / "plots"
LOGS_DIR      = ANALYSIS_ROOT / "logs"
for d in [PER_SYS_DIR, AGG_DIR, STATS_DIR, PLOTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
LOGFILE = LOGS_DIR / "dssp_batch.log"

def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg.rstrip()}"
    print(line, flush=True)
    try:
        with LOGFILE.open("a") as f:
            f.write(line + "\n")
    except Exception:
        pass

# ---------- discovery ----------
TOPO_PRIORITIES = [
    "structure.prmtop","topol.prmtop","topol.tpr","structure.pdb","protein.pdb",
    "*.prmtop","*.tpr","*.psf","*.pdb",
]
TRAJ_PRIORITIES = ["output.xtc","traj.xtc","*.xtc","*.trr","*.dcd","*.nc","*.crd"]

def _best_match(d: Path, pats: List[str]) -> Optional[Path]:
    for pat in pats:
        hits = sorted(d.glob(pat))
        if hits: return hits[0]
    return None

def find_systems(roots: List[Path]) -> List[Tuple[Path, Path, Path]]:
    pairs = []
    for root in roots:
        if not root.exists():
            log(f"[WARN] Root missing: {root}")
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            d = Path(dirpath)
            if d.name in SKIP_DIRNAMES:
                continue
            candidates = [d]
            pd = d / "prod"
            if pd.is_dir() and pd.name not in SKIP_DIRNAMES:
                candidates.insert(0, pd)
            for cd in candidates:
                top = _best_match(cd, TOPO_PRIORITIES) or _best_match(d, TOPO_PRIORITIES)
                traj = _best_match(cd, TRAJ_PRIORITIES)
                if top and traj:
                    pairs.append((cd, top, traj))

    # dedup by (top,traj)
    uniq = {}
    for sysdir, top, traj in pairs:
        key = (str(top.resolve()), str(traj.resolve()))
        if key not in uniq:
            uniq[key] = (sysdir, top, traj)
    out = list(uniq.values())
    out.sort(key=lambda x: str(x[0]))
    return out

# ---------- labels ----------
def parse_isoform_ph(sysdir: Path) -> Tuple[str,str,str]:
    candidates = [sysdir.name, sysdir.parent.name]
    iso, ph = "unknown", "unknown"
    for name in candidates:
        m = RE_PH.search(name)
        if m:
            ph = m.group(1)
            iso = name[:m.start()].rstrip("_-")
            return iso or "unknown", ph, "rep1"
    # fallback: attempt to split by underscores
    parts = sysdir.name.split("_")
    if parts:
        iso = parts[0]
    return iso, ph, "rep1"

# ---------- backends ----------
def find_dssp_exec() -> Optional[str]:
    return shutil.which("mkdssp") or shutil.which("dssp")

def choose_backend(pref: str = "auto") -> str:
    def have_mda():
        try:
            import MDAnalysis  # noqa
            from MDAnalysis.analysis import dssp as _dssp  # noqa
            return True
        except Exception:
            return False
    def have_mdtraj():
        try:
            import mdtraj  # noqa
            return find_dssp_exec() is not None
        except Exception:
            return False
    if pref == "mdanalysis":
        if have_mda():
            log("[BACKEND] Using MDAnalysis.analysis.dssp")
            return "mdanalysis"
        raise RuntimeError("Requested mdanalysis backend unavailable.")
    if pref == "mdtraj":
        if have_mdtraj():
            log(f"[BACKEND] Using MDTraj + {find_dssp_exec()}")
            return "mdtraj"
        raise RuntimeError("Requested mdtraj backend unavailable.")
    # auto: prefer mdtraj if mkdssp exists, else mdanalysis if present
    if have_mdtraj():
        log(f"[BACKEND] Auto-select: MDTraj + {find_dssp_exec()}")
        return "mdtraj"
    if have_mda():
        log("[BACKEND] Auto-select: MDAnalysis")
        return "mdanalysis"
    raise RuntimeError("No DSSP backend available (install mdtraj+mkdssp or MDAnalysis).")

# ---------- helpers ----------
def _auto_relax_start_ns(times_ns: np.ndarray, want_start: float) -> float:
    if len(times_ns)==0: return 0.0
    tmax = float(np.nanmax(times_ns))
    if tmax < want_start:
        return 0.0
    return want_start

def _auto_stride_for_target(n_frames: int, target: int = TARGET_SAMPLE_FRAMES) -> int:
    if n_frames <= target or target <= 0:
        return 1
    return max(1, int(np.ceil(n_frames / target)))

# ---------- MDTraj runner (unchanged except caching and selection) ----------
def run_dssp_mdtraj(top: Path, traj: Path) -> Tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    import mdtraj as md, os as _os
    exe = find_dssp_exec()
    if exe: _os.environ["DSSP"] = exe

    def _try(topfile: Path, trajfile: Path):
        return md.load(str(trajfile), top=str(topfile))

    T = None
    errB = None
    try:
        T = _try(top, traj)
    except Exception as e:
        errB = e
        alt_top = None
        if top.name.endswith(".prmtop"):
            cand = top.with_name("structure.pdb")
            if cand.exists(): alt_top = cand
        elif top.name.endswith(".pdb"):
            cand = top.with_name("structure.prmtop")
            if cand.exists(): alt_top = cand
        if alt_top:
            try:
                T = _try(alt_top, traj)
                log(f"[INFO] MDTraj loaded with alternate topology: {alt_top}")
            except Exception as e2:
                errB = e2
    if T is None:
        raise RuntimeError(f"MDTraj load failed for {top} + {traj}: {errB}")

    sel = T.topology.select("protein")
    if sel.size == 0:
        raise RuntimeError("MDTraj selection 'protein' empty.")
    T = T.atom_slice(sel)

    if hasattr(T, "time") and T.time is not None and len(T.time)>0:
        times_all = T.time / 1000.0
    else:
        times_all = np.arange(T.n_frames) * (FALLBACK_DT_PS/1000.0)

    use_start = _auto_relax_start_ns(times_all, START_NS)
    mask = times_all >= use_start
    if MAX_NS is not None:
        mask &= (times_all <= MAX_NS)
    if not mask.any():
        raise RuntimeError("No frames found in selected window (MDTraj).")

    # compute stride automatically if requested
    if STRIDE and STRIDE>1:
        idx = np.where(mask)[0][::STRIDE]
    else:
        idx_all = np.where(mask)[0]
        stride_here = _auto_stride_for_target(len(idx_all), TARGET_SAMPLE_FRAMES) if STRIDE is None else 1
        idx = idx_all[::stride_here]

    T = T.slice(idx)
    times_ns = times_all[idx]

    ss8 = md.compute_dssp(T, simplified=False)
    map3 = {'H':'H','G':'H','I':'H','E':'E','B':'E'}
    labels3 = np.array([[map3.get(c,'C') for c in row] for row in ss8])
    resids = np.array([r.resSeq for r in T.topology.residues])
    raw = np.array([['-' if c not in ('H','E','G','I','B') else ('H' if c in ('H','G','I') else 'E')
                     for c in row] for row in ss8])
    return times_ns, resids, labels3, raw

# ---------- MDAnalysis runner (fixed: single dssp.run call + indexing) ----------
def run_dssp_mdanalysis(top: Path, traj: Path) -> Tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    import MDAnalysis as mda
    from MDAnalysis.analysis.dssp import DSSP

    def _try_load(topfile: Path, trajfile: Path):
        return mda.Universe(str(topfile), str(trajfile))

    u = None
    errA = None
    try:
        u = _try_load(top, traj)
    except Exception as e:
        errA = e
        alt_top = None
        if top.name.endswith(".prmtop"):
            cand = top.with_name("structure.pdb")
            if cand.exists(): alt_top = cand
        elif top.name.endswith(".pdb"):
            cand = top.with_name("structure.prmtop")
            if cand.exists(): alt_top = cand
        if alt_top:
            try:
                u = _try_load(alt_top, traj)
                log(f"[INFO] Loaded with alternate topology: {alt_top}")
            except Exception as e2:
                errA = e2
    if u is None:
        raise RuntimeError(f"MDAnalysis load failed for {top} + {traj}: {errA}")

    ag = u.select_atoms(SELECTION)
    if ag.n_atoms == 0:
        raise RuntimeError(f"Selection yielded 0 atoms: {SELECTION}")

    # Collect times and frame numbers once
    times_all = []
    frames_all = []
    for ts in u.trajectory:
        t_ps = ts.time if hasattr(ts, "time") else None
        t_ns = (t_ps/1000.0) if (t_ps is not None and not np.isnan(t_ps)) else None
        if t_ns is None:
            t_ns = ts.frame * (FALLBACK_DT_PS/1000.0)
        times_all.append(t_ns)
        frames_all.append(int(ts.frame))
    times_all = np.asarray(times_all, dtype=float)
    frames_all = np.asarray(frames_all, dtype=int)

    use_start = _auto_relax_start_ns(times_all, START_NS)
    mask = (times_all >= use_start)
    if MAX_NS is not None:
        mask &= (times_all <= MAX_NS)
    if not mask.any():
        raise RuntimeError("No frames found in selected window (MDAnalysis).")

    if STRIDE and STRIDE>1:
        idxs = np.where(mask)[0][::STRIDE]
    else:
        idx_all = np.where(mask)[0]
        stride_here = _auto_stride_for_target(len(idx_all), TARGET_SAMPLE_FRAMES) if STRIDE is None else 1
        idxs = idx_all[::stride_here]

    times_ns = times_all[idxs]
    target_frames = frames_all[idxs].tolist()

    # Single run of DSSP to compute for all frames
    dssp = DSSP(u, select=SELECTION, guess_hydrogens=GUESS_HS, update_selections=False)
    dssp.run()  # compute results for whole trajectory
    full_dssp = dssp.results.dssp  # shape (n_frames, n_residues)
    resids = np.array(dssp.results.resids)

    # Attempt to index DSSP results by frame numbers we want.
    # MDAnalysis DSSP results are stored in frame order; we assume frame index corresponds.
    # Try direct indexing by frame number if number of frames matches or use slicing by idxs
    try:
        if full_dssp.shape[0] > max(target_frames):
            labels = full_dssp[target_frames, :]
        elif full_dssp.shape[0] == len(times_all):
            labels = full_dssp[idxs, :]
        else:
            # fallback: if indexing is ambiguous, slice first len(idxs) rows
            labels = full_dssp[idxs, :]
    except Exception:
        labels = full_dssp[idxs, :]

    labels3 = np.where(labels == '-', 'C', labels)
    raw = labels  # raw uses '-' etc.
    return np.array(times_ns), resids, labels3, raw

# ---------- outputs ----------
def write_per_system(system_id: str, isoform: str, ph: str, replicate: str,
                     times_ns, resids, labels3, raw, outdir: Optional[Path] = None):
    if outdir is None:
        outdir = PER_SYS_DIR / system_id
    outdir.mkdir(parents=True, exist_ok=True)
    df_mat = pd.DataFrame(labels3.T, index=resids,
                          columns=[f"{t:.3f}ns" for t in times_ns])
    df_mat.index.name="resid"
    df_mat.to_csv(outdir/"dssp_assignments_matrix.tsv", sep="\t")

    frac_H = (labels3=='H').mean(axis=1)
    frac_E = (labels3=='E').mean(axis=1)
    frac_C = (labels3=='C').mean(axis=1)
    pd.DataFrame({"time_ns":times_ns,"H":frac_H,"E":frac_E,"C":frac_C}) \
        .to_csv(outdir/"dssp_fraction_timeseries.csv", index=False)

    prop_H = (labels3=='H').mean(axis=0)
    prop_E = (labels3=='E').mean(axis=0)
    prop_C = (labels3=='C').mean(axis=0)
    pd.DataFrame({"resid":resids,"H":prop_H,"E":prop_E,"C":prop_C}) \
        .to_csv(outdir/"dssp_per_residue_propensity.csv", index=False)

    (outdir/"meta.json").write_text(json.dumps({
        "system_id": system_id, "isoform": isoform, "pH": ph, "replicate": replicate,
        "n_frames": int(labels3.shape[0]), "n_residues": int(labels3.shape[1]),
        "start_ns_requested": START_NS, "start_ns_effective": float(times_ns[0]) if len(times_ns)>0 else 0.0,
        "max_ns": MAX_NS, "stride": STRIDE, "selection": SELECTION
    }, indent=2))

    # write cache (.npz)
    try:
        np.savez_compressed(outdir/"dssp.npz", times_ns=times_ns, resids=resids, labels3=labels3, raw=raw)
    except Exception:
        log(f"[WARN] Failed to write cache for {system_id}")

    # preview plots
    if MAKE_PREVIEW_PLOTS:
        try:
            import matplotlib.pyplot as plt
            from matplotlib.colors import ListedColormap
            mpl = __import__("matplotlib")
            mpl.rcParams.update({
                "font.family": "sans-serif",
                "font.size": 9,
                "axes.titlesize": 10,
                "axes.labelsize": 9,
                "figure.dpi": 300,
                "savefig.dpi": 300,
            })

            Z = np.vectorize({'H':0,'E':1,'C':2}.get)(labels3).T
            cmap = ListedColormap(["#1f77b4","#ff7f0e","#7f7f7f"])  # helix, sheet, coil colors
            plt.figure(figsize=(8,4), dpi=180)
            plt.imshow(Z, aspect='auto', origin='lower', interpolation='nearest', cmap=cmap)
            plt.xlabel("Frame"); plt.ylabel("Residue")
            # choose ticks sparsely
            nx = Z.shape[1]
            xt = np.linspace(0, nx-1, min(6, nx), dtype=int)
            plt.xticks(xt, [f"{times_ns[i]:.1f}" for i in xt])
            cbar = plt.colorbar(ticks=[0,1,2]); cbar.set_ticklabels(["Helix","Sheet","Coil"])
            plt.tight_layout(); plt.savefig(outdir/"preview_timeline.png"); plt.close()

            F = pd.DataFrame({"H":frac_H,"E":frac_E,"C":frac_C}, index=times_ns)
            plt.figure(figsize=(6,2.5), dpi=180)
            for k, col in zip(["H","E","C"], ["#1f77b4","#ff7f0e","#7f7f7f"]):
                plt.plot(F.index.values, F[k].values, label=k, color=col)
            plt.xlabel("Time (ns)"); plt.ylabel("Fraction"); plt.legend()
            plt.tight_layout(); plt.savefig(outdir/"preview_fractions.png"); plt.close()
        except Exception as e:
            log(f"[WARN] preview plotting failed: {e}")

# ---------- worker ----------
def process_system(sysdir: Path, top: Path, traj: Path, backend: str):
    isoform, ph, replicate = parse_isoform_ph(sysdir)
    system_id = f"{isoform}_pH{ph}_{replicate}".replace("__","_")
    outdir = PER_SYS_DIR / system_id
    outdir.mkdir(parents=True, exist_ok=True)

    # cache check
    cachef = outdir/"dssp.npz"
    if cachef.exists() and not FORCE_RECOMPUTE:
        try:
            data = np.load(cachef, allow_pickle=True)
            times_ns = data["times_ns"]
            resids = data["resids"]
            labels3 = data["labels3"]
            raw = data["raw"]
            write_per_system(system_id, isoform, ph, replicate, times_ns, resids, labels3, raw, outdir)
            return system_id, True, f"OK (cache)"
        except Exception as e:
            log(f"[WARN] Failed to load cache {cachef}: {e}")

    # try topo/traj ordering
    try_order = [(top, traj)]
    if top.name.endswith(".pdb"):
        alt = top.with_name("structure.prmtop")
        if alt.exists():
            try_order.insert(0, (alt, traj))
    elif top.name.endswith(".prmtop"):
        alt = top.with_name("structure.pdb")
        if alt.exists():
            try_order.append((alt, traj))

    last_err = None
    start_t = time.time()
    for ttop, ttraj in try_order:
        try:
            if backend == "mdanalysis":
                times_ns, resids, labels3, raw = run_dssp_mdanalysis(ttop, ttraj)
            else:
                times_ns, resids, labels3, raw = run_dssp_mdtraj(ttop, ttraj)
            write_per_system(system_id, isoform, ph, replicate, times_ns, resids, labels3, raw, outdir)
            dur = time.time() - start_t
            return system_id, True, f"OK ({len(times_ns)} frames, {len(resids)} residues, {dur:.1f}s)"
        except Exception as e:
            last_err = e
            log(f"[WARN] DSSP attempt failed for {ttop}:{ttraj} -> {e}")

    # fallback MDAnalysis->MDTraj if needed
    if backend == "mdanalysis":
        try:
            times_ns, resids, labels3, raw = run_dssp_mdtraj(top, traj)
            write_per_system(system_id, isoform, ph, replicate, times_ns, resids, labels3, raw, outdir)
            return system_id, True, f"OK via MDTraj fallback ({len(times_ns)} frames)"
        except Exception as e2:
            last_err = (last_err, e2)
            log(f"[WARN] fallback MDTraj also failed: {e2}")

    return system_id, False, f"{last_err}"

# ---------- aggregation & stats ----------
def aggregate_per_system():
    rows_global, rows_res = [], []
    for sysdir in PER_SYS_DIR.iterdir():
        if not sysdir.is_dir(): continue
        meta_f = sysdir/"meta.json"
        frac_f = sysdir/"dssp_fraction_timeseries.csv"
        prop_f = sysdir/"dssp_per_residue_propensity.csv"
        if not (meta_f.exists() and frac_f.exists() and prop_f.exists()):
            continue
        meta = json.loads(meta_f.read_text())
        dfF = pd.read_csv(frac_f)
        rows_global.append({
            "system_id": meta["system_id"], "isoform": meta["isoform"],
            "pH": str(meta["pH"]), "replicate": meta.get("replicate","rep1"),
            "n_frames": meta.get("n_frames", int(dfF.shape[0])),
            "mean_H": dfF["H"].mean(), "mean_E": dfF["E"].mean(), "mean_C": dfF["C"].mean()
        })
        dfP = pd.read_csv(prop_f)
        dfP.insert(0,"system_id",meta["system_id"])
        dfP.insert(1,"isoform",meta["isoform"])
        dfP.insert(2,"pH",str(meta["pH"]))
        dfP.insert(3,"replicate",meta.get("replicate","rep1"))
        rows_res.append(dfP)
    G = pd.DataFrame(rows_global)
    R = pd.concat(rows_res, ignore_index=True) if rows_res else pd.DataFrame(
        columns=["system_id","isoform","pH","replicate","resid","H","E","C"]
    )
    AGG_DIR.mkdir(parents=True, exist_ok=True)
    G.to_csv(AGG_DIR/"global_mean_fraction_per_system.csv", index=False)
    R.to_csv(AGG_DIR/"per_residue_propensity_per_system.csv", index=False)
    return G, R

def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = q
    return np.minimum(out, 1.0)

def kw_mwu_within_isoform(G: pd.DataFrame, metric: str, prefix: str):
    from scipy.stats import kruskal, mannwhitneyu
    kw_rows, mwu_rows = [], []
    for iso, dfI in G.groupby("isoform"):
        groups = [(ph, sub[metric].dropna().values) for ph, sub in dfI.groupby("pH")]
        groups = [(ph, v) for ph, v in groups if v.size>0]
        if len(groups) < 2: continue
        try: stat, p = kruskal(*[v for _,v in groups], nan_policy='omit')
        except Exception: stat, p = np.nan, np.nan
        kw_rows.append({"isoform":iso, "metric":metric, "kw_stat":stat, "kw_p":p, "n_groups":len(groups)})
        for i in range(len(groups)):
            for j in range(i+1, len(groups)):
                g1,v1 = groups[i]; g2,v2 = groups[j]
                if v1.size==0 or v2.size==0: continue
                try: u,p2 = mannwhitneyu(v1, v2, alternative='two-sided')
                except Exception: u,p2 = np.nan, np.nan
                mwu_rows.append({"isoform":iso,"metric":metric,"pH1":g1,"pH2":g2,"u_stat":u,"p_raw":p2,
                                 "n1":int(v1.size),"n2":int(v2.size)})
    df_kw = pd.DataFrame(kw_rows)
    if not df_kw.empty:
        df_kw["kw_q_bh"] = bh_fdr(df_kw["kw_p"].fillna(1.0).values)
        df_kw.to_csv(STATS_DIR/f"{prefix}_kw_omnibus.csv", index=False)
    df_mwu = pd.DataFrame(mwu_rows)
    if not df_mwu.empty:
        df_mwu["q_bh"] = bh_fdr(df_mwu["p_raw"].fillna(1.0).values)
        df_mwu.to_csv(STATS_DIR/f"{prefix}_mwu_pairwise.csv", index=False)

def anova_tukey_within_isoform(G: pd.DataFrame, metric: str, prefix: str):
    try:
        import statsmodels.api as sm
        from statsmodels.formula.api import ols
        from statsmodels.stats.multicomp import pairwise_tukeyhsd
    except Exception:
        log("[INFO] statsmodels not found; skipping ANOVA/Tukey.")
        return
    rows_aov, rows_tk = [], []
    for iso, dfI in G.groupby("isoform"):
        if dfI["pH"].nunique() < 2: continue
        try:
            m = ols(f"{metric} ~ C(pH)", data=dfI).fit()
            aov = sm.stats.anova_lm(m, typ=2)
            p = float(aov["PR(>F)"].iloc[0])
            rows_aov.append({"isoform":iso,"metric":metric,"anova_p":p})
            tk = pairwise_tukeyhsd(dfI[metric], dfI["pH"], alpha=0.05)
            df_tk = pd.DataFrame(tk._results_table.data[1:], columns=tk._results_table.data[0])
            df_tk.insert(0,"isoform",iso); df_tk.insert(1,"metric",metric)
            rows_tk.append(df_tk)
        except Exception:
            continue
    if rows_aov:
        df_aov = pd.DataFrame(rows_aov)
        df_aov["anova_q_bh"] = bh_fdr(df_aov["anova_p"].fillna(1.0).values)
        df_aov.to_csv(STATS_DIR/f"{prefix}_anova.csv", index=False)
    if rows_tk:
        pd.concat(rows_tk, ignore_index=True).to_csv(STATS_DIR/f"{prefix}_tukey.csv", index=False)

def residue_level_stats(R: pd.DataFrame, state: str):
    from scipy.stats import kruskal, mannwhitneyu
    kw_rows, mwu_rows = [], []
    for (iso, resid), dfIR in R.groupby(["isoform","resid"]):
        groups = [(ph, sub[state].dropna().values) for ph, sub in dfIR.groupby("pH")]
        groups = [(ph,v) for ph,v in groups if v.size>0]
        if len(groups)<2: continue
        try: stat,p = kruskal(*[v for _,v in groups], nan_policy='omit')
        except Exception: stat,p = np.nan, np.nan
        kw_rows.append({"isoform":iso,"resid":resid,"state":state,"kw_stat":stat,"kw_p":p,"n_groups":len(groups)})
        for i in range(len(groups)):
            for j in range(i+1,len(groups)):
                g1,v1 = groups[i]; g2,v2 = groups[j]
                try: u,p2 = mannwhitneyu(v1,v2,alternative='two-sided')
                except Exception: u,p2 = np.nan, np.nan
                mwu_rows.append({"isoform":iso,"resid":resid,"state":state,"pH1":g1,"pH2":g2,"u_stat":u,"p_raw":p2,
                                 "n1":int(v1.size),"n2":int(v2.size)})
    if kw_rows:
        df = pd.DataFrame(kw_rows); df["kw_q_bh"] = bh_fdr(df["kw_p"].fillna(1.0).values)
        df.to_csv(STATS_DIR/f"residue_{state}_kw.csv", index=False)
    if mwu_rows:
        df = pd.DataFrame(mwu_rows); df["q_bh"] = bh_fdr(df["p_raw"].fillna(1.0).values)
        df.to_csv(STATS_DIR/f"residue_{state}_mwu.csv", index=False)

# ---------- plots ----------
def publish_plots(G: pd.DataFrame, R: pd.DataFrame):
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })
    # global bars with SEM + points
    for iso, dfI in G.groupby("isoform"):
        phs = sorted(dfI["pH"].unique(), key=lambda x: float(x) if str(x).replace('.','',1).isdigit() else 1e9)
        x = np.arange(len(phs))
        means, sems = [], []
        for ph in phs:
            vals = dfI.loc[dfI["pH"]==ph, "mean_H"].dropna().values
            means.append(vals.mean() if vals.size else np.nan)
            sems.append(vals.std(ddof=1)/np.sqrt(vals.size) if vals.size>1 else 0.0)
        plt.figure(dpi=300, figsize=(6,4))
        plt.bar(x, means, yerr=sems, capsize=3)
        for i, ph in enumerate(phs):
            pts = dfI.loc[dfI["pH"]==ph, "mean_H"].dropna().values
            if pts.size:
                jitter = (np.random.rand(pts.size)-0.5)*0.15
                plt.scatter(np.full(pts.shape,i)+jitter, pts, s=20)
        plt.xticks(x, phs); plt.ylabel("Mean helix fraction")
        plt.title(f"{iso}: helicity vs pH")
        plt.tight_layout(); plt.savefig(PLOTS_DIR/f"{iso}_global_helix_vs_pH.png"); plt.close()

    # Δ-helix heatmaps (per residue) vs reference pH
    ref = REFERENCE_PH
    for iso, dfI in R.groupby("isoform"):
        pivot = dfI.pivot_table(index="resid", columns="pH", values="H", aggfunc="mean")
        # normalize column keys to strings for robust matching
        cols_map = {str(c): c for c in pivot.columns}
        if ref not in cols_map:
            continue
        ref_col = cols_map[ref]
        delta = pivot.subtract(pivot[ref_col], axis=0)
        plt.figure(dpi=300, figsize=(10,4))
        im = plt.imshow(delta.values, aspect='auto', origin='lower', interpolation='nearest', cmap='RdBu_r')
        plt.colorbar(im, label=f"Δ Helix (vs pH {ref})")
        plt.xlabel("pH"); plt.ylabel("Residue")
        plt.xticks(np.arange(len(delta.columns)), [str(c) for c in delta.columns], rotation=45)
        # sparse y ticks
        nres = delta.shape[0]
        yt = np.linspace(0, nres-1, min(10, nres), dtype=int)
        plt.yticks(yt, delta.index[yt])
        plt.title(f"{iso}: Δ-Helix per residue")
        plt.tight_layout(); plt.savefig(PLOTS_DIR/f"{iso}_delta_helix_vs_pH{ref}.png"); plt.close()

# ---------- main ----------
def main():
    log("# ===== DSSP PUBLICATION PIPELINE (parallel) =====")
    log(f"Output root: {ANALYSIS_ROOT}")

    systems = find_systems(ROOTS)
    if not systems:
        log("[ERROR] No systems found."); sys.exit(1)

    try:
        backend = choose_backend(BACKEND_PREFERENCE)
    except Exception as e:
        log(str(e)); sys.exit(2)

    n_workers = N_WORKERS or max(1, (os.cpu_count() or 2)-1)
    log(f"Discovered {len(systems)} systems. Using {n_workers} workers.")

    ok = 0
    meta_idx = []
    with ProcessPoolExecutor(max_workers=min(n_workers, len(systems))) as ex:
        futs = {ex.submit(process_system, sysdir, top, traj, backend):(sysdir, top, traj)
                for (sysdir, top, traj) in systems}
        for fut in as_completed(futs):
            sysdir, top, traj = futs[fut]
            try:
                system_id, success, msg = fut.result()
                if success:
                    ok += 1
                    log(f"[OK] {system_id}: {msg}")
                    iso, ph, rep = parse_isoform_ph(sysdir)
                    meta_idx.append({"system_id":system_id,"isoform":iso,"pH":ph,"replicate":rep,
                                     "top":str(top),"traj":str(traj)})
                else:
                    log(f"[FAIL] {sysdir}: {msg}")
            except Exception as e:
                log(f"[FAIL] {sysdir}: {e}")

    pd.DataFrame(meta_idx).to_csv(AGG_DIR/"systems_index.csv", index=False)
    log(f"[DONE] Per-system stage: {ok}/{len(systems)} succeeded.")

    # Aggregate and stats
    G, R = aggregate_per_system()
    log(f"[AGG] Global rows: {len(G)} ; Residue rows: {len(R)}")

    for metric in ["mean_H","mean_E","mean_C"]:
        kw_mwu_within_isoform(G, metric, prefix=f"global_{metric}")
        anova_tukey_within_isoform(G, metric, prefix=f"global_{metric}")

    if not R.empty:
        for state in ["H","E","C"]:
            residue_level_stats(R, state)

    if PUBLISH_PLOTS:
        publish_plots(G, R)

    log("# ===== ALL DONE =====")
    log(f"Per-system -> {PER_SYS_DIR}\nAggregated -> {AGG_DIR}\nStats -> {STATS_DIR}\nPlots -> {PLOTS_DIR}")

if __name__ == "__main__":
    main()

