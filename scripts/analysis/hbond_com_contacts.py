#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Purpose:
    Computes:
        - Protein–ligand hydrogen bond interactions
        - Ligand–binding site COM distances
        - Heavy-atom contact analysis

Where to run:
    Run after completion of ligand-bound MD simulations.

Required input:
    Bound trajectory directories containing:
        structure.prmtop
        output.xtc

Outputs:
    - H-bond analysis
    - COM distance plots
    - Contact analysis
    - Summary CSV files
    - Master grid figures

Usage:
    python hbond_com_contacts.py
"""

"""
MASTER grids for bound systems (rows = WT/mutant systems, columns = pH):

  1) Protein↔Ligand H-bond proxy counts (unitless, robust without hydrogens)
  2) Ligand–site COM distance (nm)
  3) Ligand heavy-atom contact counts (unitless; d ≤ cutoff Å)

- Color-blind friendly styling (Okabe–Ito colors)
- SI units on axes (time in ns; distance in nm)
- Clear, global figure-level legends
- Parallelized processing
- Per-system CSVs + quick per-system PNGs
- Publication-friendly figure notes

Outputs (created if missing):
  /media/simulations/pyruvatekinase/analysis/hbond/
      per_system/<rowkey>_pH<pH>/{hbonds_counts.csv,hbonds_top_occupancy.csv,hbonds_time.png}
      hbonds_summary.csv
      HBonds_MASTER_grid.png
  /media/simulations/pyruvatekinase/analysis/com/
      per_system/<rowkey>_pH<pH>/{com_counts.csv,com_time.png}
      com_summary.csv
      COM_MASTER_grid.png
  /media/simulations/pyruvatekinase/analysis/contacts/
      per_system/<rowkey>_pH<pH>/{contacts_counts.csv,contacts_time.png}
      contacts_summary.csv
      Contacts_MASTER_grid.png
"""

import os
import re
import warnings
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ===================== USER SETTINGS =====================
BOUND_DIR  = "/media/simulations/pyruvatekinase/ligand_bound_structure"
OUTROOT_HB = "/media/simulations/pyruvatekinase/analysis/hbond"
OUTROOT_CO = "/media/simulations/pyruvatekinase/analysis/com"
OUTROOT_CT = "/media/simulations/pyruvatekinase/analysis/contacts"

TOPO_NAME  = "structure.prmtop"
TRAJ_NAME  = "output.xtc"

# Analysis stride (analyze every Nth frame)
STRIDE        = 1

# H-bond settings (Å, °)
HB_DIST_MAIN  = 3.5
HB_ANGLE_MAIN = 150.0
USE_PERIODIC  = True
LIG_PREFERRED = "UNL"

# Conservative heavy-atom proxy (if HBA unavailable)
CONSERVATIVE          = False      # True → use 3.2 Å and donors N/O only
HB_DIST_CONSERVATIVE  = 3.2
DONORS_N_ONLY         = True
COUNT_MODE = "atom"   # "atom" (all atom-atom hits) or "residue" (unique residue pairs per frame)

# COM/Contacts settings
BS_DIST_A        = 5.0   # Å — binding-site radius around ligand at frame 0 (protein atoms)
CONTACT_CUTOFF_A = 4.5   # Å — contact cutoff for heavy-atom contacts

# Parallel
MAX_WORKERS = min(20, os.cpu_count() or 4)

# Color-blind friendly palette (Okabe–Ito)
CBLUE   = "#0072B2"
CORANGE = "#E69F00"
CGREEN  = "#009E73"
CRED    = "#D55E00"
CPURPLE = "#CC79A7"
CGRAY   = "#999999"

# Base PDB → Enzyme label
ENZYME_NAME = {"1t5a":"PKM2","3srf":"PKM1","2vgb":"PKR","7frx":"PKL"}

# Rolling mean window (frames) for smooth line in plots
ROLL_WIN = 50
# ========================================================

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

ION_NAMES   = {"NA","K","CL","MG","CA","ZN","MN","CU","FE","CO","F","BR","IOD","CS","SR","LI","RB","SOD","POT"}
WATER_NAMES = {"HOH","WAT","TIP3","SOL","SPC","T3P","T4P"}

def ensure_outdirs():
    for root in (OUTROOT_HB, OUTROOT_CO, OUTROOT_CT):
        os.makedirs(root, exist_ok=True)
        os.makedirs(os.path.join(root, "per_system"), exist_ok=True)

def parse_rowkey_from_folder(folder_name: str):
    """
    Examples:
      1t5a_bound_pH2.0           -> rowkey='1t5a', pH=2.0
      1t5a_P517H_bound_pH7.0     -> rowkey='1t5a_P517H', pH=7.0
    """
    m = re.match(r"^(?P<row>[A-Za-z0-9]+(?:_[A-Za-z0-9]+)?)_bound_pH(?P<pH>\d+(?:\.\d+)?)$", folder_name)
    if not m:
        return None, None
    return m.group("row"), float(m.group("pH"))

def list_bound_systems():
    systems = []
    for name in sorted(os.listdir(BOUND_DIR)):
        rowkey, pH = parse_rowkey_from_folder(name)
        if rowkey is None: 
            continue
        sysdir = os.path.join(BOUND_DIR, name, "prod")
        topo  = os.path.join(sysdir, TOPO_NAME)
        traj  = os.path.join(sysdir, TRAJ_NAME)
        if os.path.isfile(topo) and os.path.isfile(traj):
            systems.append((rowkey, pH, sysdir, topo, traj))
    return systems

def detect_ligand_resname(u, preferred=LIG_PREFERRED):
    try:
        sel = u.select_atoms(f"resname {preferred}")
        if sel.n_atoms > 0: 
            return preferred
    except Exception:
        pass
    # quick auto-detect: first non-protein, non-water/ion residue
    for res in u.residues:
        rn = (res.resname or "").upper()
        if rn in WATER_NAMES or rn in ION_NAMES:
            continue
        if res.atoms.select_atoms("protein").n_atoms > 0:
            continue
        if res.atoms.n_atoms >= 2 and res.atoms.n_atoms <= 400:
            return rn
    return None

def donors_acceptors(prot_sel, lig_sel, conservative=False):
    """Return donor/acceptor atomgroups and cutoff."""
    if conservative:
        D_prot = prot_sel.select_atoms("name N* or name O*")
        A_prot = prot_sel.select_atoms("name N* or name O*")
        D_lig  = lig_sel.select_atoms("name N* or name O*")
        A_lig  = lig_sel.select_atoms("name N* or name O*")
        d_cut  = HB_DIST_CONSERVATIVE
    else:
        D_prot = prot_sel.select_atoms("name N* or name O* or name S*")
        A_prot = prot_sel.select_atoms("name N* or name O*")
        D_lig  = lig_sel.select_atoms("name N* or name O* or name S*")
        A_lig  = lig_sel.select_atoms("name N* or name O*")
        d_cut  = HB_DIST_MAIN
    return D_prot, A_prot, D_lig, A_lig, d_cut

def run_hbond_analysis(u, lig_resname, stride, d_cut, angle_cut):
    """Try MDAnalysis HBA (modern then legacy). Returns DF or empty DF."""
    cols = ["frame","donor_idx","hydrogen_idx","acceptor_idx","distance","angle"]
    try:
        from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis as HBA
        h = HBA(
            universe=u, selection1="protein", selection2=f"resname {lig_resname}",
            distance=d_cut, angle=angle_cut, periodic=True
        )
        h.run(step=stride)
        arr = h.results.hbonds if hasattr(h, "results") else None
        if arr is None:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame(arr, columns=cols)
    except Exception:
        pass
    try:
        from MDAnalysis.analysis.hbonds import HydrogenBondAnalysis as HBA_legacy
        h = HBA_legacy(u, "protein", f"resname {lig_resname}", d_cut, angle_cut)
        h.run(step=stride)
        arr = getattr(h, "results", None)
        if arr is not None and hasattr(arr, "hbonds"):
            arr = arr.hbonds
        elif hasattr(h, "hbonds"):
            arr = h.hbonds
        else:
            arr = None
        if arr is None: 
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(arr, columns=cols[:arr.shape[1]])
        for c in cols[df.shape[1]:]:
            df[c] = np.nan
        return df[cols]
    except Exception:
        return pd.DataFrame(columns=cols)

def hbond_proxy_counts(u, D_prot, A_prot, D_lig, A_lig, d_cut, stride=1, mode="atom"):
    """Heavy-atom distance-only proxy; returns (counts_per_frame, top_pairs_last20%)."""
    from MDAnalysis.lib.distances import distance_array

    analyzed = list(range(0, len(u.trajectory), stride))
    counts = np.zeros(len(analyzed), dtype=int)
    hits = []

    for k, fr in enumerate(analyzed):
        u.trajectory[fr]
        frame_pairs = set()
        c = 0

        if D_prot.n_atoms and A_lig.n_atoms:
            DA = distance_array(D_prot.positions, A_lig.positions)
            di, ai = (DA <= d_cut).nonzero()
            if mode == "atom":
                c += len(di)
                for d_idx, a_idx in zip(di, ai):
                    d = D_prot.atoms[d_idx]; a = A_lig.atoms[a_idx]
                    hits.append((f"{d.resname}{d.resid}:{d.name}→{a.resname}{a.resid}:{a.name}", k))
            else:
                for d_idx, a_idx in zip(di, ai):
                    d = D_prot.atoms[d_idx]; a = A_lig.atoms[a_idx]
                    frame_pairs.add((d.resid, a.resid, d.resname, a.resname))

        if D_lig.n_atoms and A_prot.n_atoms:
            DA = distance_array(D_lig.positions, A_prot.positions)
            di, ai = (DA <= d_cut).nonzero()
            if mode == "atom":
                c += len(di)
                for d_idx, a_idx in zip(di, ai):
                    d = D_lig.atoms[d_idx]; a = A_prot.atoms[a_idx]
                    hits.append((f"{d.resname}{d.resid}:{d.name}→{a.resname}{a.resid}:{a.name}", k))
            else:
                for d_idx, a_idx in zip(di, ai):
                    d = D_lig.atoms[d_idx]; a = A_prot.atoms[a_idx]
                    frame_pairs.add((d.resid, a.resid, d.resname, a.resname))

        if mode == "residue":
            c = len(frame_pairs)
            for (dres, ares, drn, arn) in frame_pairs:
                hits.append((f"{drn}{dres}→{arn}{ares}", k))

        counts[k] = c

    # Top occupancy over last 20% of analyzed frames
    start = int(0.8 * len(analyzed)) if len(analyzed) >= 10 else 0
    window = max(1, len(analyzed) - start)
    cc = Counter([p for (p, k) in hits if k >= start])
    top_pairs = [(p, cnt / window * 100.0) for p, cnt in cc.most_common(10)]
    return counts, top_pairs

def compute_binding_site(u, lig_ag, bs_dist_A=BS_DIST_A):
    """Protein atoms within bs_dist_A (Å) of ligand (frame 0)."""
    u.trajectory[0]
    try:
        site = u.select_atoms(f"protein and around {bs_dist_A} resname {lig_ag.residues.resnames[0]}")
        return site
    except Exception:
        return u.select_atoms("protein")  # fallback: whole protein

def compute_com_and_contacts(u, lig_ag, site_ag, contact_cutoff_A=CONTACT_CUTOFF_A, stride=1):
    """Return (time_ns, com_nm, contacts_count_per_frame)."""
    from MDAnalysis.lib.distances import distance_array
    times_ps, com_nm, contacts = [], [], []
    lig_heavy = lig_ag.select_atoms("not name H*") if lig_ag.n_atoms else lig_ag
    site_heavy = site_ag.select_atoms("not name H*") if site_ag.n_atoms else site_ag

    for ts in u.trajectory[::stride]:
        tps = getattr(ts, "time", None)
        if tps is None:
            dt_ps = getattr(ts, "dt", None) or 1.0
            tps = ts.frame * dt_ps
        times_ps.append(float(tps))

        try:
            d = np.linalg.norm(site_heavy.center_of_mass() - lig_heavy.center_of_mass())
        except Exception:
            d = np.nan
        com_nm.append(d / 10.0)  # Å → nm

        cnt = 0
        if site_heavy.n_atoms and lig_heavy.n_atoms:
            DA = distance_array(lig_heavy.positions, site_heavy.positions)
            cnt = int((DA <= contact_cutoff_A).sum())
        contacts.append(cnt)

    return np.asarray(times_ps) / 1000.0, np.asarray(com_nm), np.asarray(contacts, dtype=int)

def smooth_series(vals, window=ROLL_WIN):
    if vals.size == 0:
        return vals
    w = max(3, min(window, len(vals)))
    s = pd.Series(vals).rolling(window=w, min_periods=1, center=False).mean().to_numpy()
    return s

def analyze_one(args):
    """Worker: compute HBonds, COM, Contacts for a single bound system."""
    rowkey, pH, sysdir, topo, traj = args
    import MDAnalysis as mda

    out_hb = os.path.join(OUTROOT_HB, "per_system", f"{rowkey}_pH{pH:g}")
    out_co = os.path.join(OUTROOT_CO, "per_system", f"{rowkey}_pH{pH:g}")
    out_ct = os.path.join(OUTROOT_CT, "per_system", f"{rowkey}_pH{pH:g}")
    for d in (out_hb, out_co, out_ct):
        os.makedirs(d, exist_ok=True)

    try:
        u = mda.Universe(topo, traj)
    except Exception as e:
        return {"ok": False, "rowkey": rowkey, "pH": pH, "msg": f"load failed: {e}"}

    lig_resname = detect_ligand_resname(u, LIG_PREFERRED)
    if not lig_resname:
        return {"ok": False, "rowkey": rowkey, "pH": pH, "msg": "no ligand detected"}

    prot = u.select_atoms("protein")
    lig  = u.select_atoms(f"resname {lig_resname}")

    # ---------- H-bonds (HBA or heavy-only proxy) ----------
    conservative = bool(CONSERVATIVE)
    D_prot, A_prot, D_lig, A_lig, d_cut = donors_acceptors(prot, lig, conservative=conservative)
    hb_df = run_hbond_analysis(u, lig_resname, STRIDE, d_cut, HB_ANGLE_MAIN)
    method = "HBA" if hb_df is not None and not hb_df.empty else "heavy-only"

    # time base for plotting
    times_ps = []
    for ts in u.trajectory[::STRIDE]:
        tps = getattr(ts, "time", None)
        if tps is None:
            dt_ps = getattr(ts, "dt", None) or 1.0
            tps = ts.frame * dt_ps
        times_ps.append(float(tps))
    time_ns = np.asarray(times_ps) / 1000.0

    if method == "HBA":
        counts_full = np.zeros(int(hb_df["frame"].max()) + 1, dtype=int)
        for fr in hb_df["frame"].astype(int):
            if fr >= 0 and fr < len(counts_full):
                counts_full[fr] += 1
        counts = np.zeros_like(time_ns, dtype=int)
        for i in range(len(time_ns)):
            abs_fr = i * STRIDE
            if abs_fr < len(counts_full):
                counts[i] = counts_full[abs_fr]
        # top pairs over last 20% (by donor/acceptor indices)
        start_abs = int(0.8 * (len(time_ns)-1) * STRIDE) if len(time_ns) >= 10 else 0
        pairs = []
        for _, row in hb_df.iterrows():
            fr = int(row["frame"])
            if fr < start_abs:
                continue
            try:
                d = u.atoms[int(row["donor_idx"])]
                a = u.atoms[int(row["acceptor_idx"])]
                pairs.append(f"{d.resname}{d.resid}:{d.name}→{a.resname}{a.resid}:{a.name}")
            except Exception:
                pass
        cc = Counter(pairs)
        denom = max(1, len(range(start_abs, (len(time_ns)-1)*STRIDE+1, STRIDE)))
        top_pairs = [(p, 100.0 * c / denom) for p, c in cc.most_common(10)]
    else:
        counts, top_pairs = hbond_proxy_counts(u, D_prot, A_prot, D_lig, A_lig, d_cut, stride=STRIDE, mode=COUNT_MODE)

    hb_ma = smooth_series(counts, window=ROLL_WIN)
    # Save per-system HB csv + png
    hb_csv = os.path.join(out_hb, "hbonds_counts.csv")
    pd.DataFrame({"time_ns": time_ns, "count": counts, "count_ma": hb_ma}).to_csv(hb_csv, index=False)
    occ_csv = os.path.join(out_hb, "hbonds_top_occupancy.csv")
    (pd.DataFrame(top_pairs, columns=["pair","occupancy_percent"]) if top_pairs else
     pd.DataFrame(columns=["pair","occupancy_percent"])).to_csv(occ_csv, index=False)
    # Quick per-system HB PNG
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.plot(time_ns, counts, lw=1.0, color=CBLUE, label="Raw (unitless)")
    ax.plot(time_ns, hb_ma, lw=1.6, linestyle="--", color=CORANGE, label="Running mean")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("H-bond proxy (count)")
    base_root = rowkey.split("_")[0].lower()
    enz = ENZYME_NAME.get(base_root, rowkey)
    mut = rowkey[len(base_root):].lstrip("_")
    title_suffix = f"{enz} {mut}" if mut else f"{enz} WT"
    ax.set_title(f"{rowkey} ({title_suffix}) — pH {int(pH) if float(pH).is_integer() else pH}", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.text(0.01, 0.02, f"{method}, d≤{d_cut:.1f} Å, mode={COUNT_MODE}", transform=ax.transAxes, fontsize=8, color=CGRAY)
    fig.tight_layout()
    hb_png = os.path.join(out_hb, "hbonds_time.png")
    fig.savefig(hb_png, dpi=300); plt.close(fig)

    # ---------- COM distance + Contacts ----------
    site = compute_binding_site(u, lig, bs_dist_A=BS_DIST_A)
    t_ns, com_nm, contacts = compute_com_and_contacts(u, lig, site, contact_cutoff_A=CONTACT_CUTOFF_A, stride=STRIDE)
    com_ma = smooth_series(com_nm, window=ROLL_WIN)
    ct_ma  = smooth_series(contacts, window=ROLL_WIN)

    # Per-system COM save
    com_csv = os.path.join(out_co, "com_counts.csv")
    pd.DataFrame({"time_ns": t_ns, "com_nm": com_nm, "com_nm_ma": com_ma}).to_csv(com_csv, index=False)
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.plot(t_ns, com_nm, lw=1.0, color=CGREEN, label="Raw (nm)")
    ax.plot(t_ns, com_ma, lw=1.6, linestyle="--", color=CPURPLE, label="Running mean")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Ligand–site COM distance (nm)")
    ax.set_title(f"{rowkey} ({title_suffix}) — pH {int(pH) if float(pH).is_integer() else pH}", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.text(0.01, 0.02, f"Binding site: protein within {BS_DIST_A:.1f} Å of ligand (frame 0)", transform=ax.transAxes, fontsize=8, color=CGRAY)
    fig.tight_layout()
    com_png = os.path.join(out_co, "com_time.png")
    fig.savefig(com_png, dpi=300); plt.close(fig)

    # Per-system Contacts save
    ct_csv = os.path.join(out_ct, "contacts_counts.csv")
    pd.DataFrame({"time_ns": t_ns, "contacts": contacts, "contacts_ma": ct_ma}).to_csv(ct_csv, index=False)
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.plot(t_ns, contacts, lw=1.0, color=CRED, label="Raw (unitless)")
    ax.plot(t_ns, ct_ma, lw=1.6, linestyle="--", color=CBLUE, label="Running mean")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel(f"Ligand heavy-atom contacts (count)\n(d ≤ {CONTACT_CUTOFF_A:.1f} Å)")
    ax.set_title(f"{rowkey} ({title_suffix}) — pH {int(pH) if float(pH).is_integer() else pH}", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.text(0.01, 0.02, "Atoms without H; protein site heavy atoms vs ligand heavy atoms", transform=ax.transAxes, fontsize=8, color=CGRAY)
    fig.tight_layout()
    ct_png = os.path.join(out_ct, "contacts_time.png")
    fig.savefig(ct_png, dpi=300); plt.close(fig)

    return {
        "ok": True,
        "rowkey": rowkey,
        "pH": pH,
        "ligand": lig_resname,
        # HB summary
        "hb_method": method,
        "hb_conservative": conservative,
        "hb_count_mode": COUNT_MODE,
        "hb_d_cut_A": d_cut,
        "hb_mean": float(np.nanmean(counts)) if counts.size else 0.0,
        "hb_max": int(np.nanmax(counts)) if counts.size else 0,
        "hb_csv": hb_csv,
        "hb_png": hb_png,
        "hb_occ_csv": occ_csv,
        # COM summary
        "com_mean_nm": float(np.nanmean(com_nm)) if com_nm.size else np.nan,
        "com_min_nm": float(np.nanmin(com_nm)) if com_nm.size else np.nan,
        "com_csv": com_csv,
        "com_png": com_png,
        # Contacts summary
        "ct_mean": float(np.nanmean(contacts)) if contacts.size else 0.0,
        "ct_max": int(np.nanmax(contacts)) if contacts.size else 0,
        "ct_csv": ct_csv,
        "ct_png": ct_png,
    }

def build_summary(results, metric: str):
    rows = {}
    for r in results:
        if not r.get("ok"):
            continue
        key = (r["rowkey"], r["pH"])
        rows[key] = r
    out = []
    for (_, _), r in rows.items():
        base_root = r["rowkey"].split("_")[0].lower()
        enz = ENZYME_NAME.get(base_root, r["rowkey"])
        mut = r["rowkey"][len(base_root):].lstrip("_")
        enzyme_label = f"{enz} {mut}" if mut else f"{enz} WT"

        row = {
            "rowkey": r["rowkey"],
            "enzyme": enzyme_label,
            "pH": r["pH"],
            "ligand": r["ligand"],
        }
        if metric == "hbond":
            row.update({
                "method": r["hb_method"],
                "conservative": r["hb_conservative"],
                "count_mode": r["hb_count_mode"],
                "d_cut_A": r["hb_d_cut_A"],
                "mean_count": r["hb_mean"],
                "max_count": r["hb_max"],
                "counts_csv": r["hb_csv"],
                "occupancy_csv": r["hb_occ_csv"],
                "plot_png": r["hb_png"],
            })
        elif metric == "com":
            row.update({
                "mean_nm": r["com_mean_nm"],
                "min_nm": r["com_min_nm"],
                "counts_csv": r["com_csv"],
                "plot_png": r["com_png"],
            })
        elif metric == "contacts":
            row.update({
                "mean_count": r["ct_mean"],
                "max_count": r["ct_max"],
                "counts_csv": r["ct_csv"],
                "plot_png": r["ct_png"],
            })
        out.append(row)

    df = pd.DataFrame(out).sort_values(["rowkey","pH"])
    return df

def master_grid_plot(summary: pd.DataFrame, metric: str):
    if summary.empty:
        print(f"[WARN] No data to plot for {metric}.")
        return

    rowkeys = list(dict.fromkeys(summary["rowkey"]))
    pH_vals = sorted(summary["pH"].unique())
    nrows, ncols = len(rowkeys), len(pH_vals)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8*ncols, 2.9*nrows), squeeze=False, sharex=True, sharey=False)

    for i, rk in enumerate(rowkeys):
        sub = summary[summary["rowkey"] == rk]
        base_root = rk.split("_")[0].lower()
        enz = ENZYME_NAME.get(base_root, rk)
        mut = rk[len(base_root):].lstrip("_")
        rowlabel = f"{rk} ({enz} {'WT' if not mut else mut})"

        for j, ph in enumerate(pH_vals):
            ax = axes[i][j]
            s = sub[sub["pH"] == ph]
            if len(s) == 0:
                ax.axis("off")
                continue
            rec = s.iloc[0]
            df = pd.read_csv(rec["counts_csv"])

            if metric == "hbond":
                ax.plot(df["time_ns"], df["count"], lw=0.9, color=CBLUE, label="Raw")
                ax.plot(df["time_ns"], df["count_ma"], lw=1.5, linestyle="--", color=CORANGE, label="Running mean")
                if j == 0:
                    ax.set_ylabel(f"{rowlabel}\nH-bond proxy (count)", fontsize=9)
                note = f"{rec['method']}, d≤{rec['d_cut_A']:.1f} Å, mode={rec['count_mode']}"
            elif metric == "com":
                ax.plot(df["time_ns"], df["com_nm"], lw=0.9, color=CGREEN, label="Raw")
                ax.plot(df["time_ns"], df["com_nm_ma"], lw=1.5, linestyle="--", color=CPURPLE, label="Running mean")
                if j == 0:
                    ax.set_ylabel(f"{rowlabel}\nCOM distance (nm)", fontsize=9)
                note = f"Site: protein within {BS_DIST_A:.1f} Å of ligand (frame 0)"
            elif metric == "contacts":
                ax.plot(df["time_ns"], df["contacts"], lw=0.9, color=CRED, label="Raw")
                ax.plot(df["time_ns"], df["contacts_ma"], lw=1.5, linestyle="--", color=CBLUE, label="Running mean")
                if j == 0:
                    ax.set_ylabel(f"{rowlabel}\nContacts (count)", fontsize=9)
                note = f"Ligand heavy atoms vs site heavy atoms; d≤{CONTACT_CUTOFF_A:.1f} Å"

            if i == 0:
                ax.set_title(f"pH {int(ph) if float(ph).is_integer() else ph}", fontsize=11)
            if i == nrows - 1:
                ax.set_xlabel("Time (ns)")
            ax.grid(True, alpha=0.3)
            ax.text(0.01, 0.02, note, transform=ax.transAxes, fontsize=7, color=CGRAY)

    # Figure-level legend
    if metric == "hbond":
        handles = [
            plt.Line2D([0], [0], color=CBLUE, lw=1.2, label="Raw (unitless)"),
            plt.Line2D([0], [0], color=CORANGE, lw=1.8, linestyle="--", label="Running mean"),
        ]
        supt = "MASTER GRID — Protein↔Ligand H-bond Proxy (Rows: systems; Cols: pH)"
        foot = ("H-bond proxy uses heavy-atom distance only when hydrogens/bonds are absent; "
                "counts are unitless. If available, HBA (distance≤%.1f Å, angle≥%.0f°) is used. "
                "Lines are color-blind friendly." % (HB_DIST_MAIN, HB_ANGLE_MAIN))
        out_png = os.path.join(OUTROOT_HB, "HBonds_MASTER_grid.png")
    elif metric == "com":
        handles = [
            plt.Line2D([0], [0], color=CGREEN, lw=1.2, label="Raw (nm)"),
            plt.Line2D([0], [0], color=CPURPLE, lw=1.8, linestyle="--", label="Running mean"),
        ]
        supt = "MASTER GRID — Ligand–Site COM Distance (Rows: systems; Cols: pH)"
        foot = ("COM distance between ligand and protein binding site (defined as protein atoms within "
                f"{BS_DIST_A:.1f} Å of ligand at frame 0). Distance shown in nm. Color-blind friendly.")
        out_png = os.path.join(OUTROOT_CO, "COM_MASTER_grid.png")
    else:  # contacts
        handles = [
            plt.Line2D([0], [0], color=CRED, lw=1.2, label="Raw (unitless)"),
            plt.Line2D([0], [0], color=CBLUE, lw=1.8, linestyle="--", label="Running mean"),
        ]
        supt = "MASTER GRID — Ligand Heavy-Atom Contacts (Rows: systems; Cols: pH)"
        foot = (f"Contact = any ligand heavy atom within ≤{CONTACT_CUTOFF_A:.1f} Å of a binding-site heavy atom; "
                "counts are unitless. Color-blind friendly.")
        out_png = os.path.join(OUTROOT_CT, "Contacts_MASTER_grid.png")

    fig = axes[0][0].get_figure()
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, 0.01, foot, fontsize=9, color=CGRAY)
    fig.suptitle(supt, y=1.06, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0.03, 1, 0.98])
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Master grid saved: {out_png}")

def main():
    ensure_outdirs()
    systems = list_bound_systems()
    if not systems:
        print("[WARN] No bound systems found.")
        return

    print(f"[INFO] Found {len(systems)} bound systems. Running with {MAX_WORKERS} workers…")
    results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        fut2args = {ex.submit(analyze_one, s): s for s in systems}
        for fut in as_completed(fut2args):
            rowkey, pH, *_ = fut2args[fut]
            try:
                r = fut.result()
                results.append(r)
                if r.get("ok"):
                    print(f"[OK] {rowkey} pH{pH:g}: HB(mean={r['hb_mean']:.2f},max={r['hb_max']}), "
                          f"COM(mean={r['com_mean_nm']:.3f} nm,min={r['com_min_nm']:.3f} nm), "
                          f"CT(mean={r['ct_mean']:.1f},max={r['ct_max']})")
                else:
                    print(f"[SKIP] {rowkey} pH{pH:g}: {r.get('msg')}")
            except Exception as e:
                print(f"[ERR]  {rowkey} pH{pH:g}: {e}")

    # Build summaries and save
    hb_summary = build_summary(results, metric="hbond")
    co_summary = build_summary(results, metric="com")
    ct_summary = build_summary(results, metric="contacts")

    if not hb_summary.empty:
        hb_csv = os.path.join(OUTROOT_HB, "hbonds_summary.csv")
        hb_summary.to_csv(hb_csv, index=False)
        print(f"[OK] HB summary: {hb_csv}")
        master_grid_plot(hb_summary, metric="hbond")
    else:
        print("[WARN] No HB data summarized.")

    if not co_summary.empty:
        co_csv = os.path.join(OUTROOT_CO, "com_summary.csv")
        co_summary.to_csv(co_csv, index=False)
        print(f"[OK] COM summary: {co_csv}")
        master_grid_plot(co_summary, metric="com")
    else:
        print("[WARN] No COM data summarized.")

    if not ct_summary.empty:
        ct_csv = os.path.join(OUTROOT_CT, "contacts_summary.csv")
        ct_summary.to_csv(ct_csv, index=False)
        print(f"[OK] Contacts summary: {ct_csv}")
        master_grid_plot(ct_summary, metric="contacts")
    else:
        print("[WARN] No Contacts data summarized.")

if __name__ == "__main__":
    main()

