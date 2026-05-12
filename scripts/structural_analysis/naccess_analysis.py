#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Purpose:
    Performs NACCESS-based solvent accessibility analysis
    for pyruvate kinase isoforms.

Features analyzed:
    - Core vs non-core residues
    - Solvent accessibility
    - Buried surface area (BSA)
    - Ligand-contact regions
    - Residue-class composition
    - Distance-to-ligand analysis

Definitions:
    Core residues:
        absASA < 5 Å²

    Non-core residues:
        absASA ≥ 5 Å²

Ligand-contact classification:
    - Contact: ≤ 4 Å
    - Near: 4–8 Å
    - Far: > 8 Å

Where to run:
    Run inside the directory containing:
        *.asa
        *_bound.asa
        *_bound.pdb

Required inputs:
    NACCESS-generated ASA files
    Bound PDB structures

Outputs:
    - Core/non-core statistics
    - Residue accessibility summaries
    - Buried surface area tables
    - Ligand-distance analyses
    - Publication-ready multi-panel figures

Generated files:
    nacc_summary.csv
    nacc_composition_protein.csv
    nacc_composition_noncore.csv
    nacc_fig_full.png
    nacc_fig_full.svg

Usage:
    python naccess_analysis.py

Dependencies:
    NumPy
    Pandas
    Matplotlib
    SciPy
"""
"""
NACCESS core/non-core + ligand distance analysis (ASA-only, 5 Å² rule).

All quantities (core classification, composition, BSA) are derived
from .asa files only. Exposure is defined purely by absolute ASA:

  - Core (buried):      absASA < 5.0 Å²
  - Non-core (exposed): absASA ≥ 5.0 Å²

Ligand contact is computed from bound PDB coordinates (protein + ligand):

  - Ligand resnames: FBP, ADP, PEP   (can be edited)
  - For each protein residue, the minimum heavy-atom distance
    to any ligand atom is computed.
  - Region classification:
      contact: d_min ≤ 4.0 Å
      near:    4.0 < d_min ≤ 8.0 Å
      far:     d_min  > 8.0 Å

Residue-level BSA table includes:
  - asa_unbound, asa_bound, bsa, bsa_pct
  - min_dist_to_ligand, region
  - interface_like (contact + BSA > 1 Å² + non-core in unbound)

Single multi-panel figure (A–F)
-------------------------------
Saved as nacc_fig_full.[png/svg]

Row 1: A–B   core/non-core counts and exposure
Row 2: C–D   residue-class composition (protein / non-core)
Row 3: E–F   distance distribution and BSA vs distance (core vs non-core)
"""

from pathlib import Path
import re
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

# ---------- optional stats ----------
try:
    from scipy.stats import chi2_contingency, chisquare, fisher_exact
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False

# ================== CONFIG ==================
DATA_DIR = Path(".")
CORE_ABS_ASA_THRESH = 5.0      # absASA threshold for “core/buried” in Å²
ONLY_CANONICAL = True

# ligand distance config
LIGAND_RESNAMES = {"FBP", "ADP", "PEP"}   # edit if needed
CONTACT_CUTOFF = 4.0   # Å
NEAR_CUTOFF    = 8.0   # Å

# distance/BSA figure threshold
BSA_ABS_THRESH_FOR_DIST = 1.0  # Å²; only residues with |BSA| >= this enter distance panels

# isoform labels & order (canonical)
ISO_LABELS = {
    "7frx": "PKL (7FRX)",
    "2vgb": "PKR (2VGB)",
    "3srf": "PKM1 (3SRF)",
    "1t5a": "PKM2 (1T5A)",
}
CANON_ORDER = ["7frx","2vgb","3srf","1t5a"]

AA3_TO_1 = {
    "ALA":"A","VAL":"V","LEU":"L","ILE":"I","MET":"M","PHE":"F","TRP":"W","PRO":"P","GLY":"G",
    "SER":"S","THR":"T","TYR":"Y","CYS":"C","ASN":"N","GLN":"Q","ASP":"D","GLU":"E","HIS":"H",
    "LYS":"K","ARG":"R"
}

# residue-class colors
RESCLASS_COLORS = {
    "Nonpolar": "#6BA292",
    "Polar": "#A2C1D1",
    "Positively Charged": "#CE6DBD",
    "Negatively Charged": "#E45756",
}
CLASS_ORDER = ["Nonpolar","Polar","Positively Charged","Negatively Charged"]

# exposure categories (based only on absASA)
EXPOSURE_CLASSES = ["Core", "Non-core"]
EXPOSURE_COLORS = {
    "Core": "#8C564B",         # brownish
    "Non-core": "#F58518",     # orange-ish
}

# basic colors
COLOR_PROTEIN = "#4C78A8"
COLOR_CORE    = "#8C564B"

# outputs
OUT_SUMMARY_CSV       = Path("nacc_summary.csv")
OUT_COMPOSITION_PROT  = Path("nacc_composition_protein.csv")
OUT_COMPOSITION_NONC  = Path("nacc_composition_noncore.csv")
OUT_BSA_RES_TXT       = Path("bsa_curated.txt")
OUT_BSA_ATOM_TXT      = Path("bsa_atomwise_curated.txt")
OUT_STATS_TXT         = Path("nacc_stats.txt")

OUT_FIG_FULL_PNG      = Path("nacc_fig_full.png")
OUT_FIG_FULL_SVG      = Path("nacc_fig_full.svg")

# ================== IO HELPERS ==================
def find_pairs(datadir: Path, only_canonical=True):
    """
    Detect pairs:
      <base>.asa       (unbound)
      <base>_bound.asa (bound)
    Bound PDBs are expected as <base>_bound.pdb for distance to ligand.
    """
    seen = {}
    for p in datadir.glob("*.asa"):
        stem = p.stem.lower()
        if stem.endswith("_bound"):
            base = stem[:-6]
            seen.setdefault(base, {})["bound_asa"] = p
        else:
            base = stem
            seen.setdefault(base, {})["unbound_asa"] = p

    pairs = []
    for base, d in seen.items():
        if {"unbound_asa", "bound_asa"} <= d.keys():
            if only_canonical and base not in ISO_LABELS:
                continue
            pairs.append((base, ISO_LABELS.get(base, base), d["unbound_asa"], d["bound_asa"]))

    pairs.sort(key=lambda t: CANON_ORDER.index(t[0]) if t[0] in CANON_ORDER else 999)
    return pairs


def parse_asa(path: Path):
    """
    Robust .asa parser: sums ASA by residue and atom (from RES and/or ATOM blocks).

    Returns
    -------
    resASA : dict[(chain,resnum,resname)] -> absASA (Å²)
    atomASA : dict[(chain,resnum,resname,atom)] -> absASA (Å²)
    rsa_rows : list of dicts with keys:
        - chain
        - resnum
        - resname
        - absASA (Å²)
    """
    resASA = defaultdict(float)
    atomASA = {}

    with path.open() as fh:
        for line in fh:
            if line.startswith("RES"):
                parts = line.split()
                if len(parts) < 5:
                    continue
                resname = parts[1].upper()
                chain = parts[2]
                try:
                    resnum = int(re.sub(r"[^\d\-]", "", parts[3]))
                    abs_asa = float(parts[4])  # absolute ASA
                except Exception:
                    continue
                key = (chain, resnum, resname)
                resASA[key] += abs_asa

            elif line.startswith("ATOM"):
                parts = line.split()
                if len(parts) < 11:
                    continue
                atom = parts[2]
                resname = parts[3].upper()
                chain = parts[4]
                try:
                    resnum = int(re.sub(r"[^\d\-]", "", parts[5]))
                    abs_asa = float(parts[-2])   # ASA is second-to-last column
                except Exception:
                    continue

                atomASA[(chain, resnum, resname, atom)] = abs_asa
                resASA[(chain, resnum, resname)] += abs_asa

    rsa_rows = []
    for (chain, resnum, resname), abs_asa in resASA.items():
        rsa_rows.append({
            "chain": chain,
            "resnum": resnum,
            "resname": resname,
            "absASA": abs_asa,
        })

    rsa_rows.sort(key=lambda r: (r["chain"], r["resnum"]))
    return resASA, atomASA, rsa_rows


# ============ PDB DISTANCE TO LIGAND ============
def parse_pdb_atoms(path: Path):
    atoms = []
    if not path.exists():
        return atoms

    with path.open() as fh:
        for line in fh:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            record = line[0:6].strip()
            atom   = line[12:16].strip()
            resname= line[17:20].strip()
            chain  = line[21].strip()
            try:
                resnum = int(line[22:26])
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            atoms.append({
                "record": record,
                "atom": atom,
                "resname": resname,
                "chain": chain,
                "resnum": resnum,
                "x": x, "y": y, "z": z,
            })
    return atoms


def compute_residue_ligand_distances(pdb_file: Path, ligand_resnames):
    """
    Compute min distance from each protein residue to any ligand atom.
    Returns:
      df_res: DataFrame with columns
        chain, resnum, resname, min_dist_to_ligand, region
    If ligand not found or pdb missing, returns empty DataFrame.
    """
    atoms = parse_pdb_atoms(pdb_file)
    if not atoms:
        return pd.DataFrame(columns=["chain","resnum","resname","min_dist_to_ligand","region"])

    prot_atoms = [a for a in atoms if a["resname"] not in ligand_resnames]
    lig_atoms  = [a for a in atoms if a["resname"] in  ligand_resnames]

    if not lig_atoms:
        return pd.DataFrame(columns=["chain","resnum","resname","min_dist_to_ligand","region"])

    prot_coords = np.array([[a["x"], a["y"], a["z"]] for a in prot_atoms])
    lig_coords  = np.array([[a["x"], a["y"], a["z"]] for a in lig_atoms])

    diff = prot_coords[:, None, :] - lig_coords[None, :, :]
    dist2 = np.sum(diff**2, axis=2)
    dmin = np.sqrt(np.min(dist2, axis=1))

    res_min = {}
    for a, d in zip(prot_atoms, dmin):
        key = (a["chain"], a["resnum"], a["resname"])
        if key not in res_min or d < res_min[key]:
            res_min[key] = float(d)

    res_rows = []
    for (chain, resnum, resname), d in sorted(res_min.items()):
        if d <= CONTACT_CUTOFF:
            region = "contact"
        elif d <= NEAR_CUTOFF:
            region = "near"
        else:
            region = "far"
        res_rows.append({
            "chain": chain,
            "resnum": resnum,
            "resname": resname,
            "min_dist_to_ligand": d,
            "region": region,
        })

    return pd.DataFrame(res_rows)


# ============ BSA HELPERS ============
def compute_bsa_residue(unbound_resASA, bound_resASA):
    rows = []
    keys = set(unbound_resASA.keys()) | set(bound_resASA.keys())
    for k in sorted(keys):
        asa_u = float(unbound_resASA.get(k, 0.0))
        asa_b = float(bound_resASA.get(k, 0.0))
        bsa = asa_u - asa_b
        bsa_pct = (bsa / asa_u * 100.0) if asa_u > 1e-9 else 0.0
        chain, resnum, resname = k
        rows.append({
            "chain": chain,
            "resnum": resnum,
            "resname": resname,
            "asa_unbound": asa_u,
            "asa_bound": asa_b,
            "bsa": bsa,
            "bsa_pct": bsa_pct
        })
    cols = ["chain","resnum","resname","asa_unbound","asa_bound","bsa","bsa_pct"]
    return pd.DataFrame(rows, columns=cols)


def compute_bsa_atom(unbound_atomASA, bound_atomASA):
    rows = []
    keys = set(unbound_atomASA.keys()) | set(bound_atomASA.keys())
    for k in sorted(keys):
        asa_u = float(unbound_atomASA.get(k, 0.0))
        asa_b = float(bound_atomASA.get(k, 0.0))
        bsa = asa_u - asa_b
        bsa_pct = (bsa / asa_u * 100.0) if asa_u > 1e-9 else 0.0
        chain, resnum, resname, atom = k
        rows.append({
            "chain": chain,
            "resnum": resnum,
            "resname": resname,
            "atom": atom,
            "asa_unbound": asa_u,
            "asa_bound": asa_b,
            "bsa": bsa,
            "bsa_pct": bsa_pct
        })
    cols = ["chain","resnum","resname","atom","asa_unbound","asa_bound","bsa","bsa_pct"]
    return pd.DataFrame(rows, columns=cols)

# ============== RESIDUE CLASSES & SUMMARY ==============
def residue_class(aa1: str):
    if aa1 in {"A","V","L","I","M","F","W","P","G"}: return "Nonpolar"
    if aa1 in {"S","T","N","Q","C","Y"}:             return "Polar"
    if aa1 in {"H","K","R"}:                         return "Positively Charged"
    if aa1 in {"D","E"}:                             return "Negatively Charged"
    return None


def summarize_composition(label, rsa_rows):
    if not rsa_rows:
        return {
            "Isoform": label,
            "TotalResidues": 0,
            "CoreResidues": 0,
            "NonCoreResidues": 0,
            "FracCorePct": 0.0,
            "FracNonCorePct": 0.0,
            "ProteinPct": {k: 0.0 for k in CLASS_ORDER},
            "NonCorePct": {k: 0.0 for k in CLASS_ORDER},
            "ExposurePct": {"Core": 0.0, "Non-core": 0.0},
        }

    chains = Counter(r["chain"] for r in rsa_rows)
    main = chains.most_common(1)[0][0]
    sub = [r for r in rsa_rows if r["chain"] == main]
    sub.sort(key=lambda r: r["resnum"])

    total = len(sub)
    core = [r for r in sub if r["absASA"] < CORE_ABS_ASA_THRESH]
    noncore = [r for r in sub if r["absASA"] >= CORE_ABS_ASA_THRESH]

    n_core = len(core)
    n_noncore = len(noncore)

    prot_counts = Counter(residue_class(AA3_TO_1.get(r["resname"], "X")) for r in sub)
    noncore_counts = Counter(residue_class(AA3_TO_1.get(r["resname"], "X")) for r in noncore)
    for k in CLASS_ORDER:
        prot_counts.setdefault(k, 0)
        noncore_counts.setdefault(k, 0)

    prot_pct    = {k: (prot_counts[k]    / total     * 100.0 if total     else 0.0)
                   for k in CLASS_ORDER}
    noncore_pct = {k: (noncore_counts[k] / n_noncore * 100.0 if n_noncore else 0.0)
                   for k in CLASS_ORDER}

    frac_core    = (n_core    / total * 100.0) if total else 0.0
    frac_noncore = (n_noncore / total * 100.0) if total else 0.0

    exposure_pct = {"Core": frac_core, "Non-core": frac_noncore}

    return {
        "Isoform": label,
        "TotalResidues": total,
        "CoreResidues": n_core,
        "NonCoreResidues": n_noncore,
        "FracCorePct": frac_core,
        "FracNonCorePct": frac_noncore,
        "ProteinPct": prot_pct,
        "NonCorePct": noncore_pct,
        "ExposurePct": exposure_pct,
    }

# ================== STATS ==================
def bh_fdr(pvals):
    p = np.asarray(pvals, float); n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranks = np.empty(n, int); ranks[order] = np.arange(1, n + 1)
    q = p * n / ranks
    qs = q[order]
    for i in range(n-2, -1, -1):
        qs[i] = min(qs[i], qs[i+1])
    q[order] = qs
    return np.clip(q, 0, 1)

def significance_symbol(q):
    if q < 1e-3: return "***"
    if q < 1e-2: return "**"
    if q < 0.05: return "*"
    return "ns"

# ================ FULL MULTI-PANEL FIGURE =================
def annotate_stacked(ax, mat, labels):
    bottom = np.zeros(len(labels))
    for j, cls in enumerate(CLASS_ORDER):
        vals = mat[:, j]
        ax.bar(np.arange(len(labels)), vals, bottom=bottom,
               color=RESCLASS_COLORS[cls], edgecolor="white", width=0.55)
        for i in range(len(labels)):
            h = vals[i]
            if h >= 6:
                ax.text(i, bottom[i] + h/2, f"{h:.0f}%", ha="center", va="center", fontsize=8.5)
        bottom += vals

def plot_full_figure(
    summaries, stats_lines, q_enrich, charged_noncore_pct,
    gof_pvals, df_bsa_res_all
):
    labels = [s["Isoform"] for s in summaries]
    totals = [s["TotalResidues"] for s in summaries]
    core_counts = [s["CoreResidues"] for s in summaries]

    exposure_mat = np.array([
        [s["ExposurePct"]["Core"],
         s["ExposurePct"]["Non-core"]]
        for s in summaries
    ])

    prot_mat = np.array([[s["ProteinPct"][k]    for k in CLASS_ORDER] for s in summaries])
    noncore_mat = np.array([[s["NonCorePct"][k] for k in CLASS_ORDER] for s in summaries])

    # for distance/BSA panels
    df = df_bsa_res_all.copy()
    df = df[np.isfinite(df["min_dist_to_ligand"])]
    df = df[df["bsa"].abs() >= BSA_ABS_THRESH_FOR_DIST]
    if not df.empty:
        df["core_class"] = np.where(df["asa_unbound"] < CORE_ABS_ASA_THRESH,
                                    "Core", "Non-core")

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 7,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    })

    fig = plt.figure(figsize=(9.0, 9.5))
    gs = GridSpec(3, 2, height_ratios=[1.0, 1.0, 0.95],
                  hspace=0.65, wspace=0.40, figure=fig)
    axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0]); axD = fig.add_subplot(gs[1, 1])
    axE = fig.add_subplot(gs[2, 0]); axF = fig.add_subplot(gs[2, 1])

    x = np.arange(len(labels))
    w = 0.35

    # ----- A: total vs core -----
    axA.bar(x - w/2, totals,      w, color=COLOR_PROTEIN, label="All residues")
    axA.bar(x + w/2, core_counts, w, color=COLOR_CORE,    label="Core (absASA < 5 Å²)")
    axA.set_title("Total Residues vs Core")
    axA.set_ylabel("Count")
    axA.set_xticks(x)
    axA.set_xticklabels(labels, rotation=12)

    # ----- B: exposure -----
    bottom = np.zeros(len(labels))
    for j, cls in enumerate(EXPOSURE_CLASSES):
        vals = exposure_mat[:, j]
        axB.bar(x, vals, bottom=bottom,
                color=EXPOSURE_COLORS[cls], edgecolor="white", width=0.55)
        for i in range(len(labels)):
            h = vals[i]
            if h >= 5:
                axB.text(i, bottom[i] + h/2, f"{h:.0f}%",
                         ha="center", va="center", fontsize=8.5)
        bottom += vals
    axB.set_title("Exposure Categories (Core vs Non-core)")
    axB.set_ylabel("Percent of residues")
    axB.set_ylim(0, 100)
    axB.set_xticks(x)
    axB.set_xticklabels(labels, rotation=12)

    # ----- C: protein composition -----
    annotate_stacked(axC, prot_mat, labels)
    axC.set_title("Composition — Protein (%)")
    axC.set_ylabel("Percent")
    axC.set_ylim(0, 100)
    axC.set_xticks(x)
    axC.set_xticklabels(labels, rotation=12)
    for i, p in enumerate(gof_pvals):
        if not np.isnan(p):
            axC.text(i, 2.5, f"$\\chi^2$ p={p:.3f}",
                     ha="center", va="bottom", fontsize=8.5, color="#555555")

    # ----- D: non-core composition -----
    annotate_stacked(axD, noncore_mat, labels)
    axD.set_title("Composition — Non-core (%)")
    axD.set_ylabel("Percent")
    axD.set_ylim(0, 112)
    axD.set_xticks(x)
    axD.set_xticklabels(labels, rotation=12)
    for i, pct in enumerate(charged_noncore_pct):
        chip = f"{pct:.1f}%"
        star = "ns" if np.isnan(q_enrich[i]) else significance_symbol(q_enrich[i])
        axD.text(i, 103.0, f"{chip} {star}",
                 ha="center", va="center", fontsize=8.5,
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#C0C0C0"))

    # ----- E: distance histogram -----
    if df.empty:
        axE.text(0.5, 0.5,
                 f"No residues with |BSA| ≥ {BSA_ABS_THRESH_FOR_DIST:.1f} Å²\n"
                 "and finite distance to ligand.",
                 ha="center", va="center", fontsize=10)
        axE.set_axis_off()
    else:
        bins = np.arange(
            0,
            max(16, df["min_dist_to_ligand"].max() + 1),
            1.0
        )
        axE.hist(df["min_dist_to_ligand"], bins=bins,
                 edgecolor="black", alpha=0.75)
        axE.axvline(CONTACT_CUTOFF, color="black", linestyle="--", linewidth=1)
        axE.axvline(NEAR_CUTOFF,    color="black", linestyle=":",  linewidth=1)
        ymax = axE.get_ylim()[1]
        axE.text(CONTACT_CUTOFF, ymax*0.96, "4 Å",
                 ha="center", va="top", fontsize=8)
        axE.text(NEAR_CUTOFF, ymax*0.96, "8 Å",
                 ha="center", va="top", fontsize=8)

        axE.set_xlabel("Min distance to ligand (Å)")
        axE.set_ylabel(f"Residues (|BSA| ≥ {BSA_ABS_THRESH_FOR_DIST:.1f} Å²)")
        axE.set_title("Distance distribution to ligand")

    # ----- F: BSA vs distance -----
    if df.empty:
        axF.set_axis_off()
    else:
        for cls, color in [("Core", COLOR_CORE),
                           ("Non-core", EXPOSURE_COLORS["Non-core"])]:
            sub = df[df["core_class"] == cls]
            if sub.empty:
                continue
            axF.scatter(sub["min_dist_to_ligand"], sub["bsa"],
                        s=16, alpha=0.8, label=cls, color=color, edgecolors="none")

        axF.axhline(0.0, color="#444444", linestyle="--", linewidth=0.8)
        axF.axvline(CONTACT_CUTOFF, color="#444444", linestyle="--", linewidth=0.8)
        axF.axvline(NEAR_CUTOFF,    color="#444444", linestyle=":",  linewidth=0.8)

        axF.set_xlabel("Min distance to ligand (Å)")
        axF.set_ylabel("BSA (Å²)  [asa_unbound − asa_bound]")
        axF.set_title("BSA vs distance (core vs non-core)")
        axF.legend(frameon=False, loc="best")

    # panel letters A–F
    for ax, letter in zip([axA, axB, axC, axD, axE, axF], "ABCDEF"):
        ax.text(-0.13, 1.05, letter, transform=ax.transAxes,
                fontsize=7, fontweight="bold")

    # legends
    class_handles = [Rectangle((0, 0), 1, 1, color=RESCLASS_COLORS[c])
                     for c in CLASS_ORDER]
    exposure_handles = [Rectangle((0, 0), 1, 1, color=EXPOSURE_COLORS[c])
                        for c in EXPOSURE_CLASSES]
    core_handles = [Rectangle((0, 0), 1, 1, color=COLOR_PROTEIN),
                    Rectangle((0, 0), 1, 1, color=COLOR_CORE)]

    axA.legend(core_handles, ["All residues", "Core (absASA < 5 Å²)"],
               frameon=False, loc="upper right")

    fig.legend(class_handles, CLASS_ORDER,
               ncols=4, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, 0.02))
    fig.legend(exposure_handles, EXPOSURE_CLASSES,
               ncols=2, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, 0.09))

    # top summary line
    chi_lines = [s for s in stats_lines if s.startswith("Chi-square")]
    if chi_lines:
        fig.text(0.5, 0.977,
                 " | ".join(chi_lines),
                 ha="center", va="center", fontsize=9, color="#444444")

    fig.suptitle("Core, Surface Composition and Ligand Burial in PK Isoforms",
                 y=0.995, fontsize=9, fontweight="bold")
    fig.subplots_adjust(bottom=0.16, top=0.95, left=0.09, right=0.98)

    fig.savefig(OUT_FIG_FULL_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_FIG_FULL_SVG, dpi=300, bbox_inches="tight")
    plt.close(fig)

# ================== MAIN ==================
def main():
    pairs = find_pairs(DATA_DIR, only_canonical=ONLY_CANONICAL)
    if not pairs:
        print("[ERROR] No (unbound.asa, bound.asa) pairs found.")
        return

    summaries = []
    bsa_res_all = []
    bsa_atom_all = []

    for base, label, unb_asa, bnd_asa in pairs:
        resU, atomU, rsa_rows = parse_asa(unb_asa)
        summaries.append(summarize_composition(label, rsa_rows))

        resB, atomB, _ = parse_asa(bnd_asa)

        df_res = compute_bsa_residue(resU, resB)

        pdb_bound = DATA_DIR / f"{base}_bound.pdb"
        if pdb_bound.exists():
            df_dist = compute_residue_ligand_distances(pdb_bound, LIGAND_RESNAMES)
            df_res = df_res.merge(df_dist, how="left",
                                  on=["chain","resnum","resname"])
        else:
            df_res["min_dist_to_ligand"] = np.nan
            df_res["region"] = np.nan

        df_res["interface_like"] = (
            (df_res["region"] == "contact") &
            (df_res["bsa"] > 1.0) &
            (df_res["asa_unbound"] >= CORE_ABS_ASA_THRESH)
        )

        df_res.insert(0, "Isoform", label)
        bsa_res_all.append(df_res)

        df_atom = compute_bsa_atom(atomU, atomB)
        df_atom.insert(0, "Isoform", label)
        bsa_atom_all.append(df_atom)

    df_bsa_res_all = pd.concat(bsa_res_all, ignore_index=True)

    # write tables
    pd.DataFrame([{
        "Isoform": s["Isoform"],
        "TotalResidues": s["TotalResidues"],
        "CoreResidues": s["CoreResidues"],
        "NonCoreResidues": s["NonCoreResidues"],
        "FracCorePct": round(s["FracCorePct"], 2),
        "FracNonCorePct": round(s["FracNonCorePct"], 2),
    } for s in summaries]).to_csv(OUT_SUMMARY_CSV, index=False)

    pd.DataFrame([{"Isoform": s["Isoform"], **s["ProteinPct"]} for s in summaries]) \
        .to_csv(OUT_COMPOSITION_PROT, index=False)

    pd.DataFrame([{"Isoform": s["Isoform"], **s["NonCorePct"]} for s in summaries]) \
        .to_csv(OUT_COMPOSITION_NONC, index=False)

    df_bsa_res_all.reindex(
        columns=["Isoform","chain","resnum","resname",
                 "asa_unbound","asa_bound","bsa","bsa_pct",
                 "min_dist_to_ligand","region","interface_like"]
    ).to_csv(OUT_BSA_RES_TXT, sep="\t", index=False)

    pd.concat(bsa_atom_all, ignore_index=True).reindex(
        columns=["Isoform","chain","resnum","resname","atom",
                 "asa_unbound","asa_bound","bsa","bsa_pct"]
    ).to_csv(OUT_BSA_ATOM_TXT, sep="\t", index=False)

    # ===== STATS =====
    labels = [s["Isoform"] for s in summaries]
    prot_counts = np.array([[round(s["ProteinPct"][k]/100.0 * s["TotalResidues"])
                             for k in CLASS_ORDER] for s in summaries], float)
    noncore_counts = np.array([[round(s["NonCorePct"][k]/100.0 * s["NonCoreResidues"])
                                for k in CLASS_ORDER] for s in summaries], float)

    stats_lines = []
    q_enrich = np.full(len(labels), np.nan)
    gof_pvals = np.full(len(labels), np.nan)
    charged_noncore_pct = np.array([
        (s["NonCorePct"]["Positively Charged"] + s["NonCorePct"]["Negatively Charged"])
        for s in summaries
    ])

    if SCIPY_OK and prot_counts.sum() > 0 and noncore_counts.sum() > 0:
        chi_p = chi2_contingency(np.maximum(prot_counts, 0))
        chi_s = chi2_contingency(np.maximum(noncore_counts, 0))
        stats_lines.append(
            f"Chi-square Protein (isoform × class): chi2={chi_p[0]:.2f}, p={chi_p[1]:.3e}"
        )
        stats_lines.append(
            f"Chi-square Non-core (isoform × class): chi2={chi_s[0]:.2f}, p={chi_s[1]:.3e}"
        )

        for i, _iso in enumerate(labels):
            obs = noncore_counts[i].astype(float)
            ptot = prot_counts[i].sum()
            if obs.sum() > 0 and ptot > 0:
                exp = prot_counts[i] / ptot * obs.sum()
                exp = np.where(exp < 1e-12, 1e-12, exp)
                gof = chisquare(obs, f_exp=exp)
                gof_pvals[i] = gof.pvalue

        pvals = []
        for i in range(len(labels)):
            nc_ch = noncore_counts[i, 2] + noncore_counts[i, 3]
            nc_nc = noncore_counts[i, 0] + noncore_counts[i, 1]
            core_total = prot_counts[i].sum() - noncore_counts[i].sum()
            core_ch = (prot_counts[i, 2] + prot_counts[i, 3]) - nc_ch
            core_nc = (prot_counts[i, 0] + prot_counts[i, 1]) - nc_nc
            tab = np.array([[nc_ch, nc_nc], [core_ch, core_nc]], int)
            if tab.sum() > 0 and tab[0].sum() > 0 and tab[1].sum() > 0:
                _, p = fisher_exact(tab)
                pvals.append(p)
            else:
                pvals.append(np.nan)
        pvals = np.array(pvals, float)
        m = ~np.isnan(pvals)
        if m.any():
            q_enrich[m] = bh_fdr(pvals[m])
        stats_lines.append("Charged enrichment: Fisher’s exact 2×2 (Non-core vs Core) with BH–FDR; stars in Panel D.")
    else:
        stats_lines.append("SciPy unavailable or zero counts — statistical tests skipped.")

    OUT_STATS_TXT.write_text("\n".join(stats_lines) + "\n")

    # ===== FIGURE A–F =====
    plot_full_figure(summaries, stats_lines, q_enrich, charged_noncore_pct, gof_pvals, df_bsa_res_all)

    print("\n[OK] Outputs:")
    for f in [OUT_SUMMARY_CSV, OUT_COMPOSITION_PROT, OUT_COMPOSITION_NONC,
              OUT_BSA_RES_TXT, OUT_BSA_ATOM_TXT, OUT_STATS_TXT,
              OUT_FIG_FULL_PNG, OUT_FIG_FULL_SVG]:
        print(f"  - {f}")

if __name__ == "__main__":
    main()

