#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Purpose:
    Generates alignment-based heatmaps
    showing variable titratable residues
    classified as non-core using NACCESS
    solvent accessibility calculations.

Features analyzed:
    - Absolute solvent accessibility (ASA)
    - Surface-exposed titratable residues
    - Isoform variability
    - Alignment-position conservation

Classification:
    Non-core residues:
        absASA ≥ 5 Å²

Residue classes:
    - Basic residues (H/K/R)
    - Acidic residues (D/E)
    - Other titratable residues (Y/C)

Where to run:
    Run in the directory containing:
        alignment_letters.csv
        *.asa

Required inputs:
    alignment_letters.csv
    NACCESS-generated ASA files

Outputs:
    - NACCESS-based residue heatmaps
    - Publication-quality PNG figures
    - SVG vector graphics
    - CSV annotation tables

Usage:
    python naccess_heatmap.py

Dependencies:
    NumPy
    Pandas
    Matplotlib
"""
"""
NACCESS core/non-core heatmap on the SAME alignment grid used for LAYERS.

- Reads alignment_letters.csv (rows = Aln_Pos, columns = isoform labels)
- Parses *.asa to get absolute ASA (Å²) per residue for a chosen chain
- Colors titratable residues with absASA ≥ cutoff AND column is variable
- Writes one figure per ASA cutoff and a CSV of the calls used
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe

# ----------------- CONFIG -----------------
ALIGN_CSV  = Path("alignment_letters.csv")   # produced by your LAYERS run
ASA_DIR    = Path(".")
ABS_SWEEP  = [5.0]                           # Å² thresholds to render (core/non-core boundary)

ISOFORMS = ["PKL (7FRX)", "PKR (2VGB)", "PKM1 (3SRF)", "PKM2 (1T5A)"]
ISOFORM_TO_ASA_STEM = {
    "PKL (7FRX)":  "7frx",
    "PKR (2VGB)":  "2vgb",
    "PKM1 (3SRF)": "3srf",
    "PKM2 (1T5A)": "1t5a",
}
CHAIN_MAP = {iso: "A" for iso in ISOFORMS}   # edit if any chain differs

# Style / labeling
MAX_XTICKS       = 22
MIN_LETTER       = 7
MAX_LETTER       = 10
MIN_GAP_COLS_DIV = 140   # larger -> more spacing between labels

# Colorblind-friendly palette (matches your LAYERS panel)
CLASS_COLORS = {"basic":"#3A7DFF", "acidic":"#E45756", "other":"#8E6C8A"}  # H/K/R, D/E, Y/C
TITRATABLE = set("DEHKRYC")

AA3_TO_1 = {
    'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H',
    'ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W',
    'TYR':'Y','VAL':'V','MSE':'M','SEC':'U','PYL':'O'
}

# ----------------- helpers -----------------
def tit_class(aa: str):
    if aa in ("H","K","R"): return "basic"
    if aa in ("D","E"):      return "acidic"
    if aa in ("Y","C"):      return "other"
    return None

def parse_asa_seq_abs(asa_path: Path, chain="A"):
    """
    Return (seq_1letter, abs_list) for RES lines of the given chain from .asa.

    Uses RES lines of the form:
    RES MET A   1  150.47  77.0
               ^res3 ^ch ^resnum ^absASA ...
    """
    seq, abs_list = [], []
    pat = re.compile(r"^RES\s+([A-Z]{3})\s+([A-Z0-9])\s+(-?\d+)")
    with asa_path.open() as fh:
        for line in fh:
            if not line.startswith("RES "):
                continue
            m = pat.match(line)
            if not m:
                continue
            res3, chn, _ = m.group(1), m.group(2), m.group(3)
            if chn != chain:
                continue
            toks = line.split()
            if len(toks) < 5:
                continue
            try:
                abs_asa = float(toks[4])      # absolute ASA (Å²)
            except Exception:
                continue
            aa1 = AA3_TO_1.get(res3, "X")
            seq.append(aa1)
            abs_list.append(abs_asa)
    return "".join(seq), abs_list

def auto_letter_size(n_cols: int) -> int:
    if n_cols <= 80:  return MAX_LETTER
    if n_cols >= 320: return MIN_LETTER
    frac = (n_cols - 80) / (320 - 80)
    return int(round(MAX_LETTER + frac * (MIN_LETTER - MAX_LETTER)))

def build_var_mask(aln_mat: np.ndarray):
    """True if column is variable across isoforms (ignoring '-' and spaces)."""
    nrow, ncol = aln_mat.shape
    var = np.zeros(ncol, bool)
    for j in range(ncol):
        s = {aln_mat[i, j] for i in range(nrow) if aln_mat[i, j] not in ("-", " ", "")}
        var[j] = (len(s) >= 2)
    return var

# ----------------- main plotting -----------------
def plot_one_threshold(aln_df: pd.DataFrame,
                       asa_by_iso: dict,
                       abs_cutoff: float,
                       out_png: Path,
                       out_svg: Path,
                       out_csv: Path):
    """
    Color using absASA ≥ abs_cutoff at titratable sites; grid = LAYERS alignment.
    """
    # alignment_letters.csv has rows = positions, columns = isoforms
    # We need array shaped (n_isoforms, n_positions)
    aln_letters = aln_df[ISOFORMS].fillna("-").astype(str).to_numpy().T
    n_rows, n_cols = aln_letters.shape  # rows=isoforms, cols=alignment positions

    var_mask = build_var_mask(aln_letters)

    # Map per-isoform absASA to alignment columns
    exposed = np.zeros((n_rows, n_cols), dtype=bool)
    for i, iso in enumerate(ISOFORMS):
        abs_list = asa_by_iso[iso]["abs"]
        pos = 0
        for j in range(n_cols):
            aa = aln_letters[i, j]
            if aa == "-":
                continue
            abs_val = abs_list[pos] if pos < len(abs_list) else 0.0
            if (aa in TITRATABLE) and (abs_val >= abs_cutoff) and var_mask[j]:
                exposed[i, j] = True
            pos += 1

    # Save the calls we used
    call_df = pd.DataFrame({"Aln_Pos": aln_df["Aln_Pos"].values})
    for i, iso in enumerate(ISOFORMS):
        call_df[f"{iso}_Res"]      = aln_letters[i]           # length = n_cols
        call_df[f"{iso}_NonCore"]  = np.where(exposed[i], "Yes", "No")
    call_df.to_csv(out_csv, index=False)

    # ---------- Plot ----------
    plt.rcParams.update({
        "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 14,
        "xtick.labelsize": 9, "ytick.labelsize": 11, "legend.fontsize": 10,
    })
    fig_w = max(12, min(20, 9 + 0.04 * n_cols))
    fig_h = 6.8
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    ax.set_xlim(0, n_cols); ax.set_ylim(0, n_rows); ax.invert_yaxis()
    ax.set_yticks(np.arange(n_rows) + 0.5); ax.set_yticklabels(ISOFORMS)
    ax.set_xlabel("Alignment position")
    ax.set_title(f"Variable titratable sites with absASA ≥ {abs_cutoff:.1f} Å² (non-core)")

    # xticks (thinned)
    step = max(1, int(np.ceil(n_cols / MAX_XTICKS)))
    xticks = np.arange(0, n_cols, step) + 0.5
    ax.set_xticks(xticks)
    ax.set_xticklabels(
        [str(aln_df['Aln_Pos'].iloc[k]) for k in range(0, n_cols, step)],
        rotation=90
    )

    # Letter font + spacing
    letter_fs = auto_letter_size(n_cols)
    min_gap_cols = max(1, n_cols // MIN_GAP_COLS_DIV)

    # Light column banding
    for j in range(0, n_cols, 5):
        ax.add_patch(Rectangle((j, 0), 1, n_rows, facecolor="0.97",
                               edgecolor="none", zorder=0))

    # Cells + letters
    for i in range(n_rows):
        last = -10**9
        for j in range(n_cols):
            aa = aln_letters[i, j]
            face = "white"
            if aa not in ("-", " ") and var_mask[j] and exposed[i, j]:
                cl = tit_class(aa)
                face = CLASS_COLORS.get(cl, "white")
            ax.add_patch(
                Rectangle((j, i), 1, 1, facecolor=face,
                          edgecolor="0.85", linewidth=0.6)
            )
            if face != "white" and (j - last) >= min_gap_cols:
                last = j
                ax.text(j + 0.5, i + 0.5, aa,
                        ha="center", va="center", fontsize=letter_fs, color="white",
                        path_effects=[pe.withStroke(linewidth=1.6,
                                                    foreground="black",
                                                    alpha=0.45)])

    # Grid
    for j in range(n_cols + 1):
        ax.plot([j, j], [0, n_rows], color="0.92", lw=0.5, zorder=1)
    for i in range(n_rows + 1):
        ax.plot([0, n_cols], [i, i], color="0.92", lw=0.5, zorder=1)
    ax.set_frame_on(False)

    # Legend + note
    handles = [Rectangle((0,0), 1, 1, facecolor=CLASS_COLORS[k],
                         edgecolor="black", linewidth=0.6)
               for k in ("basic","acidic","other")]
    labels  = ["Basic (H/K/R)", "Acidic (D/E)", "Other titratable (Y/C)"]
    ax.legend(handles, labels, loc="upper center",
              bbox_to_anchor=(0.5, -0.14),
              ncol=3, frameon=False)

    note = (
        "Rows: isoforms. Columns: alignment positions from LAYERS.\n"
        "Cells are COLORED only when the residue is titratable "
        "(D/E/H/K/R/Y/C), has absASA ≥ cutoff (non-core), and the column "
        "is variable across isoforms."
    )
    fig.text(0.5, -0.06, note, ha="center", va="top", fontsize=9.5,
             bbox=dict(boxstyle='round,pad=0.35',
                       facecolor='#FAFAFA', edgecolor='#D0D0D0'))

    fig.subplots_adjust(bottom=0.24, left=0.10, right=0.995, top=0.90)
    fig.savefig(out_png, dpi=400, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)

def main():
    # 1) Load alignment grid (rows = positions, columns = isoforms)
    if not ALIGN_CSV.exists():
        raise FileNotFoundError(f"Missing {ALIGN_CSV}")
    aln_df = pd.read_csv(ALIGN_CSV)
    required = ["Aln_Pos", *ISOFORMS]
    missing = [c for c in required if c not in aln_df.columns]
    if missing:
        raise ValueError(f"{ALIGN_CSV} missing columns: {missing}")

    # 2) Parse .asa files -> absASA per isoform
    asa_by_iso = {}
    for iso in ISOFORMS:
        stem = ISOFORM_TO_ASA_STEM[iso].lower()
        asa_file = ASA_DIR / f"{stem}.asa"
        if not asa_file.exists():
            hits = list(ASA_DIR.glob(f"{stem}*.asa"))
            if hits:
                asa_file = hits[0]
        if not asa_file.exists():
            raise FileNotFoundError(f"No .asa found for {iso} (stem={stem}) in {ASA_DIR}")
        seq, abs_list = parse_asa_seq_abs(asa_file, chain=CHAIN_MAP.get(iso, "A"))
        if not seq:
            raise RuntimeError(f"Parsed empty sequence from {asa_file} (check chain).")
        asa_by_iso[iso] = {"seq": seq, "abs": abs_list}

    # 3) Render for each absASA cutoff
    for thr in ABS_SWEEP:
        out_png = Path(f"naccess_heatmap_abs{int(thr):02d}.png")
        out_svg = Path(f"naccess_heatmap_abs{int(thr):02d}.svg")
        out_csv = Path(f"naccess_heatmap_abs{int(thr):02d}.csv")
        plot_one_threshold(aln_df, asa_by_iso, thr, out_png, out_svg, out_csv)
        print(f"[OK] wrote {out_png}, {out_svg}, {out_csv}")

if __name__ == "__main__":
    main()

