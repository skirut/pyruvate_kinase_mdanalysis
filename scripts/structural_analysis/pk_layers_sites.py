#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Purpose:
    Generates alignment-based heatmaps
    showing surface-exposed titratable
    variable residues across pyruvate kinase isoforms.

Features analyzed:
    - Alignment-position variability
    - Surface exposure
    - Titratable residue distribution
    - Isoform-specific residue conservation

Residue classes:
    - Basic residues (H/K/R)
    - Acidic residues (D/E)
    - Other titratable residues (Y/C)

Workflow:
    - Reads aligned variable-site CSV data
    - Maps residue identities per isoform
    - Detects exposed and titratable residues
    - Generates publication-quality heatmaps
    - Highlights missing N-terminal PKL region

Where to run:
    Run inside the directory containing:
        pk_layers_sites.csv

Required input:
    pk_layers_sites.csv

Outputs:
    - Surface titratable residue heatmaps
    - Publication-quality PNG figures
    - SVG vector graphics

Generated files:
    pk_layers_sites_heatmap.png
    pk_layers_sites_heatmap.svg

Usage:
    python pk_layers_sites.py

Dependencies:
    NumPy
    Matplotlib
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

# ================= TUNABLES =================
MAX_XTICKS       = 22    # cap the number of x tick labels
MIN_LETTER       = 7     # minimum font size for residue letters
MAX_LETTER       = 10    # maximum font size for residue letters
MIN_GAP_COLS_DIV = 140   # larger -> more letters; smaller -> fewer (spacing between lettered columns)

# =============== INPUT / OUTPUT ============
SITES_CSV = Path("pk_layers_sites.csv")           # your sites CSV
OUT_PNG   = Path("pk_layers_sites_heatmap.png")
OUT_SVG   = Path("pk_layers_sites_heatmap.svg")

ISOFORMS = ["PKL (7FRX)", "PKR (2VGB)", "PKM1 (3SRF)", "PKM2 (1T5A)"]

# Colorblind-friendly
CLASS_COLORS = {
    "basic":  "#3A7DFF",  # H/K/R
    "acidic": "#E45756",  # D/E
    "other":  "#8E6C8A",  # Y/C
}

def tit_class(aa: str):
    if aa in ("H", "K", "R"): return "basic"
    if aa in ("D", "E"):      return "acidic"
    if aa in ("Y", "C"):      return "other"
    return None

def read_sites(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")
    with csv_path.open() as fh:
        rows = list(csv.DictReader(fh))
    rows = [r for r in rows if r.get("Aln_Pos") and r["Aln_Pos"].isdigit()]
    rows.sort(key=lambda r: int(r["Aln_Pos"]))
    return rows

def auto_letter_size(n_cols: int) -> int:
    """
    Smoothly scale letter font size with number of columns.
    ≤80 cols -> MAX_LETTER; ≥320 cols -> MIN_LETTER (linear in between).
    """
    if n_cols <= 80:   return MAX_LETTER
    if n_cols >= 320:  return MIN_LETTER
    frac = (n_cols - 80) / (320 - 80)
    return int(round(MAX_LETTER + frac * (MIN_LETTER - MAX_LETTER)))

def plot_heatmap(rows, out_png: Path, out_svg: Path):
    aln_pos = np.array([int(r["Aln_Pos"]) for r in rows])
    n_cols  = len(rows)
    n_rows  = len(ISOFORMS)

    # Pre-build residue matrix per isoform
    aa_by_iso = {
        iso: [(r.get(f"{iso}_Res") or "-").strip() for r in rows]
        for iso in ISOFORMS
    }

    # ---- automatically detect missing N-terminal segment in PKL (7FRX) ----
    pk_iso = "PKL (7FRX)"
    pk_row_index = ISOFORMS.index(pk_iso)
    x0_missing = None
    x1_missing = None

    aa_pk = aa_by_iso[pk_iso]
    missing_mask = []
    for j in range(n_cols):
        aa_p = aa_pk[j]
        is_gap_pkl = (aa_p == "" or aa_p == "-")
        any_other_real = any(
            (aa_by_iso[iso][j] not in ("", "-"))
            for iso in ISOFORMS if iso != pk_iso
        )
        missing_mask.append(is_gap_pkl and any_other_real)

    # longest contiguous run of True in missing_mask
    runs = []
    start = None
    for j, flag in enumerate(missing_mask):
        if flag and start is None:
            start = j
        elif not flag and start is not None:
            runs.append((start, j - 1))
            start = None
    if start is not None:
        runs.append((start, n_cols - 1))

    if runs:
        miss_start, miss_end = max(runs, key=lambda ab: ab[1] - ab[0] + 1)
        # left/right edges of the missing block in axis coordinates
        x0_missing = float(miss_start)
        x1_missing = float(miss_end + 1)

    # ---- Style tuned for clarity ----
    plt.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.titlesize": 15,
        "xtick.labelsize": 10,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
    })

    fig_w = 16
    fig_h = 7.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels(ISOFORMS)

    # x ticks: thin to ≤ MAX_XTICKS
    step = max(1, int(np.ceil(n_cols / MAX_XTICKS)))
    xticks = np.arange(0, n_cols, step) + 0.5
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(aln_pos[i]) for i in range(0, n_cols, step)], rotation=90)

    ax.set_title("Surface-Exposed Titratable Variable Sites Across PK Isoforms (LAYERS)".replace(" ", "\u00A0"))
    ax.set_xlabel("Alignment Position")
    ax.set_ylabel("Isoform")

    # Letter font size & spacing
    letter_fs = auto_letter_size(n_cols)
    min_gap_cols = max(1, n_cols // MIN_GAP_COLS_DIV)

    # Light 5-column banding for orientation
    for j in range(0, n_cols, 5):
        ax.add_patch(Rectangle((j, 0), 1, n_rows, facecolor="0.97", edgecolor="none", zorder=0))

    # Draw cells + letters
    for i, iso in enumerate(ISOFORMS):
        last_labeled_col = -10**9
        for j in range(n_cols):
            r   = rows[j]
            aa  = aa_by_iso[iso][j]
            exp = (r.get(f"{iso}_Exposed") == "Yes")
            tit = (r.get(f"{iso}_Titratable") == "Yes")
            klass = tit_class(aa) if (exp and tit) else None
            face  = CLASS_COLORS.get(klass, "white")

            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=face,
                                   edgecolor="0.85", linewidth=0.6))

            if face != "white" and (j - last_labeled_col) >= min_gap_cols:
                last_labeled_col = j
                ax.text(j + 0.5, i + 0.5, (aa if aa != "-" else "–"),
                        ha="center", va="center",
                        fontsize=letter_fs, color="white",
                        path_effects=[pe.withStroke(linewidth=1.6,
                                                    foreground="black", alpha=0.45)])

    # Fine grid
    for j in range(n_cols + 1):
        ax.plot([j, j], [0, n_rows], color="0.92", lw=0.5, zorder=1)
    for i in range(n_rows + 1):
        ax.plot([0, n_cols], [i, i], color="0.92", lw=0.5, zorder=1)

    ax.set_frame_on(False)

    # --- horizontal dashed line marking missing N-terminal domain in PKL (row only) ---
    if x0_missing is not None and x1_missing is not None:
        y_missing = pk_row_index + 0.5
        ax.hlines(y_missing, x0_missing, x1_missing,
                  colors="black", linestyles=(0, (4, 4)),
                  linewidth=1.3, zorder=3)

    # Legend
    handles = [Rectangle((0,0),1,1, facecolor=CLASS_COLORS[k],
                         edgecolor="black", linewidth=0.6)
               for k in ("basic","acidic","other")]
    labels  = ["Basic (H/K/R)", "Acidic (D/E)", "Other titratable (Y/C)"]

    if x0_missing is not None and x1_missing is not None:
        miss_handle = Line2D([0, 1], [0, 0], color="black",
                             linestyle=(0, (4, 4)), linewidth=1.3)
        labels.append("Missing N-terminal domain in PKL (7FRX)")
        handles.append(miss_handle)

    leg = ax.legend(handles, labels,
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.09),
                    ncol=len(handles),
                    frameon=False)
    ax.add_artist(leg)

    # Meaning box
    note = ("Rows = isoforms; columns = variable alignment positions.\n"
            "A cell is COLORED only when that residue is BOTH surface-exposed and titratable.\n"
            "Letters are residue identities (one-letter code).")
    fig.text(0.5, 0.02, note, ha="center", va="top", fontsize=10,
             bbox=dict(boxstyle="round,pad=0.4",
                       facecolor="#FAFAFA",
                       edgecolor="#D0D0D0"))

    fig.subplots_adjust(bottom=0.20, left=0.10, right=0.995, top=0.90)

    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight")
    fig.savefig(OUT_SVG, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {OUT_PNG} and {OUT_SVG}")

def main():
    rows = read_sites(SITES_CSV)
    if not rows:
        print("[INFO] No variable sites to plot.")
        return
    plot_heatmap(rows, OUT_PNG, OUT_SVG)

if __name__ == "__main__":
    main()

