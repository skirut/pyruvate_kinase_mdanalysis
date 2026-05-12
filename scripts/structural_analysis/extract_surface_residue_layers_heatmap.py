#!/usr/bin/env python3
"""
Purpose:
    Generates alignment-based heatmaps
    highlighting variable surface-exposed
    titratable residues across pyruvate kinase isoforms.

Features analyzed:
    - Surface exposure
    - Titratable residues
    - Isoform-specific variability
    - Alignment-position mapping

Residue classes:
    - Basic residues (H/K/R)
    - Acidic residues (D/E)
    - Other titratable residues (Y/C)

Where to run:
    Run in the directory containing:
        pk_layers_sites.csv

Required input:
    pk_layers_sites.csv

Outputs:
    - Surface residue heatmaps
    - SVG figures
    - Publication-quality PNG figures

Generated files:
    pk_layers_sites_panelB.png
    pk_layers_sites_panelB.svg

Usage:
    python extract_surface_residue_layers_heatmap.py

Dependencies:
    NumPy
    Matplotlib
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec

# -------- Config --------
SITES_CSV = Path("pk_layers_sites.csv")          # input (required)
OUT_PNG    = Path("pk_layers_sites_panelB.png")  # outputs
OUT_SVG    = Path("pk_layers_sites_panelB.svg")

ISOFORMS = ["PKL (7FRX)", "PKR (2VGB)", "PKM1 (3SRF)", "PKM2 (1T5A)"]
CLASS_COLORS = {  # colorblind-friendly
    "basic":  "#3A7DFF",   # H/K/R
    "acidic": "#E45756",   # D/E
    "other":  "#8E6C8A",   # Y/C
}

# How many x-tick labels max to show (auto steps)
MAX_XTICKS = 22

def tit_group_letter(letter: str):
    if letter in ("D", "E"): return "acidic"
    if letter in ("H", "K", "R"): return "basic"
    if letter in ("Y", "C"): return "other"
    return None

def plot_panelB_only(sites_csv: Path, out_png: Path, out_svg: Path):
    if not sites_csv.exists():
        raise FileNotFoundError(f"Missing required file: {sites_csv}")

    # Load and sort by alignment position
    with sites_csv.open() as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print("[INFO] pk_layers_sites.csv is empty; nothing to plot.")
        return

    # Ensure required columns exist
    required_cols = {"Aln_Pos"}
    for iso in ISOFORMS:
        required_cols |= {f"{iso}_Res", f"{iso}_Exposed", f"{iso}_Titratable"}
    missing = required_cols - set(rows[0].keys())
    if missing:
        raise ValueError(f"pk_layers_sites.csv is missing columns: {sorted(missing)}")

    rows.sort(key=lambda r: int(r["Aln_Pos"]))
    aln_pos = np.array([int(r["Aln_Pos"]) for r in rows])
    n_cols = len(rows)
    n_rows = len(ISOFORMS)

    # ---------- Figure (single panel + tiny caption box) ----------
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
    })

    # Squarish aspect; extra bottom for labels
    fig = plt.figure(figsize=(12.0, 8.8))
    gs  = GridSpec(2, 1, height_ratios=[1.0, 0.22], hspace=0.38, figure=fig)
    ax  = fig.add_subplot(gs[0, 0])
    ax_note = fig.add_subplot(gs[1, 0]); ax_note.axis("off")

    # Axes limits and ticks
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels(ISOFORMS)

    # Adaptive x tick density (keeps labels readable)
    step = max(1, int(np.ceil(n_cols / MAX_XTICKS)))
    x_ticks = np.arange(0, n_cols, step) + 0.5
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([str(aln_pos[i]) for i in range(0, n_cols, step)], rotation=90)

    ax.set_title("Per-Isoform Residues at Variable Sites (filled = exposed + titratable)")
    ax.set_xlabel("Alignment Position")
    ax.set_ylabel("Isoform")

    # Draw cells
    for j, r in enumerate(rows):
        for i, iso in enumerate(ISOFORMS):
            aa  = r.get(f"{iso}_Res", "-") or "-"
            exp = (r.get(f"{iso}_Exposed") == "Yes")
            tit = (r.get(f"{iso}_Titratable") == "Yes")
            grp = tit_group_letter(aa) if (exp and tit) else None
            face = CLASS_COLORS.get(grp, "white")

            # Cell rectangle
            rect = Rectangle((j, i), 1, 1, facecolor=face, edgecolor="0.80", linewidth=0.8)
            ax.add_patch(rect)

            # Residue letter
            ax.text(
                j + 0.5, i + 0.5, aa if aa != "-" else "–",
                ha="center", va="center",
                color=("white" if face != "white" else "black"),
                fontsize=10,
                path_effects=[pe.withStroke(linewidth=1.2, foreground="black", alpha=0.25)]
                              if face != "white" else None
            )

    # Light grid to guide the eye
    for j in range(n_cols + 1):
        ax.plot([j, j], [0, n_rows], color="0.92", lw=0.6, zorder=0)
    for i in range(n_rows + 1):
        ax.plot([0, n_cols], [i, i], color="0.92", lw=0.6, zorder=0)

    ax.set_frame_on(False)

    # Compact swatch legend (won’t overlap title)
    swatches = [("basic (H/K/R)", CLASS_COLORS["basic"]),
                ("acidic (D/E)",  CLASS_COLORS["acidic"]),
                ("other (Y/C)",   CLASS_COLORS["other"])]
    x0 = 0.01
    for k, (lab, col) in enumerate(swatches):
        x = x0 + k * 0.22
        ax.add_patch(Rectangle((x, 0.03), 0.06, 0.06, transform=ax.transAxes,
                               facecolor=col, edgecolor="black", lw=0.6))
        ax.text(x + 0.06 + 0.01, 0.03 + 0.03, lab,
                transform=ax.transAxes, va="center", fontsize=10)

    # Tiny meaning box (short, below the figure)
    ax_note.text(
        0.5, 0.5,
        "How to read: rows = isoforms; columns = variable alignment positions.\n"
        "Filled color only when residue is both surface-exposed and titratable.\n"
        "Colors: blue = basic (H/K/R); red = acidic (D/E); purple = Tyr/Cys.",
        ha="center", va="center", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FAFAFA", edgecolor="#CFCFCF")
    )

    fig.suptitle("PK Isoforms — Surface-Exposed, Titratable, and Variable Sites (Heatmap Only)",
                 y=0.98, fontsize=15)

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_svg, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_png} and {out_svg}")

if __name__ == "__main__":
    plot_panelB_only(SITES_CSV, OUT_PNG, OUT_SVG)

