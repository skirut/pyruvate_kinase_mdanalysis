#!/usr/bin/env python3
"""
Purpose:
    Analyzes protein–ligand binding energy trajectories
    generated from MD simulations.

Where to run:
    Run after binding_energy.dat files have been generated
    for all ligand-bound simulations.

Required folder:
    /ligand_bound_structure/

Expected files:
    prod/binding_energy.dat

Outputs:
    - Binding energy plots
    - Smoothed trajectories
    - Per-system energy comparisons
    - Master montage figures

Usage:
    python binding_energy.py
"""
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================
BASE_DIR = "/media/simulations/pyruvatekinase/ligand_bound_structure"
OUTDIR   = "/media/simulations/pyruvatekinase/analysis/binding_energy_split"
os.makedirs(OUTDIR, exist_ok=True)

# Time units in binding_energy.dat
TIME_UNITS = "ns"   # set to "ps" if your files are in picoseconds
X_MAX_NS   = 300.0  # force x-axis 0–300 ns

# Smoothed vs raw styling
RAW_ALPHA     = 0.25
RAW_LINEWIDTH = 0.8
MA_LINEWIDTH  = 2.2

# Global font scaling
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
})

# PDB → enzyme mapping
ENZYME_NAMES = {
    "1t5a": "PKM2",
    "3srf": "PKM1",
    "2vgb": "PKR",
    "7frx": "PKL",
}

# =========================
# HELPERS
# =========================
def parse_folder_meta(parent_name):
    parts = parent_name.split("_")
    ph_token = parts[-1]
    if not ph_token.startswith("pH"):
        raise ValueError(f"Cannot parse pH from folder: {parent_name}")
    ph_value = ph_token.replace("pH", "")
    protein_variant = "_".join(parts[:-1])
    base = parts[0]

    mut = "WT"
    if len(parts) >= 3:
        body = parts[:-1]
        if "bound" in body:
            b_idx = body.index("bound")
            if b_idx == 2 and len(body) >= 3:
                mut = body[1]
            elif b_idx == 1:
                mut = "WT"
        else:
            if len(body) >= 2 and any(c.isdigit() for c in body[1]):
                mut = body[1]
    return base, mut, ph_value, protein_variant

def time_to_ns(series: pd.Series) -> pd.Series:
    return series / 1000.0 if TIME_UNITS.lower() == "ps" else series

def collect_data():
    energy_files = glob.glob(os.path.join(BASE_DIR, "*_bound_pH*", "prod", "binding_energy.dat"))
    print(f"Found {len(energy_files)} binding_energy.dat files")

    by_base = {}   # base -> { variant -> { pH -> df } }
    meta    = {}   # variant -> (base, mut)

    for filepath in energy_files:
        try:
            parent = os.path.basename(os.path.dirname(os.path.dirname(filepath)))
            base, mut, ph_value, variant = parse_folder_meta(parent)
        except Exception as e:
            print(f"[skip] {filepath}: {e}")
            continue

        df = pd.read_csv(filepath, sep=r"\s+", comment="#", engine="python")
        if not {"Elec", "VdW", "Time"}.issubset(df.columns):
            print(f"[skip] missing columns in {filepath}")
            continue

        if "Frame" in df.columns:
            df = df[df["Frame"] != 0]

        df["Total"]    = df["Elec"] + df["VdW"]
        df["Time_ns"]  = time_to_ns(df["Time"])
        df["Total_MA"] = df["Total"].rolling(window=10, min_periods=1).mean()

        by_base.setdefault(base, {}).setdefault(variant, {})[ph_value] = df
        meta[variant] = (base, mut)

    # sort pH values numerically within each base
    for base in by_base:
        for variant in by_base[base]:
            by_base[base][variant] = dict(sorted(
                by_base[base][variant].items(),
                key=lambda kv: float(kv[0])
            ))
    return by_base, meta

def compute_ylim_for_base(base_dict):
    vals = []
    for variant in base_dict.values():
        for df in variant.values():
            if df is not None and not df.empty:
                vals.append(df["Total"])
                vals.append(df["Total_MA"])
    if not vals:
        return None
    y_min = min(s.min() for s in vals)
    y_max = max(s.max() for s in vals)
    pad   = 0.06 * (y_max - y_min if y_max > y_min else 1.0)
    return float(y_min - pad), float(y_max + pad)

def meaning_box(fig, y=0.065):
    text = (
        "Mean ± SD: average and variability of Total binding energy (kcal/mol)\n"
        "Lower (more negative) values → stronger binding\n"
        "Higher (less negative/positive) values → weaker binding"
    )
    fig.text(
        0.5, y, text,
        ha="center", va="top",
        fontsize=12, fontweight="medium",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.98, edgecolor="#dddddd")
    )

def save_montage_vertical(image_paths, out_path):
    try:
        from PIL import Image
    except Exception:
        print("[info] Pillow not available; skipping vertical montage.")
        return
    images = [Image.open(p) for p in image_paths if os.path.exists(p)]
    if not images: return
    W = max(img.width for img in images)
    H = sum(img.height for img in images)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    y_off = 0
    for img in images:
        x_off = (W - img.width) // 2
        canvas.paste(img, (x_off, y_off))
        y_off += img.height
    canvas.save(out_path, "PNG")
    print(f"[OK] Vertical montage saved to {out_path}")

def save_montage_horizontal(image_paths, out_path):
    """1 x N horizontal montage."""
    try:
        from PIL import Image
    except Exception:
        print("[info] Pillow not available; skipping horizontal montage.")
        return
    images = [Image.open(p) for p in image_paths if os.path.exists(p)]
    if not images: return
    W = sum(img.width for img in images)
    H = max(img.height for img in images)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    x_off = 0
    for img in images:
        y_off = (H - img.height) // 2
        canvas.paste(img, (x_off, y_off))
        x_off += img.width
    canvas.save(out_path, "PNG")
    print(f"[OK] Horizontal montage saved to {out_path}")

# =========================
# PLOTTING (PER BASE)
# =========================
def plot_base(base, variants_dict, meta):
    variants = sorted(variants_dict.keys())
    ph_values = sorted({ph for v in variants for ph in variants_dict[v].keys()}, key=lambda x: float(x))

    n_rows = len(ph_values)
    n_cols = len(variants)
    if n_rows == 0 or n_cols == 0:
        print(f"[warn] nothing to plot for base {base}")
        return None

    fig_w = max(4.8 * n_cols, 6.5)
    fig_h = max(3.8 * n_rows, 5.0)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), sharex=True, sharey=True, constrained_layout=False)

    if n_rows == 1 and n_cols == 1:
        axes = [[axes]]
    elif n_rows == 1:
        axes = [axes]
    elif n_cols == 1:
        axes = [[ax] for ax in axes]

    enz = ENZYME_NAMES.get(base, base)
    fig.suptitle(f"Time evolution of binding energies — {base} ({enz})", fontsize=16, y=0.97)

    YLIM = compute_ylim_for_base(variants_dict)

    for i, ph in enumerate(ph_values):
        for j, variant in enumerate(variants):
            ax = axes[i][j]
            df = variants_dict.get(variant, {}).get(ph, None)
            if df is None or df.empty:
                ax.axis("off"); continue

            _, mut = meta.get(variant, (base, "WT"))
            ax.plot(df["Time_ns"], df["Total"], alpha=RAW_ALPHA, linewidth=RAW_LINEWIDTH, label="Raw")
            ax.plot(df["Time_ns"], df["Total_MA"], linewidth=MA_LINEWIDTH, label="Running avg")

            if YLIM: ax.set_ylim(*YLIM)
            ax.set_xlim(0.0, X_MAX_NS)
            ax.grid(True, alpha=0.3)

            ax.set_title(f"[{mut}]  @ pH {ph}", fontsize=12)

            avg = float(df["Total"].mean())
            std = float(df["Total"].std(ddof=1))
            ax.text(
                0.02, 0.04, f"{avg:.1f} ± {std:.1f} kcal/mol",
                transform=ax.transAxes, ha="left", va="bottom",
                fontsize=12, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25",
                          facecolor="white", alpha=0.95, edgecolor="#dddddd")
            )

            if i == n_rows - 1: ax.set_xlabel("Time (ns)")
            if j == 0:          ax.set_ylabel("Binding Energy (kcal/mol)")

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.004), frameon=False)

    meaning_box(fig, y=0.065)
    plt.tight_layout(rect=[0.05, 0.12, 0.98, 0.935])

    outpath = os.path.join(OUTDIR, f"binding_energy_{base}.png")
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {outpath}")
    return outpath

# =========================
# MAIN
# =========================
def main():
    by_base, meta = collect_data()
    saved = []
    order = [b for b in ("1t5a", "3srf", "2vgb", "7frx") if b in by_base] + \
            [b for b in sorted(by_base) if b not in ("1t5a","3srf","2vgb","7frx")]
    for base in order:
        path = plot_base(base, by_base[base], meta)
        if path: saved.append(path)

    if saved:
        save_montage_vertical(saved, os.path.join(OUTDIR, "binding_energy_ALL_BASES_vertical.png"))
        save_montage_horizontal(saved, os.path.join(OUTDIR, "binding_energy_ALL_BASES_horizontal.png"))

if __name__ == "__main__":
    main()

