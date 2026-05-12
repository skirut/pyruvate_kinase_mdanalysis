#!/usr/bin/env python3
"""
Purpose:
    Computes surface titratable residue propensity
    and solvent accessibility distributions
    across pyruvate kinase isoforms.

Features analyzed:
    - Surface titratable residue enrichment
    - Solvent-accessible surface area (ASA)
    - Isoform-specific propensity scores
    - Surface residue composition

Residues analyzed:
    ASP, GLU, HIS, LYS, ARG

Workflow:
    - Parses surface-layer PDB files
    - Reads NACCESS RSA files
    - Computes log propensity values
    - Calculates titratable residue ASA
    - Generates publication-ready plots

Where to run:
    Run in the directory containing:
        *_surf1.pdb
        *.rsa

Required inputs:
    Surface-layer PDB files
    NACCESS RSA files

Outputs:
    - Propensity calculations
    - ASA summaries
    - Two-panel publication figures

Usage:
    python propensity_layers.py \
        --layers /path/to/layers_dir \
        --rsa /path/to/rsa_dir \
        --outdir propensity_plots

Dependencies:
    NumPy
    Matplotlib
"""
"""
propensity_layers.py

- Computes propensity per isoform (np.log as requested)
- Computes ASA sums from .rsa RES lines (robust parsing)
- Produces a two-panel figure (A = propensity, B = ASA)
- Usage:
    python propensity_layers.py --layers /path/to/layers_dir --rsa /path/to/rsa_dir --outdir propensity_plots
"""

import os
import argparse
from collections import OrderedDict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# ---------- CONFIG ----------
ISO_LABELS = {
    "7frx": "PKL (7FRX)",
    "2vgb": "PKR (2VGB)",
    "3srf": "PKM1 (3SRF)",
    "1t5a": "PKM2 (1T5A)",
}
TITRATABLE = {"ASP", "GLU", "HIS", "HID", "HIE", "HIP", "LYS", "ARG"}
COLOR_MAP = "PiYG"
PSEUDOCOUNT = 1e-6

# global style
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})
# ----------------------------


def parse_surface_pdb(path):
    """Parse *_surf1.pdb and return set of (chain,resnum) residues found on the surface."""
    res = set()
    if not os.path.exists(path):
        return res
    with open(path) as fh:
        for line in fh:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            chain = line[21].strip() or "-"
            resnum = line[22:26].strip()
            res.add((chain, resnum))
    return res


def parse_full_pdb_resnames(path):
    """Parse full PDB and return dict mapping (chain,resnum) -> resname."""
    d = {}
    if not os.path.exists(path):
        return d
    with open(path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            resname = line[17:20].strip().upper()
            chain = line[21].strip() or "-"
            resnum = line[22:26].strip()
            key = (chain, resnum)
            if key not in d:
                d[key] = resname
    return d


def parse_rsa(path):
    """
    Parse NACCESS-style .rsa file using fixed columns.

    Example line:
    RES MET A   1   178.91  92.2 148.96  95.1 ...

    Columns (0-based indices):
      0-2   : 'RES'
      4-6   : residue name (3-letter)
      8     : chain ID
      9-12  : residue number
      13-22 : all-atom ASA (absolute)
    """
    out = {}
    if not os.path.exists(path):
        return out

    with open(path) as fh:
        for raw in fh:
            if not raw.strip():
                continue
            if not raw.lstrip().startswith("RES"):
                continue

            line = raw.rstrip("\n")
            if len(line) < 20:
                continue

            try:
                resname = line[4:7].strip().upper()
                chain = line[8].strip() or "-"
                resnum = line[9:13].strip()
                abs_str = line[13:22].strip()
                if not abs_str:
                    continue
                abs_val = float(abs_str)
                key = (chain, resnum)
                out[key] = (resname, abs_val)
            except Exception:
                continue

    return out


def compute_propensity(layers_dir):
    """Compute flip counts and np.log propensity for each canonical isoform present in layers_dir."""
    surf_files = sorted([f for f in os.listdir(layers_dir) if f.endswith("_surf1.pdb")])
    surf_files = [f for f in surf_files if f.replace("_surf1.pdb", "") in ISO_LABELS]
    if not surf_files:
        raise SystemExit("No *_surf1.pdb files for canonical isoforms found under: " + layers_dir)

    results = []
    iso_flips = {}

    for sf in surf_files:
        iso = sf.replace("_surf1.pdb", "")
        surf_path = os.path.join(layers_dir, sf)
        full_pdb = os.path.join(layers_dir, iso + ".pdb")

        surf_set = parse_surface_pdb(surf_path)
        full_res = parse_full_pdb_resnames(full_pdb)

        flips_on_surface = sum(1 for k in surf_set if (k in full_res and full_res[k] in TITRATABLE))
        total_on_surface = len(surf_set)
        flips_in_iso = sum(1 for _, v in full_res.items() if v in TITRATABLE)

        results.append(
            OrderedDict(
                [
                    ("iso", iso),
                    ("flips_on_surface", flips_on_surface),
                    ("total_on_surface", total_on_surface),
                    ("flips_in_iso", flips_in_iso),
                ]
            )
        )
        iso_flips[iso] = flips_in_iso

    total_flips_all = sum(iso_flips.values()) if iso_flips else 0

    for r in results:
        A = r["flips_on_surface"]
        B = r["total_on_surface"]
        C = r["flips_in_iso"]
        frac_surface = (A + PSEUDOCOUNT) / (B + PSEUDOCOUNT) if B > 0 else PSEUDOCOUNT
        background_frac = (C + PSEUDOCOUNT) / (total_flips_all + PSEUDOCOUNT) if total_flips_all > 0 else PSEUDOCOUNT
        r["propensity"] = np.log(frac_surface / background_frac)
        r["total_flips_all"] = total_flips_all

    return results


def compute_ASA(layers_dir, rsa_dir):
    """Compute total surface ASA and titratable surface ASA using .rsa files."""
    results = []
    for iso in ISO_LABELS:
        surf_pdb = os.path.join(layers_dir, iso + "_surf1.pdb")
        rsa_file = os.path.join(rsa_dir, iso + ".rsa")
        surf_set = parse_surface_pdb(surf_pdb)
        rsa_map = parse_rsa(rsa_file)

        total_asa = 0.0
        tit_asa = 0.0
        missing = 0
        for key in surf_set:
            if key in rsa_map:
                resname, abs_val = rsa_map[key]
                total_asa += abs_val
                if resname in TITRATABLE:
                    tit_asa += abs_val
            else:
                # fallback: match by residue number only (ignoring chain) if necessary
                found = False
                for rsa_key, (rnm, abs_v) in rsa_map.items():
                    if rsa_key[1] == key[1]:
                        total_asa += abs_v
                        if rnm in TITRATABLE:
                            tit_asa += abs_v
                        found = True
                        break
                if not found:
                    missing += 1
        results.append(
            OrderedDict(
                [
                    ("iso", iso),
                    ("total_asa", total_asa),
                    ("tit_asa", tit_asa),
                    ("tit_pct", (tit_asa / total_asa * 100.0) if total_asa > 0 else 0.0),
                    ("missing_rsa_hits", missing),
                ]
            )
        )
    return results


def _prettify_axes(ax):
    """Remove top/right spines for a cleaner aesthetic."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_two_panel(prop_results, asa_results, outdir):
    os.makedirs(outdir, exist_ok=True)
    order = list(ISO_LABELS.keys())
    prop_sorted = [r for k in order for r in prop_results if r["iso"] == k]
    asa_sorted = [r for k in order for r in asa_results if r["iso"] == k]

    labels = [ISO_LABELS[r["iso"]] for r in prop_sorted]
    vals = [r["propensity"] for r in prop_sorted]

    fig = plt.figure(figsize=(13, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.32)

    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])

    _prettify_axes(axA)
    _prettify_axes(axB)

    # Panel A: propensity
    maxabs = max(abs(min(vals)), abs(max(vals))) if vals else 1.0
    norm = TwoSlopeNorm(vmin=-maxabs, vcenter=0.0, vmax=maxabs)
    cmap = plt.get_cmap(COLOR_MAP)

    x = np.arange(len(vals))
    bars = axA.bar(x, vals, color=cmap(norm(vals)), edgecolor="black", linewidth=0.6)
    axA.axhline(0, color="black", linewidth=0.7, linestyle="--")
    axA.set_xticks(x)
    axA.set_xticklabels(labels, rotation=30, ha="right")
    axA.set_ylabel("Log propensity")
    axA.set_title(
        "A) Surface flip propensity per isoform\n(side-chain atoms only; D,E,H,K,R)",
        loc="left",
        fontweight="bold",
    )
    axA.yaxis.grid(True, linestyle=":", linewidth=0.7, alpha=0.5)

    # label bars with propensity only
    y_span = max(0.15, maxabs)
    for i, rect in enumerate(bars):
        v = vals[i]
        axA.text(
            rect.get_x() + rect.get_width() / 2,
            v + 0.03 * y_span,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # ensure labels stay inside y-limits
    if vals:
        ymin = min(0, min(vals) - 0.10 * y_span)
        ymax = max(vals) + 0.20 * y_span
        axA.set_ylim(ymin, ymax)

    # colorbar inset under panel A
    cax = inset_axes(
        axA,
        width="60%",
        height="4%",
        loc="lower center",
        bbox_to_anchor=(0.5, -0.16, 0.6, 0.12),
        bbox_transform=axA.transAxes,
    )
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Log propensity (neg → pos)", fontsize=10)

    # Panel B: ASA bars (total vs titratable)
    labelsB = [ISO_LABELS[r["iso"]] for r in asa_sorted]
    total_asa = [r["total_asa"] for r in asa_sorted]
    tit_asa = [r["tit_asa"] for r in asa_sorted]
    perc = [r["tit_pct"] for r in asa_sorted]

    xx = np.arange(len(labelsB))
    width = 0.36
    total_color = "#377eb8"   # blue
    tit_color = "#ff7f00"     # orange

    axB.bar(xx - width / 2, total_asa, width=width, edgecolor="black",
            color=total_color, linewidth=0.6, label="Total surface ASA (Å²)")
    axB.bar(xx + width / 2, tit_asa, width=width, edgecolor="black",
            color=tit_color, linewidth=0.6, label="Titratable surface ASA (Å²)")

    if total_asa:
        max_total = max(total_asa)
        axB.set_ylim(0, max_total * 1.18)
    else:
        max_total = 1.0

    # annotate percentage on titratable bars – clearly above bars
    label_offset = 0.04 * max_total
    for i, p in enumerate(perc):
        axB.text(
            xx[i] + width / 2,
            tit_asa[i] + label_offset,
            f"{p:.1f}%",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    axB.set_xticks(xx)
    axB.set_xticklabels(labelsB, rotation=25, ha="right")
    axB.set_ylabel("Accessible surface area (Å²)")
    axB.set_title("B) Surface ASA (surface residues only)", loc="left", fontweight="bold")
    axB.grid(False)

    # legend (colour code) just below the x-axis of panel B
    axB.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        borderaxespad=0.0,
        ncol=2,
    )

    try:
        axA.set_box_aspect(1)
        axB.set_box_aspect(1)
    except Exception:
        pass

    # tighter layout (no extra bottom space reserved for meaning box)
    fig.tight_layout(rect=[0.02, 0.03, 0.98, 0.98])

    out_png = os.path.join(outdir, "propensity_asa_final.png")
    out_svg = os.path.join(outdir, "propensity_asa_final.svg")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    print("Wrote:", out_png, out_svg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", required=True, help="directory containing *_surf1.pdb and .pdb files")
    p.add_argument("--rsa", required=True, help="directory containing .rsa files (one per isoform: e.g. 1t5a.rsa)")
    p.add_argument("--outdir", default="propensity_plots")
    args = p.parse_args()

    prop = compute_propensity(args.layers)
    asa = compute_ASA(args.layers, args.rsa)
    plot_two_panel(prop, asa, args.outdir)


if __name__ == "__main__":
    main()

