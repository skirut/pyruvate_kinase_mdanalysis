#!/usr/bin/env python3
"""
Purpose:
    Performs integrated conformational landscape analysis
    using combined structural and interaction features.

Features used:
    - RMSD
    - RMSF
    - Radius of Gyration (Rg)
    - Binding Energy
    - COM distance
    - Contacts
    - Hydrogen bonds
    - DSSP secondary structure fractions

Dimensionality reduction:
    - PCA
    - t-SNE
    - UMAP

Where to run:
    Run after all structural and interaction analyses
    have completed successfully.

Required input files:
    analysis/PCA_FINAL/features_metadata.tsv
    analysis/contacts/contacts_summary.csv
    analysis/com/com_summary.csv
    analysis/hbond/hbonds_summary.csv

Outputs:
    - PCA plots
    - t-SNE plots
    - UMAP plots
    - Integrated feature matrix

Output directory:
    analysis/PCA_FINAL/

Usage:
    python global_pca_tsne_umap_integrated_annotated_consistent.py
"""
"""
global_pca_tsne_umap_integrated_annotated_consistent.py

Integrated conformational landscape analysis using PRECOMPUTED features:
RMSD, RMSF, Rg, Binding Energy,
COM, Contacts, HBonds,
DSSP Helix / Coil / Sheet

Dimensionality reduction:
- PCA
- t-SNE
- UMAP

Consistent visual encoding:
- Marker shape = pH
- Color = PK isoform
- Bound   = filled marker (isoform color, black edge)
- Unbound = empty marker (colored edge = isoform)
"""

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.impute import SimpleImputer

import umap
import matplotlib.pyplot as plt

# ======================================================
# PATHS
# ======================================================
BASE = Path("/media/simulations/pyruvatekinase")

OUTDIR = BASE / "analysis/PCA_FINAL"
OUTDIR.mkdir(parents=True, exist_ok=True)

STRUCT_FEATURES = OUTDIR / "features_metadata.tsv"

CONTACTS_SUM = BASE / "analysis/contacts/contacts_summary.csv"
COM_SUM      = BASE / "analysis/com/com_summary.csv"
HBONDS_SUM   = BASE / "analysis/hbond/hbonds_summary.csv"

# ======================================================
# VISUAL MAPS
# ======================================================
PH_MARKERS = {
    2.0: "o",   # circle
    3.0: "^",   # triangle
    5.0: "s",   # square
    7.0: "D"    # diamond
}

ENZ_COLORS = {
    "PKM2": "red",
    "PKM1": "blue",
    "PKR":  "green",
    "PKL":  "orange"
}

# ======================================================
# PDB → ISOFORM MAP
# ======================================================
ENZYME_MAP = {
    "1t5a": "PKM2",
    "3srf": "PKM1",
    "2vgb": "PKR",
    "7frx": "PKL"
}

# ======================================================
# METADATA PARSER
# ======================================================
def parse_meta(system_name):
    pdb_id = system_name.split("_")[0].lower()
    enz = ENZYME_MAP.get(pdb_id, "UNK")
    state = "Bound" if "bound" in system_name.lower() else "Unbound"
    return enz, state

# ======================================================
# MAIN
# ======================================================
def main():

    print("[INFO] Loading structural features")
    df = pd.read_csv(STRUCT_FEATURES, sep="\t")

    df["rowkey"] = df["system"].str.replace(r"_pH.*$", "", regex=True)
    df["pH"] = df["pH"].astype(float)

    df = df.drop(columns=[c for c in ["COM", "Contacts", "HBonds"] if c in df.columns])

    print("[INFO] Loading interaction summaries")

    contacts = pd.read_csv(CONTACTS_SUM)[["rowkey", "pH", "mean_count"]]
    contacts = contacts.rename(columns={"mean_count": "Contacts"})
    contacts["pH"] = contacts["pH"].astype(float)

    com = pd.read_csv(COM_SUM)[["rowkey", "pH", "mean_nm"]]
    com = com.rename(columns={"mean_nm": "COM"})
    com["pH"] = com["pH"].astype(float)

    hb = pd.read_csv(HBONDS_SUM)[["rowkey", "pH", "mean_count"]]
    hb = hb.rename(columns={"mean_count": "HBonds"})
    hb["pH"] = hb["pH"].astype(float)

    df = df.merge(contacts, on=["rowkey", "pH"], how="left")
    df = df.merge(com,      on=["rowkey", "pH"], how="left")
    df = df.merge(hb,       on=["rowkey", "pH"], how="left")

    FEATURES = [
        "RMSD", "RMSF", "Rg",
        "BindingEnergy",
        "COM", "Contacts", "HBonds",
        "Helix", "Coil", "Sheet"
    ]

    X = df[FEATURES].values
    X = SimpleImputer(strategy="median").fit_transform(X)
    X = StandardScaler().fit_transform(X)

    # ---------------- PCA ----------------
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X)
    df["PC1"], df["PC2"] = pcs[:, 0], pcs[:, 1]

    # ---------------- t-SNE ----------------
    tsne = TSNE(
        n_components=2,
        perplexity=15,
        random_state=42,
        init="pca",
        learning_rate="auto"
    )
    tsn = tsne.fit_transform(X)
    df["TSNE1"], df["TSNE2"] = tsn[:, 0], tsn[:, 1]

    # ---------------- UMAP ----------------
    um = umap.UMAP(
        n_components=2,
        n_neighbors=10,
        min_dist=0.15,
        metric="euclidean",
        random_state=42
    )
    umc = um.fit_transform(X)
    df["UMAP1"], df["UMAP2"] = umc[:, 0], umc[:, 1]

    df.to_csv(OUTDIR / "final_matrix_PCA_tSNE_UMAP.tsv", sep="\t", index=False)

    # ==================================================
    # CONSISTENT SCATTER FUNCTION
    # ==================================================
    def annotated_scatter(x, y, xlabel, ylabel, title, fname):
        plt.figure(figsize=(9, 8))

        for i, r in df.iterrows():
            enz, state = parse_meta(r["system"])
            ph = r["pH"]

            plt.scatter(
                x.iloc[i],
                y.iloc[i],
                marker=PH_MARKERS[ph],
                s=160,
                facecolors=ENZ_COLORS[enz] if state == "Bound" else "none",
                edgecolors="black" if state == "Bound" else ENZ_COLORS[enz],
                linewidths=2.2,
                alpha=0.9
            )

            plt.text(
                x.iloc[i] + 0.03,
                y.iloc[i] + 0.03,
                r["system"],
                fontsize=7
            )

        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUTDIR / fname, dpi=300)
        plt.close()

    # ---------------- PLOTS ----------------
    annotated_scatter(
        df["PC1"], df["PC2"],
        f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)",
        f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)",
        "Global PCA",
        "PCA_global_annotated.png"
    )

    annotated_scatter(
        df["TSNE1"], df["TSNE2"],
        "t-SNE 1", "t-SNE 2",
        "Global t-SNE",
        "tSNE_global_annotated.png"
    )

    annotated_scatter(
        df["UMAP1"], df["UMAP2"],
        "UMAP 1", "UMAP 2",
        "Global UMAP",
        "UMAP_global_annotated.png"
    )

    print("[DONE] PCA + t-SNE + UMAP completed with colored borders for unbound states")

# ======================================================
if __name__ == "__main__":
    main()

