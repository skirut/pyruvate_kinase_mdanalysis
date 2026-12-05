# Pyruvate Kinase Conformational Landscape Analysis

Computational framework for large-scale molecular dynamics analysis of human pyruvate kinase isoforms under varying pH conditions and allosteric states.

---

## Overview

This repository contains scripts, workflows, and analysis pipelines used to investigate the structural dynamics, conformational landscapes, allosteric regulation, and pH-dependent behavior of pyruvate kinase isoforms.

The study integrates:

- Molecular dynamics simulations
- Structural modeling
- Mutation analysis
- Surface accessibility analysis
- Secondary structure analysis
- Energetic profiling
- Dimensionality reduction
- Conformational landscape visualization

A cumulative **16.8 μs** of molecular dynamics simulations was performed across 56 independent simulation systems.

---

## Studied Isoforms

| Isoform | PDB ID |
|---|---|
| PKL | 7FRX |
| PKR | 2VGB |
| PKM1 | 3SRF |
| PKM2 | 1T5A |

---

## Simulated Conditions

- pH 2
- pH 3
- pH 5
- pH 7

Simulation states:
- Apo
- FBP-bound

Mutations:
- PKM2 R516C
- PKM2 P517H
- PKR R559Q

---

## Repository Structure

```text
scripts/
├── analysis/
├── dimensionality_reduction/
├── simulation/
├── structural_analysis/
└── vmd_scripts/

docs/
├── workflow.md
└── simulation_protocol.md

environment/
└── environment.yml
```

---

## Major Analyses

### Structural Analyses

- RMSD
- RMSF
- Radius of gyration
- Hydrogen bond persistence
- Center-of-mass contacts
- DSSP secondary structure evolution
- Surface residue accessibility
- Residue propensity analysis

### Dimensionality Reduction

- t-SNE
- UMAP

---

## Software and Tools

- MODELLER
- HTMD
- ACEMD
- AmberTools
- MDAnalysis
- MDTraj
- VMD
- PyMOL
- DSSP

---

## Installation

Clone repository:

```bash
git clone <repository_url>
cd pyruvate-kinase-md-analysis
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Or recreate conda environment:

```bash
conda env create -f environment/environment.yml
```

---

## Example Usage

### RMSD/RMSF Analysis

```bash
python scripts/analysis/analyse_rmsd_rmsf_grouped.py
```

### DSSP Analysis

```bash
python scripts/structural_analysis/dssp.py
```
### Global Conformational Landscape Analysis

```bash
python scripts/dimensionality_reduction/global_pca_tsne_umap_integrated_annotated_consistent.py
```

---


## Author

Kiruthiga Shankar Kumar
SRM University AP

---

## Citation

Kiruthiga Shankar Kumar, Naga Bhushana Rao Karampudi; Molecular Dynamics Simulation Studies of Pyruvate Kinase Isoforms: Exploring Their Structural and Functional Dynamics in Cancer Metabolism. ACS Omega 2026; https://doi.org/10.1021/acsomega.6c10287
