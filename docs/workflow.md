# Pyruvate Kinase MD Workflow

## 1. Structure Retrieval and Modeling

PDB structures:
- PKL: 7FRX
- PKR: 2VGB
- PKM1: 3SRF
- PKM2: 1T5A

Missing residues were modeled using MODELLER.

Validation:
- ERRAT
- Ramachandran analysis
- ProSA-web

---

## 2. Mutation Modeling

Mutations:
- PKM2 R516C
- PKM2 P517H
- PKR R559Q

Mutations were introduced using MODELLER.

---

## 3. Ligand Preparation

Ligand:
- Fructose-1,6-bisphosphate (FBP)

Parameterization:
- AmberTools
- GAFF2
- AM1-BCC charges

---

## 4. Molecular Dynamics Simulations

Software:
- HTMD
- ACEMD

Force field:
- AMBER ff14SB

Water model:
- TIP3P

Simulation conditions:
- pH 2, 3, 5, 7
- Apo and ligand-bound states
- 300 ns production runs

Total simulations:
- 56 systems
- 16.8 μs cumulative sampling

---

## 5. Structural Analysis

Performed analyses:
- RMSD
- RMSF
- Radius of gyration
- Hydrogen bonds
- COM contacts
- DSSP
- Surface accessibility

---

## 6. Dimensionality Reduction

Methods:
- PCA
- t-SNE
- UMAP

Integrated conformational landscape analysis performed using custom Python scripts.

---

## 7. Visualization

Visualization tools:
- VMD
- Matplotlib
- PyMOL
