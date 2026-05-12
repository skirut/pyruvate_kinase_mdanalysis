# Molecular Dynamics Simulation Protocol

## Overview

This document describes the molecular dynamics (MD) simulation workflow used for pyruvate kinase isoform analyses under varying pH conditions and ligand-binding states.

---

# Software and Computational Environment

## Primary Software

| Software | Purpose |
|---|---|
| HTMD v2.0.3 | System preparation |
| ACEMD v3.7.6 | MD simulations |
| AmberTools | Ligand parameterization |
| MODELLER v10.4 | Missing residue modeling and mutations |
| MDAnalysis | Trajectory analysis |
| MDTraj | Structural analysis |
| VMD | Visualization and energy analysis |
| DSSP | Secondary structure analysis |
| PyMOL | Structural alignment and visualization |

---

# Protein Systems

The following human pyruvate kinase isoforms were analyzed:

| Isoform | PDB ID |
|---|---|
| PKL | 7FRX |
| PKR | 2VGB |
| PKM1 | 3SRF |
| PKM2 | 1T5A |

Mutations analyzed:

- PKM2 R516C
- PKM2 P517H
- PKR R559Q

---

# Structure Preparation

## Missing Residue Modeling

Structures containing unresolved loops or missing residues were modeled using MODELLER v10.4.

## Validation

Modeled structures were validated using:

- ERRAT
- Ramachandran analysis
- ProSA-web

---

# Ligand Preparation

## Ligand

Fructose-1,6-bisphosphate (FBP) was used as the allosteric activator.

## Parameterization Workflow

Ligand topology and parameters were generated using AmberTools:

- GAFF2 force field
- AM1-BCC charges
- Antechamber for atom typing
- parmchk2 for missing parameters
- tleap for topology generation

Distinct protonation states were generated for each simulation pH.

---

# Protonation States

Protein protonation states were assigned using:

- PropKa v3.5.1
- Manual inspection of local hydrogen bonding

Histidine residues were assigned as:

- HID
- HIE
- HIP

depending on predicted pKa and local environment.

---

# System Preparation

Systems were prepared using HTMD workflows.

## Solvation

- TIP3P water model
- Cubic solvent box
- Minimum 10 Å padding from protein surface

## Neutralization

Systems were neutralized using:

- Na+
- Cl− counterions

---

# Force Fields

| Component | Force Field |
|---|---|
| Protein | AMBER ff14SB |
| Ligand | GAFF2 |

---

# Molecular Dynamics Protocol

## Energy Minimization

Systems were minimized using:

- Steepest descent
- Conjugate gradient algorithms

## Equilibration

Equilibration was performed in stages:

1. NVT heating
2. NPT equilibration
3. Unrestrained equilibration

Simulation temperature:

- 300 K

---

# Production Simulations

## Production Parameters

| Parameter | Value |
|---|---|
| Ensemble | NVT |
| Temperature | 300 K |
| Timestep | 4 fs |
| Production length | 300 ns |
| PME cutoff | 10 Å |

Long-range electrostatics were treated using Particle Mesh Ewald (PME).

SHAKE constraints were applied to hydrogen-containing bonds.

Temperature was controlled using a Langevin thermostat.

---

# Simulation Conditions

Simulations were performed at:

- pH 2
- pH 3
- pH 5
- pH 7

States simulated:

- Apo
- FBP-bound

---

# Total Sampling

| Category | Value |
|---|---|
| Total simulations | 56 |
| Simulation length | 300 ns each |
| Total sampling | 16.8 μs |

---

# Hardware

Simulations were executed on:

- NVIDIA GeForce RTX 3060 GPU
- Debian Linux 12.10 (64-bit)

---

# Trajectory Analyses

Analyses performed:

- RMSD
- RMSF
- Radius of gyration
- Hydrogen bond persistence
- COM contacts
- DSSP secondary structure evolution
- Surface accessibility analysis
- Binding energy calculations

---

# Repository Workflow

Simulation scripts:

```text
scripts/simulation/
```

Structural analyses:

```text
scripts/structural_analysis/
```

Dimensionality reduction analyses:

```text
scripts/dimensionality_reduction/
```

Trajectory analyses:

```text
scripts/analysis/
```

---

# Notes

This repository contains representative scripts and workflows used in the pyruvate kinase conformational dynamics study.

Large trajectory files and raw simulation outputs are not included due to repository size limitations.
