# Binding Energy Calculation Protocol

## Purpose

This workflow calculates protein–ligand interaction energies
from pyruvate kinase molecular dynamics trajectories
using the VMD NAMD Energy plugin.

---

## Required Files

- structure.prmtop
- structure.pdb
- output.xtc

---

## Step 1 — Load System in VMD

```bash
vmd structure.prmtop structure.pdb output.xtc
```

---

## Step 2 — Open NAMD Energy Plugin

In VMD:

Extensions → Analysis → NAMD Energy

If plugin is unavailable:

Tk Console:

```tcl
namdenergy
```

---

## Step 3 — Configure Parameters

Selections:

```text
protein
resname UNL
```

Energy terms:
- electrostatic (elec)
- van der Waals (vdw)

Stride:
```text
10
```

Output:
```text
binding_energy.dat
```

---

## Step 4 — Run Calculation

Click:

```text
Run job locally
```

---

## Output Format

Example:

```text
#Frame   Elec(kcal/mol)   VdW(kcal/mol)   Total
0        -120.34          -34.21          -154.55
10       -118.67          -35.05          -153.72
```

---

## Step 5 — Post-processing

Use:

```bash
python binding_energy.py
```

to:
- average interaction energies
- generate plots
- compute statistics
- create publication-quality figures

---

## Notes

Current ligand residue name:
```text
UNL
```

Modify selections if using different ligand names.

mol new structure.pdb
mol delrep 0 top
mol representation NewCartoon
mol color Structure
mol selection {not water}
mol material Opaque
mol addrep top
mol representation Licorice
mol color Name
mol selection {resname UNL}
mol material Opaque
mol addrep top
mol addfile output.xtc
