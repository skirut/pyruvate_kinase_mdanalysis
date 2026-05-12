# ======================================================
# load_molecule.tcl
# ======================================================
#
# Purpose:
#     Loads pyruvate kinase molecular dynamics trajectories
#     into VMD with predefined visualization settings.
#
# Visualization settings:
#     - Protein shown as NewCartoon
#     - Ligand shown as Licorice
#     - Water molecules excluded
#
# Required files:
#     structure.pdb
#     output.xtc
#
# Where to run:
#     Run inside the simulation trajectory directory.
#
# Example directory:
#     prod/
#         structure.pdb
#         output.xtc
#
# Usage:
#     vmd -e load_molecule.tcl
#
# Outputs:
#     Interactive VMD session for trajectory analysis
#     and visualization.
#
# Notes:
#     Ligand residue name is currently:
#         UNL
#
#     Modify:
#         mol selection {resname UNL}
#
#     if using a different ligand residue name.
#
# ======================================================
mol new structure.pdb
mol delrep 0 top
mol representation NewCartoon
mol color Structure
mol selection {not water}
mol material Opaque
mol addrep top
mol addfile output.xtc
