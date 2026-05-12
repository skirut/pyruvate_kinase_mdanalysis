"""
Purpose:
    Introduces disease-associated mutations
    into pyruvate kinase crystal structures
    using MODELLER.

Mutations included:
    PKM2:
        - R73P
        - R516C
        - P517H

    PKR:
        - R116L
        - K313Q
        - D339H
        - R559Q

Workflow:
    - Separates protein and ligand coordinates
    - Applies mutations using MODELLER
    - Renumbers residues back to original PDB numbering
    - Reattaches ligand coordinates
    - Saves final mutant structures

Where to run:
    Run in the directory containing
    the original bound PDB structures.

Required input files:
    1t5a_bound.pdb
    2vgb_bound.pdb

Outputs:
    *_mutant.pdb

Usage:
    python mutate_structure.py

Dependencies:
    MODELLER
"""

from modeller import *
from modeller.scripts import complete_pdb
import os

# === Environment setup ===
env = Environ()
env.io.atom_files_directory = ['.']  # look for PDBs in current folder
env.libs.topology.read(file='$(LIB)/top_heav.lib')
env.libs.parameters.read(file='$(LIB)/par.lib')

# === Define PDBs and mutations ===
# Format: 'pdb_file': (start_residue_number, [(res_num, chain, new_res, label_suffix), ...])
mutation_plan = {
    '1t5a_bound.pdb': (1, [(73,  'A', 'PRO', 'R73P'),
                            (516, 'A', 'CYS', 'R516C'),
                            (517, 'A', 'HIS', 'P517H')]),
    '2vgb_bound.pdb': (47, [(116, 'A', 'LEU', 'R116L'),
                             (313, 'A', 'GLN', 'K313Q'),
                             (339, 'A', 'HIS', 'D339H'),
                             (559, 'A', 'GLN', 'R559Q')]),
}

# === Function to renumber residues ===
def renumber_pdb_residues(pdb_file, offset, output_file):
    """Fix residue numbering back to original PDB numbering"""
    with open(pdb_file, 'r') as fin, open(output_file, 'w') as fout:
        for line in fin:
            if line.startswith(('ATOM', 'HETATM')):
                try:
                    res_num = int(line[22:26])
                    new_res_num = res_num + offset
                    line = f"{line[:22]}{new_res_num:4d}{line[26:]}"
                except ValueError:
                    pass
            fout.write(line)

# === Loop over all PDBs and mutations ===
for pdb_file, (start_residue_number, mutations) in mutation_plan.items():
    offset = start_residue_number - 1
    print(f"\n=== Processing {pdb_file} ===")

    # Step 0: Extract ligand lines (HETATM) and protein lines (ATOM)
    ligand_lines = []
    protein_lines = []
    with open(pdb_file, 'r') as f:
        for line in f:
            if line.startswith('HETATM'):
                ligand_lines.append(line)
            elif line.startswith('ATOM') or line.startswith('TER') or line.startswith('END'):
                protein_lines.append(line)

    # Write protein-only PDB for Modeller
    protein_only_pdb = f"protein_only_{pdb_file}"
    with open(protein_only_pdb, 'w') as f:
        f.writelines(protein_lines)

    # Step 1: Read protein structure
    mdl = complete_pdb(env, protein_only_pdb)

    # Step 2: Apply mutations
    for res_num, chain, new_res, suffix in mutations:
        modeller_resi = res_num - offset
        print(f"\n>>> Mutating residue {res_num} (model res {modeller_resi}) in chain {chain} to {new_res}")
        try:
            res = mdl.chains[chain].residues[str(modeller_resi)]
        except KeyError:
            print(f"Residue {modeller_resi} in chain {chain} not found in {pdb_file}")
            continue

        sel = selection(res)
        sel.mutate(residue_type=new_res)

    # Step 3: Save protein-only mutated structure temporarily
    temp_pdb = f"temp_{os.path.splitext(pdb_file)[0]}.pdb"
    final_pdb = f"{os.path.splitext(pdb_file)[0]}_mutant.pdb"
    mdl.write(file=temp_pdb)

    # Step 4: Renumber residues back to original numbering
    renumber_pdb_residues(temp_pdb, offset, final_pdb)
    os.remove(temp_pdb)

    # Step 5: Append ligand lines **before END**
    with open(final_pdb, 'r') as f:
        lines = f.readlines()

    # Locate END record
    end_index = None
    for i, line in enumerate(lines):
        if line.startswith("END"):
            end_index = i
            break

    if end_index is not None:
        lines = lines[:end_index] + ligand_lines + lines[end_index:]
    else:
        lines += ligand_lines + ["END\n"]

    with open(final_pdb, 'w') as f:
        f.writelines(lines)

    print(f"Saved mutant structure with ligands: {final_pdb}")

print("\n=== All mutations processed! ===")

