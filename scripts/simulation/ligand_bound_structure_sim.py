"""
Purpose:
    Performs ligand-bound molecular dynamics simulations
    for pyruvate kinase systems complexed with
    fructose-1,6-bisphosphate (FBP).

Workflow:
    - Removes crystallographic ligand
    - Prepares protein using HTMD
    - Loads pH-specific ACPYPE ligand parameters
    - Solvates system
    - Builds Amber topology
    - Performs equilibration
    - Runs 300 ns production simulations

Simulation engine:
    HTMD + ACEMD

Where to run:
    Run inside the directory containing
    ligand-bound pyruvate kinase PDB structures.

Required directory structure:
    /media/simulations/pyruvatekinase/
        ├── ligand_bound_structure/
        │   ├── 1t5a_bound.pdb
        │   ├── 2vgb_bound.pdb
        │   └── ...
        │
        └── ligand/
            ├── fbp_pH2_min.acpype/
            ├── fbp_pH3_min.acpype/
            ├── fbp_pH5_min.acpype/
            └── fbp_pH7_min.acpype/

Required ligand files:
    fbp_pH*_min_bcc_gaff2.mol2
    fbp_pH*_min_AC.frcmod

Simulation conditions:
    - pH 2.0
    - pH 3.0
    - pH 5.0
    - pH 7.0

Outputs:
    - Amber topology files
    - Equilibration trajectories
    - Production trajectories
    - Simulation logs

Generated directories:
    build-amber/
    equil/
    prod/

Usage:
    python ligand_bound_structure_sim.py

Dependencies:
    HTMD
    ACEMD
    AmberTools
    NumPy
"""


import os
import time
from htmd.ui import *
from htmd.protocols.equilibration_v3 import Equilibration
from htmd.protocols.production_v6 import Production
from datetime import datetime, timedelta

class MolecularSimulation:
    def __init__(self, pdb_id, base_dir, log_file):
        self.pdb_id = pdb_id
        self.base_dir = base_dir
        self.log_file = log_file

    def log(self, message):
        with open(self.log_file, 'a') as log:
            log.write(f"{datetime.now()}:{message}\n")
        print(message)

    def prepare_system(self, pH):
        self.log(f"Starting system preparation for {self.pdb_id} at pH {pH}..")
        
        # Load protein
        protein_path = os.path.join(self.base_dir, f'{self.pdb_id}.pdb')
        protein = Molecule(protein_path)
        protein.remove('resname FBP')  # remove original ligand
        self.log('Removed crystal FBP ligand')
        
        # Prepare protein system
        protein = systemPrepare(protein, pH=pH)
        protein = autoSegment(protein, sel='protein')
        protein.set('segid','W', sel='water')
        protein.set('segid','CA', sel='resname CA')

        # Select proper ACPYPE ligand file based on pH
        ligand_dir = f"/media/simulations/pyruvatekinase/ligand/fbp_pH{int(pH)}_min.acpype"
        ligand_mol2 = os.path.join(ligand_dir, f"fbp_pH{int(pH)}_min_bcc_gaff2.mol2")
        ligand_frcmod = os.path.join(ligand_dir, f"fbp_pH{int(pH)}_min_AC.frcmod")

        # Load ligand
        ligand = Molecule(ligand_mol2)
        ligand.set('segid', 'L')
        #ligand.set('resname', 'FBP')  # keep name consistent with crystal ligand

        # Combine protein and ligand
        system_mol = Molecule(name='combo')
        system_mol.append(protein)
        system_mol.append(ligand)

        # Solvate
        system_mol = solvate(system_mol, pad=10)

        # Prepare Amber parameters
        topos_amber = amber.defaultTopo() + [ligand_mol2]
        frcmods_amber = amber.defaultParam() + [ligand_frcmod]

        # Build Amber system
        amber_dir = os.path.join(self.base_dir, f'{self.pdb_id}_pH{pH}', 'build-amber')
        amber.build(system_mol, topo=topos_amber, param=frcmods_amber, outdir=amber_dir)
        
        self.log(f"Amber build completed at {amber_dir}")
        return amber_dir

    def equilibrate(self, build_dir, pH):
        self.log(f"Starting equilibration for {self.pdb_id} at pH {pH}...")
        equil_dir = os.path.join(self.base_dir, f'{self.pdb_id}_pH{pH}', 'equil')
        md = Equilibration()
        md.runtime = 10  # ns
        md.timeunits = 'ns'
        md.temperature = 300
        md.useconstantratio = False
        md.write(build_dir, equil_dir)

        # Submit to local GPU queue
        local = LocalGPUQueue()
        local.submit(equil_dir)
        local.wait()
        self.log(f"Equilibration completed for {self.pdb_id} at pH {pH}")
        return equil_dir

    def production(self, equil_dir, pH):
        self.log(f"Starting production run for {self.pdb_id} at pH {pH}...")
        prod_dir = os.path.join(self.base_dir, f'{self.pdb_id}_pH{pH}', 'prod')
        md = Production()
        md.runtime = 300  # ns
        md.timeunits = 'ns'
        md.temperature = 300
        md.acemd.bincoordinates = 'output.coor'
        md.acemd.extendedsystem = 'output.xsc'
        md.write(equil_dir, prod_dir)

        local = LocalGPUQueue()
        local.submit(prod_dir)
        local.wait()
        self.log(f"Production completed for {self.pdb_id} at pH {pH}")

    def run(self):
        pH_levels = [7.0, 5.0, 3.0, 2.0]
        total_start_time = time.time()

        for i, pH in enumerate(pH_levels):
            self.log(f"\nStarting simulations for {self.pdb_id} at pH {pH} ({i+1}/{len(pH_levels)})...")
            step_start_time = time.time()

            os.makedirs(os.path.join(self.base_dir, f'{self.pdb_id}_pH{pH}'), exist_ok=True)
            build_dir = self.prepare_system(pH)
            equil_dir = self.equilibrate(build_dir, pH)
            self.production(equil_dir, pH)

            step_duration = time.time() - step_start_time
            steps_remaining = len(pH_levels) - (i + 1)
            estimated_remaining_time = steps_remaining * step_duration
            estimated_completion_time = datetime.now() + timedelta(seconds=estimated_remaining_time)
            self.log(f"Completed simulations for {self.pdb_id} at pH {pH} in {step_duration:.2f} seconds.")
            self.log(f"Estimated time remaining: {timedelta(seconds=estimated_remaining_time)}. "
                     f"Estimated completion time: {estimated_completion_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

        total_duration = time.time() - total_start_time
        self.log(f"All simulations for {self.pdb_id} completed in {total_duration:.2f} seconds.")


def get_pdb_files_from_directory(directory):
    return [f for f in os.listdir(directory) if f.endswith('.pdb')]

# Main execution
folder_path = '/media/simulations/pyruvatekinase/ligand_bound_structure'
log_file = os.path.join(folder_path, 'simulation_log.txt')
pdb_files = get_pdb_files_from_directory(folder_path)
pdb_ids = [os.path.splitext(f)[0] for f in pdb_files]

for pdb_id in pdb_ids:
    simulation = MolecularSimulation(pdb_id, folder_path, log_file)
    simulation.run()

