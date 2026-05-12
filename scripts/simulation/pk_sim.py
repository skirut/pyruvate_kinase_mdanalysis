"""
Purpose:
    Performs apo molecular dynamics simulations
    for pyruvate kinase systems across
    multiple pH conditions.

Workflow:
    - Protein preparation using HTMD
    - Protonation-state assignment
    - Solvation
    - Amber topology generation
    - Equilibration
    - 300 ns production simulations

Simulation engine:
    HTMD + ACEMD

Where to run:
    Run inside the directory containing
    pyruvate kinase apo PDB structures.

Required directory structure:
    /media/simulations/pyruvatekinase/
        └── structures/
            ├── 1t5a.pdb
            ├── 2vgb.pdb
            ├── 3srf.pdb
            └── 7frx.pdb

Simulation conditions:
    - pH 2.0
    - pH 3.0
    - pH 5.0
    - pH 7.0

Simulation parameters:
    - Equilibration: 20 ns
    - Production: 300 ns
    - Temperature: 300 K

Outputs:
    - Amber topology files
    - Solvated systems
    - Equilibration trajectories
    - Production trajectories
    - Simulation logs

Generated directories:
    build-amber/
    equil/
    prod/

Usage:
    python pk_sim.py

Dependencies:
    HTMD
    ACEMD
    AmberTools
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
        protein = Molecule(os.path.join(self.base_dir, f'{self.pdb_id}.pdb'))
        protein.filter('protein')
        protein_op = systemPrepare(protein, pH=pH)
        protein_seg = autoSegment(protein_op)
        protein_solv = solvate(protein_seg, pad=10)

        amber_dir = os.path.join(self.base_dir, f'{self.pdb_id}_pH{pH}', 'build-amber')
        amber.build(protein_solv, outdir=amber_dir)
        return amber_dir

    def equilibrate(self, build_dir, pH):
        self.log(f"Starting equilibration for {self.pdb_id} at pH {pH}...")
        equil_dir = os.path.join(self.base_dir, f'{self.pdb_id}_pH{pH}', 'equil')
        md = Equilibration()
        md.runtime = 20  
        md.timeunits = 'ns'
        #md.timestep = 2  
        md.temperature = 300
        md.useconstantratio = False
        md.write(build_dir, equil_dir)
        local = LocalGPUQueue()
        local.submit(equil_dir)
        local.wait()
        return equil_dir

    def production(self, equil_dir, pH):
        self.log(f"Starting production run for {self.pdb_id} at pH {pH}...")
        prod_dir = os.path.join(self.base_dir, f'{self.pdb_id}_pH{pH}', 'prod')
        md = Production()
        md.runtime = 300  # 300ns
        md.timeunits = 'ns'
        #md.timestep = 2  # 2 fs
        md.temperature = 300
        md.acemd.bincoordinates = 'output.coor'
        md.acemd.extendedsystem = 'output.xsc'
        md.write(equil_dir, prod_dir)
        local = LocalGPUQueue()
        local.submit(prod_dir)
        local.wait()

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

folder_path = '/media/simulations/pyruvatekinase/structures'
log_file = os.path.join(folder_path, 'simulation_log.txt')
pdb_files = get_pdb_files_from_directory(folder_path)
pdb_ids = [os.path.splitext(f)[0] for f in pdb_files]

for pdb_id in pdb_ids:
    simulation = MolecularSimulation(pdb_id, folder_path, log_file)
    simulation.run()

