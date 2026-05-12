# ======================================================
# rmsd.tcl
# ======================================================
#
# Purpose:
#     Computes RMSD trajectories for pyruvate kinase
#     molecular dynamics simulations using VMD.
#
# Features:
#     - Backbone RMSD calculation
#     - Frame-wise RMSD analysis
#     - Time-series output generation
#
# Required files:
#     structure.pdb
#     output.xtc
#
# Where to run:
#     Run inside the trajectory directory.
#
# Example directory:
#     prod/
#         structure.pdb
#         output.xtc
#
# Usage:
#     vmd -dispdev text -e rmsd.tcl
#
# Outputs:
#     rmsd.dat
#
# Notes:
#     Modify atom selections if needed:
#         protein and backbone
#
# ======================================================

# Load the structure
mol new structure.pdb

# Delete the default representation
mol delrep 0 top

# Create a new representation
mol representation NewCartoon
mol color Structure
mol selection {not water}
mol material Opaque
mol addrep top

# Load the trajectory
mol addfile output.xtc

# Wait until the trajectory is fully loaded
while {[molinfo top get numframes] < 1001} {
    after 100
}

# Set up atom selections
set frame0 [atomselect top "protein and backbone and noh" frame 0]
set sel [atomselect top "protein and backbone and noh"]
set all [atomselect top all]

# Get the number of frames
set nf [molinfo top get numframes]

# Open output file for writing RMSD values
set outfile [open "rmsd_analysis.dat" w]

# Loop through each frame
for {set i 0} {$i < $nf} {incr i} {
    $sel frame $i
    $all frame $i
    $all move [measure fit $sel $frame0]
    set rmsd [measure rmsd $sel $frame0]
    puts $outfile "$i $rmsd"
}

# Close the output file
close $outfile

# Print completion message
puts "RMSD analysis completed and written to rmsd_analysis.dat"

