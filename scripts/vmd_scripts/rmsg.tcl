# ======================================================
# rmsg.tcl
# ======================================================
#
# Purpose:
#     Computes Radius of Gyration (Rg)
#     for pyruvate kinase molecular dynamics trajectories.
#
# Features:
#     - Global compactness analysis
#     - Time-resolved structural stability
#     - Folding/expansion behavior
#
# Required files:
#     structure.pdb
#     output.xtc
#
# Where to run:
#     Run inside the simulation trajectory directory.
#
# Usage:
#     vmd -dispdev text -e rmsg.tcl
#
# Outputs:
#     rg.dat
#
# ======================================================
set sel "protein"
set outfile [open rmsg.dat w]
set nf [molinfo top get numframes]
set select [atomselect top "$sel"]
for {set i 0} {$i < $nf} {incr i} {
    $select frame $i
    puts $outfile "[measure rgyr $select]"
}
close $outfile
puts "All Done!"

