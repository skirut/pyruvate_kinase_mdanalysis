# ======================================================
# rmsf.tcl
# ======================================================
#
# Purpose:
#     Computes per-residue RMSF values
#     for pyruvate kinase MD trajectories.
#
# Features:
#     - Residue flexibility analysis
#     - Backbone fluctuation measurements
#     - Per-residue RMSF profiles
#
# Required files:
#     structure.pdb
#     output.xtc
#
# Where to run:
#     Run inside the simulation trajectory directory.
#
# Usage:
#     vmd -dispdev text -e rmsf.tcl
#
# Outputs:
#     rmsf.dat
#
# Notes:
#     Default selection:
#         protein and backbone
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
set start_frame first
set end_frame last
set sel "protein"
set outfile [open rmsf.dat w]
set select [atomselect top "$sel"]
set nf [molinfo top get numframes]
set reslist [lsort -integer -unique [$select get resid]]
if {$start_frame == "first"} {
    set start_frame 0
}
if {$end_frame == "last"} {
    set end_frame [expr $nf - 1]
}
foreach res $reslist {
    set sel_tmp [atomselect top "$sel and resid $res"]
    set atomlist [$sel_tmp get index]
    set natoms [llength $atomlist]
    set rmsf_list [measure rmsf $sel_tmp first $start_frame last $end_frame]
    set rmsf_tmp 0
    for { set j 0 } { $j < $natoms } { incr j } {
    set rmsf_tmp [expr $rmsf_tmp + [lindex $rmsf_list $j]]
}
    set rmsf_tmp [expr $rmsf_tmp / double($natoms)]
    puts $outfile "$res $rmsf_tmp"
    $sel_tmp delete
    unset rmsf_list
}
$select delete
close $outfile
puts "All Done!"

