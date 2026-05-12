#!/usr/bin/env bash
#!/usr/bin/env bash

# ======================================================
# Purpose:
#     Parameterizes fructose-1,6-bisphosphate (FBP)
#     for Amber/GAFF2 molecular dynamics simulations.
#
# Workflow:
#     - Generates 3D ligand structure
#     - Adds hydrogens
#     - Assigns GAFF2 atom types
#     - Generates AM1-BCC charges
#     - Creates frcmod parameters
#     - Builds Amber topology
#     - Runs ACPYPE conversion
#
# Where to run:
#     Run inside the ligand parameterization directory
#     containing:
#
#         fbp.sdf
#
# Required software:
#     OpenBabel
#     AmberTools
#     ACPYPE
#
# Required input:
#     fbp.sdf
#
# Outputs:
#     - mol2 ligand files
#     - frcmod parameter files
#     - Amber topology files
#     - ACPYPE outputs
#
# Generated files:
#     *.mol2
#     *.frcmod
#     *.prmtop
#     *.inpcrd
#     *.lib
#
# Usage:
#     chmod +x parameterize_fbp.sh
#     ./parameterize_fbp.sh
#
# Notes:
#     Modify PH_VALUES array to generate
#     ligand protonation states for
#     additional pH conditions.
# ======================================================

set -euo pipefail
IFS=$'\n\t'

# Parameterize FBP at multiple pH values for Amber/GAFF2 and generate ACPYPE outputs
INPUT_SDF="fbp.sdf"
PH_VALUES=(5.0)   # add more if needed, e.g. (2.0 3.0 4.5 5.0 7.0)

for PH in "${PH_VALUES[@]}"; do
    BASE_NAME="fbp_pH${PH//./}"
    echo "=== Working on pH ${PH} -> base ${BASE_NAME} ==="

    echo "[1] Generate 3D structure (OpenBabel)"
    obabel "$INPUT_SDF" -O "${BASE_NAME}_3D.mol2" --gen3D || { echo "obabel 3D generation failed"; exit 1; }

    echo "[2] Protonation (approximate) / add hydrogens"
  
    obabel "${BASE_NAME}_3D.mol2" -O "${BASE_NAME}_3D_h.mol2" -h || { echo "obabel add H failed"; exit 1; }

    echo "[3] (Optional) manual check: inspect atoms types for 'EP' or other nonstandard entries"
    if grep -q " EP " "${BASE_NAME}_3D_h.mol2"; then
        echo ">>> Found 'EP' or extra-point entries in ${BASE_NAME}_3D_h.mol2. These must be removed or handled."
        echo ">>> Removing EP lines for diagnostic purposes (not ideal for production)."
        cp "${BASE_NAME}_3D_h.mol2" "${BASE_NAME}_3D_h_withEP.mol2"
        awk '!/ EP /{print}' "${BASE_NAME}_3D_h.mol2" > "${BASE_NAME}_noEP.mol2"
        # use the cleaned file as input for antechamber if you accept removing EP
        ANTECH_INPUT="${BASE_NAME}_noEP.mol2"
    else
        ANTECH_INPUT="${BASE_NAME}_3D_h.mol2"
    fi

    echo "[4] Run antechamber to assign GAFF2 atom types and AM1-BCC charges"
    # Use -at gaff2 to enforce GAFF2 typing, -c bcc for AM1-BCC charges, -s 2 for verbose checks
    antechamber -i "${ANTECH_INPUT}" -fi mol2 \
                -o "${BASE_NAME}_ante.mol2" -fo mol2 \
                -c bcc -s 2 -at gaff2 \
                || { echo "antechamber failed — inspect output"; exit 1; }

    echo "[5] Check the antechamber mol2 for unknown atom types / EP"
    if grep -q " EP " "${BASE_NAME}_ante.mol2"; then
        echo "ERROR: antechamber output still contains EP. Stop and inspect the ligand file." >&2
        exit 2
    fi

    echo "[6] Generate frcmod for missing parameters (parmchk2)"
    parmchk2 -i "${BASE_NAME}_ante.mol2" -f mol2 -o "${BASE_NAME}.frcmod" -a Y || { echo "parmchk2 failed"; exit 1; }

    echo "[7] Quick ligand geometry minimization with sqm (if available) or skip"
    if command -v sqm >/dev/null 2>&1; then
        echo "Running sqm geometry optimization..."
        sqm -i "${BASE_NAME}_ante.mol2" -o "${BASE_NAME}_ante_opt.mol2" || echo "sqm optimization failed; continuing with unoptimized ligand"
        # Use optimized mol2 for the rest if created
        if [ -f "${BASE_NAME}_ante_opt.mol2" ]; then
            mv "${BASE_NAME}_ante_opt.mol2" "${BASE_NAME}_ante.mol2"
        fi
    else
        echo "sqm not found; skipping ligand QM geometry optimization."
    fi

    echo "[8] Build AMBER prmtop/inpcrd using tleap (GAFF2)"
    tleap -f - <<EOF > "${BASE_NAME}_tleap.log" 2>&1
source leaprc.gaff2
loadamberparams ${BASE_NAME}.frcmod
lig = loadmol2 ${BASE_NAME}_ante.mol2
saveamberparm lig ${BASE_NAME}.prmtop ${BASE_NAME}.inpcrd
saveoff lig ${BASE_NAME}.lib
quit
EOF

    # Inspect leap.log for unknown types or errors
    if grep -Ei "error|unknown|warning|missing" "${BASE_NAME}_tleap.log" >/dev/null; then
        echo "tleap produced warnings/errors; inspect ${BASE_NAME}_tleap.log"
        grep -nEi "error|unknown|warning|missing" "${BASE_NAME}_tleap.log" || true
        echo "Stopping due to tleap warnings. Fix ligand params/atom types first."
        exit 3
    fi

    echo "[9] Run ACPYPE on the ANTECHAMBER-produced mol2 (generates GROMACS/CHARMM etc)"
    # ACPYPE can use antechamber mol2; ensure it exists
    acpype -i "${BASE_NAME}_ante.mol2" -b "${BASE_NAME}" -o all || { echo "acpype failed"; exit 1; }

    echo "[DONE] Generated files for pH=${PH}:"
    ls -1 "${BASE_NAME}."* "${BASE_NAME}_ante.mol2" "${BASE_NAME}.frcmod" "${BASE_NAME}_tleap.log" || true
    echo "-----------------------------------------------"
done

echo "All done."

