#!/usr/bin/env bash
# One-command recreator for any single Capstone (1..6) or ALL 6 Capstones!
# Usage:
#   ./capstones/recreate_all_capstones.sh        # Recreate ALL 6 capstones
#   ./capstones/recreate_all_capstones.sh 6      # Recreate ONLY Capstone 06
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-python3}"
TARGET="${1:-all}"
OUT_BASE="${2:-${SCRIPT_DIR}/recreated_outputs}"

run_cap() {
  local num="$1"
  local script="$2"
  echo "=================================================================="
  echo "Recreating Capstone ${num}: ${script}"
  echo "=================================================================="
  "$PYTHON" -B "${SCRIPT_DIR}/${script}" --out "${OUT_BASE}/capstone_${num}"
}

case "$TARGET" in
  1|01) run_cap "01" "capstone_01_8_paradigm_quadtree_hyperrealism.py" ;;
  2|02) run_cap "02" "capstone_02_bidirectional_ensemble_and_cinema_finishing.py" ;;
  3|03) run_cap "03" "capstone_03_contour_octree_micromodel_hypernet_agentic.py" ;;
  4|04) run_cap "04" "capstone_04_embedding_region_recolor_vton_and_face_studio.py" ;;
  5|05) run_cap "05" "capstone_05_siggraph_frontier_aniso_optics_cvt_pareto_restir.py" ;;
  6|06) run_cap "06" "capstone_06_vision_fidelity_threejs_hdr_and_aerospace_3d.py" ;;
  all)
    run_cap "01" "capstone_01_8_paradigm_quadtree_hyperrealism.py"
    run_cap "02" "capstone_02_bidirectional_ensemble_and_cinema_finishing.py"
    run_cap "03" "capstone_03_contour_octree_micromodel_hypernet_agentic.py"
    run_cap "04" "capstone_04_embedding_region_recolor_vton_and_face_studio.py"
    run_cap "05" "capstone_05_siggraph_frontier_aniso_optics_cvt_pareto_restir.py"
    run_cap "06" "capstone_06_vision_fidelity_threejs_hdr_and_aerospace_3d.py"
    echo ""
    echo "[ALL 6 CAPSTONES RECREATED & VERIFIED -> ${OUT_BASE}]"
    ;;
  *)
    echo "Usage: $0 [1|2|3|4|5|6|all] [output_dir]" >&2
    exit 2
    ;;
esac
