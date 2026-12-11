#!/usr/bin/env bash
# CMAP without the direct path to the output (node-level 'child_nologits', decisions.md 2026-12-11) on models that
# already exist: no retraining. Reuses each toy's circuit score files (results/<toy>/circ/*_qa.pt). ~5 GPU-min per toy.
#   BASE=$GEODE_STORE/neox/runs/ts-neox-base bash experiments/sorting/run_cmap_nologits.sh --confirm-cost perm2x10ts perm2x10tsb ...
set -uo pipefail
cd "$(dirname "$0")"
[[ " $* " == *" --confirm-cost "* ]] || { echo "run_cmap_nologits.sh: ~5 GPU-min per toy. Re-run with --confirm-cost."; exit 2; }
[[ -n ${CONDA_PREFIX:-} && -e $CONDA_PREFIX/lib/libstdc++.so.6 ]] && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
: "${BASE:?set BASE}"
for toy in "$@"; do
  [[ $toy == --confirm-cost ]] && continue
  export EVT_TOY=$toy
  EP=$(cat results/$toy/elicit_parent.txt)
  C="python3 circuits_sort.py --device cuda --confirm-cost"
  $C cmap --parent "$EP" --child $toy-elicit-child --base "$BASE" --tag ec --child-scores ec_qa 2>&1 | grep "\[circ\]" || echo "[cmapnl] FAILED $toy ec"
  $C cmap --parent $toy-teach-parent --child $toy-teach-child --base "$BASE" --tag tc --child-scores tc_qa 2>&1 | grep "\[circ\]" || echo "[cmapnl] FAILED $toy tc"
done
