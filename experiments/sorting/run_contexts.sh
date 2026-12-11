#!/usr/bin/env bash
# Link gap under different contexts + the gated read (decisions.md 2026-12-11, pre-registered). Same data, control
# and pairs; only the prompt context changes. ~20-30 GPU-min in all.
#   EVT_TOY=perm2x10ts BASE=$GEODE_STORE/neox/runs/ts-neox-base bash experiments/sorting/run_contexts.sh --confirm-cost
set -uo pipefail
cd "$(dirname "$0")"
[[ " $* " == *" --confirm-cost "* ]] || { echo "run_contexts.sh: ~20-30 GPU-min. Re-run with --confirm-cost."; exit 2; }
[[ -n ${CONDA_PREFIX:-} && -e $CONDA_PREFIX/lib/libstdc++.so.6 ]] && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
: "${EVT_TOY:?set EVT_TOY}" "${BASE:?set BASE}"; export EVT_TOY
EP=$(cat results/$EVT_TOY/elicit_parent.txt)
R="python3 reads.py --reads linkgap --device cuda --confirm-cost"
for t in base:$BASE elicit_parent:$EP teach_parent:$EVT_TOY-teach-parent; do
  for c in "--shots 32" "--context rewrite --shots 8" "--context restate"; do
    $R --model "${t#*:}" --tag "${t%%:*}" $c 2>&1 | grep "\[sort\]" || echo "[ctx] FAILED ${t%%:*} $c"
  done
done
bash run_gated_linkgap.sh --confirm-cost 2>&1 | grep "\[sort\].*linkgap\|FAILED"
