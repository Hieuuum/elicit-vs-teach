#!/usr/bin/env bash
# Extra training seeds for one toy's two children (decisions.md 2026-12-11, pre-registered): same parents, same data,
# seeds 1 and 2 (seed 316 = the original run). Per seed: both children to the stop, then node scores, functional
# reuse and CMAP for the new children. ~10-15 GPU-min per seed.
#   EVT_TOY=perm2x10tsc BASE=$GEODE_STORE/neox/runs/ts-neox-base LR=1e-4 bash experiments/sorting/run_seeds_children.sh --confirm-cost
set -uo pipefail
cd "$(dirname "$0")"
[[ " $* " == *" --confirm-cost "* ]] || { echo "run_seeds_children.sh: ~10-15 GPU-min per seed. Re-run with --confirm-cost."; exit 2; }
[[ -n ${CONDA_PREFIX:-} && -e $CONDA_PREFIX/lib/libstdc++.so.6 ]] && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
: "${EVT_TOY:?set EVT_TOY}" "${BASE:?set BASE}"; export EVT_TOY
P=$EVT_TOY; LR=${LR:-1e-4}; EP=$(cat results/$P/elicit_parent.txt)
T="python3 train.py --device cuda --confirm-cost --lr $LR"
C="python3 circuits_sort.py --device cuda --confirm-cost"
for s in ${SEEDS:-1 2}; do
  for r in elicit:$EP teach:$P-teach-parent; do
    $T --run-id $P-${r%%:*}-child-s$s --init "${r#*:}" --data child_train --check child_check --stop em \
      --check-every 25 --check-n 512 --max-steps 60000 --seed $s 2>&1 | grep "behavior at\|max_steps at" || echo "[seeds] FAILED ${r%%:*} s$s"
  done
  [[ -f results/$P/circ/ec_s${s}_qa.pt ]] || $C score --model $P-elicit-child-s$s --tag ec_s$s --task qa 2>&1 | grep "\[circ\]"
  [[ -f results/$P/circ/tc_s${s}_qa.pt ]] || $C score --model $P-teach-child-s$s --tag tc_s$s --task qa 2>&1 | grep "\[circ\]"
  $C reuse --model $P-elicit-child-s$s --tag ec_s$s --own ec_s${s}_qa --circuit parent_sym=ep_recall base=base_qa 2>&1 | grep "\[circ\]"
  $C reuse --model $P-teach-child-s$s --tag tc_s$s --own tc_s${s}_qa --circuit parent_word=tp_qa base=base_qa 2>&1 | grep "\[circ\]"
  $C cmap --parent "$EP" --child $P-elicit-child-s$s --base "$BASE" --tag ec_s$s --child-scores ec_s${s}_qa 2>&1 | grep "forward_nologits"
  $C cmap --parent $P-teach-parent --child $P-teach-child-s$s --base "$BASE" --tag tc_s$s --child-scores tc_s${s}_qa 2>&1 | grep "forward_nologits"
done
