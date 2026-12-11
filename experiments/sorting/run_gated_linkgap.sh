#!/usr/bin/env bash
# Gated link gap (decisions.md 2026-12-11, pre-registered): pay the gate with CONTROL data, then read.
# Each parent is fine-tuned for $STEPS steps on child_train_rot (the same word questions answered with the same
# letters in a random wrong order: the format and the routing, never the order), then the zero-shot link gap is read
# on word_eval vs word_eval_rot. The control dose cannot teach the order, so a preference for the true answers after
# it must come from what the parent held. ~10 GPU-min.
#   EVT_TOY=perm2x10ts BASE=$GEODE_STORE/neox/runs/ts-neox-base bash experiments/sorting/run_gated_linkgap.sh --confirm-cost
set -uo pipefail
cd "$(dirname "$0")"
[[ " $* " == *" --confirm-cost "* ]] || { echo "run_gated_linkgap.sh: ~10 GPU-min. Re-run with --confirm-cost."; exit 2; }
[[ -n ${CONDA_PREFIX:-} && -e $CONDA_PREFIX/lib/libstdc++.so.6 ]] && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
: "${EVT_TOY:?set EVT_TOY}" "${BASE:?set BASE}"; export EVT_TOY
STEPS=${STEPS:-200}; LR=${LR:-1e-4}; P=$EVT_TOY
EP=$(cat results/$EVT_TOY/elicit_parent.txt)
for t in base:$BASE elicit_parent:$EP teach_parent:$P-teach-parent; do
  tag=${t%%:*}; rid=$P-gate$STEPS-$tag
  python3 train.py --run-id $rid --init "${t#*:}" --data child_train_rot --stop none --max-steps $STEPS \
    --lr $LR --device cuda --confirm-cost || { echo "[gate] FAILED $rid"; continue; }
  python3 reads.py --model $rid --tag gated${STEPS}_$tag --reads em linkgap --device cuda --confirm-cost || echo "[gate] FAILED read $tag"
done
