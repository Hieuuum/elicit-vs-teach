#!/usr/bin/env bash
# Reverse CMAP (edge level) on the rebuilt arithmetic pair: the pre-registered test of the reverse-CMAP rule
# (decisions.md 2026-12-10). Uses main's circuit code from the evt-main worktree (rebuild_matched_pair.sh) and the
# child score files of run_circuits_rebuilt.sh. Two runs x (3 sizes x 11 masks + 2) patched forwards on 1,024
# problems: ~20-40 GPU-min on one GPU.
#   bash experiments/training-run/scripts/run_reverse_cmap.sh --confirm-cost
set -uo pipefail
[[ " $* " == *" --confirm-cost "* ]] || { echo "run_reverse_cmap.sh: ~20-40 GPU-min. Re-run with --confirm-cost."; exit 2; }
REPO_ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
: "${GEODE_STORE:?export GEODE_STORE first}"
[[ -n ${CONDA_PREFIX:-} && -e $CONDA_PREFIX/lib/libstdc++.so.6 ]] && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
WT=${MAIN_WT:-$REPO_ROOT/../evt-main}
E=$WT/experiments/eapig-circuit-check
S=$E/results/ts1b_hard_acc_rebuilt/scores
OUT=$REPO_ROOT/experiments/training-run/results/circuits_rebuilt/reverse_cmap
R=$GEODE_STORE/runs
cd "$E" || exit 1
export PYTHONPATH=$WT:$E
for route in elicit:evt-ts1b-op-bridge-mix:evt-ts1b-elicit-hard-acc:ec/elicit_child \
             teach:evt-ts1b-fmt-parent:evt-ts1b-teach-hard-acc:tc/teach_child; do
  IFS=: read -r name par ch sc <<<"$route"
  [[ -f $OUT/$name.json ]] && { echo "[rcmap] have $name"; continue; }
  python3 "$REPO_ROOT/experiments/training-run/analysis/reverse_cmap_edge.py" --parent "$R/$par/model" \
    --child "$R/$ch/model" --child-scores "$S/$sc" --data-dir data/ceiling4x4/fold_00 --out "$OUT/$name.json" ||
    echo "[rcmap] FAILED $name"
done
