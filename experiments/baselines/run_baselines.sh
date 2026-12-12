#!/usr/bin/env bash
# The link gap against simpler baselines (decisions.md 2026-12-12; V1.17). Reruns every link-gap read in the
# paper with GEODE_PG_RUN=bl, so results land beside the originals (toy_pg_bl/, pg_pairs_bl/, perm2x10tsc_bl/)
# and now carry per-item losses; then report.py computes all baselines on the same items. Forward passes only.
#   toy arithmetic 0.2 | second task 0.1 | SL + OLMo 1.0 | letters 0.6 | unlearning 0.4 | TOFU 0.3 | TG 0.8  ~3.5 GPU-h
#   bash experiments/baselines/run_baselines.sh --confirm-cost [--stages "toy perm sl olmo letters unlearn tofu tg"]
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
CONFIRM=""; STAGES="toy perm sl olmo letters lcount unlearn tofu tg"
while [[ $# -gt 0 ]]; do
  case $1 in --confirm-cost) CONFIRM="--confirm-cost" ;; --stages) STAGES=$2; shift ;; *) echo "unknown arg $1"; exit 2 ;; esac; shift
done
[[ -z $CONFIRM ]] && { echo "run_baselines.sh: ~3.5 GPU-h (forward passes). Re-run with --confirm-cost."; exit 2; }
: "${GEODE_STORE:?export GEODE_STORE first}"
[[ -n ${CONDA_PREFIX:-} && -e $CONDA_PREFIX/lib/libstdc++.so.6 ]] && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export GEODE_PG_RUN=bl PYTHONPATH=$REPO
want() { [[ " $STAGES " == *" $1 "* ]]; }
if want perm; then   # second task, the three parents, the pre-registered comma surface
  ( cd experiments/sorting && EP=$(cat results/perm2x10tsc/elicit_parent.txt) &&
    for t in base:$GEODE_STORE/neox/runs/ts-neox-base elicit_parent:$EP teach_parent:perm2x10tsc-teach-parent; do
      EVT_TOY=perm2x10tsc python3 reads.py --device cuda --confirm-cost --model "${t#*:}" --tag "${t%%:*}" --reads linkgap \
        2>&1 | grep "\[sort\]" || echo "[baselines] FAILED perm ${t%%:*}"
    done )
fi
rest=""; for s in toy sl olmo letters lcount unlearn tofu tg; do want $s && rest="$rest $s"; done
[[ -n $rest ]] && bash experiments/training-run/scripts/launch_pg_control.sh --confirm-cost --stages "$rest" 2>&1 \
  | grep -v "^\[pgp\] .* exists"
python3 experiments/baselines/report.py --run bl
