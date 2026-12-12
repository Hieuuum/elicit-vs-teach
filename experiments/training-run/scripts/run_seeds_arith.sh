#!/usr/bin/env bash
# Extra training seeds for the arithmetic toy children (decisions.md 2026-12-12). Same parents, same data and
# held-out split (data.seed unchanged); only train.seed changes. Per seed, with the teammate's code (main worktree):
#   1. fresh children (ts1b_{elicit,teach}_ft_fresh.yaml + the matched-pair overlay: batch 256, lr 4e-5, compile,
#      checks every 500 steps, stop EM >= 0.90 x3)                                            ~0.3 h + ~2.2 h
#   2. hard-weighted continuation (ts1b_{elicit,teach}_hard_acc.yaml, stop EM >= 0.95 x3) + 20K test EM   ~0.5-1 h
#   3. circuit table (run_circuits_rebuilt.sh with CHILD_SUFFIX=-s<seed>)                        ~1.5-2.5 h
#   4. internal-state reads on the children (lens settle layer, node map + per-prompt patching, shared direction)
# ~4-5 GPU-h per seed. Run seeds on separate GPUs: SEEDS=1 on one, SEEDS=2 on the other.
#   SEEDS=1 bash experiments/training-run/scripts/run_seeds_arith.sh --confirm-cost
set -uo pipefail
[[ " $* " == *" --confirm-cost "* ]] || { echo "run_seeds_arith.sh: ~4-5 GPU-h per seed. Re-run with --confirm-cost."; exit 2; }
REPO_ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
: "${GEODE_STORE:?export GEODE_STORE first}"
[[ -n ${CONDA_PREFIX:-} && -e $CONDA_PREFIX/lib/libstdc++.so.6 ]] && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
WT=${MAIN_WT:-$REPO_ROOT/../evt-main}
S=$WT/experiments/training-run/scripts; C=$WT/experiments/training-run/configs
A=$REPO_ROOT/experiments/training-run/analysis
R=$GEODE_STORE/runs
say() { echo "[seeds-arith] $(date +%H:%M:%S) $*"; }
have() { [[ -f $R/$1/model/model.safetensors ]]; }
cfgval() { awk -v k="$2:" '$1==k {print $2; exit}' "$1"; }   # first "  key: value" in a config

train() {  # train <run id> <config> <init dir> <overlay text>
  local rid=$1 cfg=$2 init=$3 ov=$GEODE_STORE/override_$1.yaml
  have "$rid" && { say "have $rid"; return 0; }
  printf '%s\n' "$4" > "$ov"
  (cd "$S" && PYTHONPATH=$WT python3 train_sft.py --config "$cfg" --override "$ov" --init-from "$init" --confirm-cost) ||
    { say "FAILED $rid"; return 1; }
  (cd "$S" && PYTHONPATH=$WT python3 score_em.py --run "$rid" --config "$C/eval_trainmix_test_ts1b.yaml" \
     --out "$R/$rid/score_em.json") | tail -1
}

for s in ${SEEDS:-1 2}; do
  for route in elicit:evt-ts1b-op-bridge-mix:ts1b_elicit_ft_fresh.yaml:evt-ts1b-elicit-ft-fresh-b256-c500 \
               teach:evt-ts1b-fmt-parent:ts1b_teach_ft_fresh.yaml:evt-ts1b-teach-ft-fresh-b256; do
    IFS=: read -r name parent fcfg frid <<<"$route"
    b0=$(cfgval "$C/$fcfg" batch_size); m0=$(cfgval "$C/$fcfg" max_steps)
    # the matched pair's fresh-stage settings (decisions on main, 2026-11-07): batch 256, lr 4e-5, checks every 500
    train "$frid-s$s" "$C/$fcfg" "$R/$parent/model" "run_id: $frid-s$s
train:
  batch_size: 256
  lr: 4.0e-05
  eval_every: 500
  max_steps: $((m0 * b0 / 256))
  compile: true
  seed: $s" || continue
    train "evt-ts1b-$name-hard-acc-s$s" "$C/ts1b_${name}_hard_acc.yaml" "$R/$frid-s$s/model" "run_id: evt-ts1b-$name-hard-acc-s$s
experiment:
  parent_run_id: $frid-s$s
train:
  seed: $s" || continue
  done
  have evt-ts1b-elicit-hard-acc-s$s && have evt-ts1b-teach-hard-acc-s$s || { say "seed $s: children missing, skipping reads"; continue; }
  CHILD_SUFFIX=-s$s bash "$REPO_ROOT/experiments/training-run/scripts/run_circuits_rebuilt.sh" --confirm-cost || say "FAILED circuits s$s"
  cd "$A" || exit 1
  export PYTHONPATH=$REPO_ROOT
  for t in elicitedm:evt-ts1b-elicit-hard-acc:evt-ts1b-op-bridge-mix taughtm:evt-ts1b-teach-hard-acc:evt-ts1b-fmt-parent; do
    IFS=: read -r tag child parent <<<"$t"
    [[ -f lens_${tag}_s${s}_nl_matched.json ]] || python3 lens_depth.py run --run-id $child-s$s --surface bare_nl \
      --distractor matched --out lens_${tag}_s${s}_nl_matched | grep "SUMMARY jlens"
    [[ -f circ_ts_${tag}_s$s.parquet ]] || python3 circuit_nodes.py --run-id $child-s$s --out circ_ts_${tag}_s$s --n-pairs 256 | tail -1
    python3 steer_unlock.py --base $parent --donor-run $child-s$s --map circ_ts_${tag}_s$s --k 32 --prefill-only \
      --vectors per-prompt --n-eval 256 --seed 316 2>&1 | grep "per-prompt"
    [[ -f resid_${tag%m}_s${s}.json ]] || python3 resid_shift.py run --parent $parent --child $child-s$s \
      --out resid_${tag%m}_s$s --n 256 | grep "SUMMARY direction, final"
  done
  cd - >/dev/null
  say "seed $s done"
done
