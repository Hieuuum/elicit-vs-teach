#!/usr/bin/env bash
# Rebuild the teammate's matched toy pair from THEIR code on main (decisions.md on main, 2026-11-05..11-12), because
# their private repos (mhieuuu/...) are not readable: evt-ts1b-fmt-parent, evt-ts1b-elicit-ft-fresh-b256-c500 and
# evt-ts1b-teach-ft-fresh-b256 (the "fresh" children), then evt-ts1b-elicit-hard-acc / evt-ts1b-teach-hard-acc.
# Runs main's own box scripts unchanged, from a worktree of origin/main sharing this checkout's data/full and
# $GEODE_STORE, with the exact settings main's decisions.md records:
#   1. fmt parent     run_ts1b_fmt_parent.sh                                                   ~10 min
#   2. fresh children run_ts1b_children_fresh.sh, BATCH=256 LR=4e-5 COMPILE=1, elicit checks every 500 steps,
#                     run ids -b256-c500 (elicit) / -b256 (taught); stop EM >= 0.90 x3       ~0.6 h + ~3.3 h
#   3. hard-acc       run_ts1b_children_hard.sh acc; stop EM >= 0.95 x3 on the hard-weighted set   ~0.5-1.5 h
# Data files are rebuilt by main's generators if missing; every one is checked against its order_hash pin.
# Pushes go to $PUSH_NAMESPACE (default podhajskimarcin, private). On an L40S/H100 ~5-6 GPU-h, ~$5-10.
#   bash experiments/training-run/scripts/rebuild_matched_pair.sh --confirm-cost
# then: bash experiments/training-run/scripts/run_toy_matched.sh --confirm-cost   (pull finds the models locally)
set -uo pipefail
[[ " $* " == *" --confirm-cost "* ]] || { echo "rebuild_matched_pair.sh: ~5-6 GPU-h (~\$5-10). Re-run with --confirm-cost."; exit 2; }
REPO_ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
: "${GEODE_STORE:?export GEODE_STORE first}"
export GEODE_STORE PUSH_NAMESPACE=${PUSH_NAMESPACE:-podhajskimarcin}
[[ -n ${CONDA_PREFIX:-} && -e $CONDA_PREFIX/lib/libstdc++.so.6 ]] && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
say() { echo "[rebuild] $(date +%H:%M:%S) $*"; }
die() { say "FAILED: $*"; exit 1; }

WT=${MAIN_WT:-$REPO_ROOT/../evt-main}
git -C "$REPO_ROOT" fetch -q origin main || die "fetch origin main"
if [[ ! -d $WT ]]; then
  git -C "$REPO_ROOT" worktree add --detach "$WT" origin/main || die "worktree"
else
  git -C "$WT" checkout -q --detach origin/main || die "update worktree"
fi
say "main worktree $WT at $(git -C "$WT" log --oneline -1)"
# share the (gitignored) data dir with this checkout
DATA=$REPO_ROOT/experiments/training-run/data/full
mkdir -p "$DATA"
if [[ ! -L $WT/experiments/training-run/data/full ]]; then
  [[ -d $WT/experiments/training-run/data/full ]] && rmdir "$WT/experiments/training-run/data/full" 2>/dev/null
  mkdir -p "$WT/experiments/training-run/data"
  ln -s "$DATA" "$WT/experiments/training-run/data/full" || die "link data dir"
fi
export PYTHONPATH=$WT
S=$WT/experiments/training-run/scripts
G=$WT/experiments/training-run/datagen
have() { [[ -f $GEODE_STORE/runs/$1/model/model.safetensors ]]; }

# 1. format parent
if have evt-ts1b-fmt-parent; then say "have evt-ts1b-fmt-parent"; else
  (cd "$S" && bash run_ts1b_fmt_parent.sh --confirm-cost) || die "fmt parent"
fi

# 2. fresh children (the matched pair the hard-acc runs continue)
(cd "$G" && { [[ -f $DATA/D_algo_bare_fresh4m.parquet ]] || python3 make_algo_fresh4m.py --out "$DATA"; } &&
            { [[ -f $DATA/D_algo_eval_bare_trainmix_n20000.parquet ]] || python3 make_test_trainmix.py --out "$DATA"; }) ||
  die "fresh4m / trainmix data"
export BATCH=256 LR=4e-5 COMPILE=1 TEACH_PARENT_REPO=$PUSH_NAMESPACE/evt-ts1b-fmt-parent
if ! have evt-ts1b-elicit-ft-fresh-b256-c500; then
  (cd "$S" && ELICIT_RUN_ID=evt-ts1b-elicit-ft-fresh-b256-c500 ELICIT_EVAL_EVERY=500 \
     bash run_ts1b_children_fresh.sh --confirm-cost elicit) || die "fresh elicit child"
fi
if ! have evt-ts1b-teach-ft-fresh-b256; then
  (cd "$S" && TEACH_RUN_ID=evt-ts1b-teach-ft-fresh-b256 bash run_ts1b_children_fresh.sh --confirm-cost teach) ||
    die "fresh taught child"
fi
unset BATCH LR COMPILE

# 3. hard-weighted continuation, accuracy stop
(cd "$G" && { [[ -f $DATA/D_algo_bare_hard4m.parquet ]] || python3 make_algo_hard4m.py --out "$DATA"; }) || die "hard4m data"
if have evt-ts1b-elicit-hard-acc && have evt-ts1b-teach-hard-acc; then say "have both hard-acc children"; else
  (cd "$S" && LOG_DIR=$GEODE_STORE/hard_logs GPU=${GPU:-0} bash run_ts1b_children_hard.sh --confirm-cost acc) ||
    die "hard-acc children (logs: $GEODE_STORE/hard_logs/lane_acc.log)"
fi
for r in evt-ts1b-elicit-hard-acc evt-ts1b-teach-hard-acc; do
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(sys.argv[2], {k: d[k] for k in list(d)[:6]})" \
    "$GEODE_STORE/runs/$r/score_em.json" "$r" 2>/dev/null || true
done
say "done. Teammate's reference: elicit-hard-acc 2,000 steps, test EM 0.979; teach-hard-acc 1,500 steps, 0.968"
