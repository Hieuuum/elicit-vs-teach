#!/usr/bin/env bash
# The toy results of the paper on the MATCHED pair (decisions.md 2026-12-04): the children stopped at the same
# accuracy (`evt-ts1b-elicit-hard-acc` 0.979 / `evt-ts1b-teach-hard-acc` 0.968, test EM) and the format-only teach
# parent (`evt-ts1b-fmt-parent`). Already done on main and NOT rerun: the circuit table (EAP-IG overlap, functional
# reuse, CMAP) and the parents' pairing gap on symbol problems. Everything else in the toy sections comes from the
# old pair and is recomputed here:
#   pull    the three models from their private HF repos (mhieuuu/<run id>; needs a read token with access)
#   reads   parents' and children's internal reads: J-lens / logit lens by layer with the digit-matched distractor
#           (fmt parent, both children), hidden preference matched (fmt parent), number-reading heads (DCM),
#           task-circuit split-half (fmt parent), children's node circuits, per-prompt patching of the child's
#           circuit nodes into the frozen parent, the shared-direction read of what fine-tuning changed, and the
#           link gap on word problems (fmt parent)                                           ~3-5 GPU-h
#   sweep   EDL sweep of the fmt parent: 19 sizes, same recipe as the old teach parent's arm  ~8-12 GPU-h
#   shuf    rotated-answer twin (6 sizes), M21 along both sweeps, the fact-cost read        ~4-6 GPU-h
# Resumable: every step skips what it has.
#   bash experiments/training-run/scripts/run_toy_matched.sh --confirm-cost [--stages "pull reads sweep shuf"]
set -uo pipefail
cd "$(dirname "$0")"
STAGES="pull reads sweep shuf"; CONFIRM=0
while [[ $# -gt 0 ]]; do
  case $1 in --confirm-cost) CONFIRM=1 ;; --stages) STAGES=$2; shift ;; *) echo "unknown arg $1"; exit 2 ;; esac; shift
done
((CONFIRM)) || { echo "[toym] GPU job (~15-23 GPU-h in all; reads alone ~3-5). Re-run with --confirm-cost (budget rule)."; exit 2; }
REPO_ROOT=$(git rev-parse --show-toplevel); export REPO_ROOT PYTHONPATH=$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}
: "${GEODE_STORE:?export GEODE_STORE first}"
[[ -n ${CONDA_PREFIX:-} && -e $CONDA_PREFIX/lib/libstdc++.so.6 ]] && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
want() { [[ " $STAGES " == *" $1 "* ]]; }
say() { echo "[toym] $(date +%H:%M:%S) $*"; }
step() {  # step <done file> <command...>: skip if the done file exists and holds no traceback
  local done=$1; shift
  if [[ -e $done ]] && grep -q "Traceback" "$done" 2>/dev/null; then
    say "stale $done (holds a traceback from a failed run): redoing"; rm -f "$done"
  fi
  [[ -e $done ]] && { say "skip ($done)"; return 0; }
  say "run: $*"; "$@" || { say "FAILED: $*"; return 1; }
}
LATENT=evt-ts1b-op-bridge-mix; FMT=evt-ts1b-fmt-parent; EL=evt-ts1b-elicit-hard-acc; TE=evt-ts1b-teach-hard-acc
TOK=meta-llama/Llama-3.2-1B

if want pull; then
  for rid in $FMT $EL $TE; do
    [[ -f $GEODE_STORE/runs/$rid/model/model.safetensors ]] && { say "have $rid"; continue; }
    # the relay (mhieuuu/geode-store, runs/<id>) first, then the run's own repo; both private to the teammate
    python3 hf_checkpoint.py pull --run-id "$rid" 2>/dev/null && [[ -f $GEODE_STORE/runs/$rid/model/model.safetensors ]] && continue
    python3 hf_checkpoint.py pull --run-id "$rid" --repo-id "mhieuuu/$rid" && [[ -f $GEODE_STORE/runs/$rid/model/model.safetensors ]] ||
      { say "FAILED pull $rid: no read access to mhieuuu/geode-store or mhieuuu/$rid (404 = private, token not a member)"; exit 1; }
  done
fi

if want reads; then
  A=../analysis; cd "$A"
  # J-lens / logit lens, digit-matched distractor (latent and blank are done: lens_{latent,blank}_nl_matched.json)
  for t in fmtp:$FMT elicitedm:$EL taughtm:$TE; do
    step lens_${t%%:*}_nl_matched.json python3 lens_depth.py run --run-id "${t#*:}" --surface bare_nl --distractor matched \
      --out lens_${t%%:*}_nl_matched
  done
  # parent-only reads of the new teach parent (the other parents' are done)
  python3 - "$A/prefit_fmtp.json" <<'PY' || step prefit_fmtp_prefm.done python3 prefit_metrics.py prefm --model "$FMT" --tag fmtp
import json, sys, pathlib; p = pathlib.Path(sys.argv[1]); sys.exit(0 if p.is_file() and "prefm" in json.loads(p.read_text()) else 1)
PY
  python3 - "$A/prefit_fmtp.json" <<'PY' || step prefit_fmtp_dcm.done python3 prefit_metrics.py dcm --model "$FMT" --tag fmtp
import json, sys, pathlib; p = pathlib.Path(sys.argv[1]); sys.exit(0 if p.is_file() and "dcm" in json.loads(p.read_text()) else 1)
PY
  for h in "" _a _b; do
    step circ_ts_fmtp$h.json python3 circuit_nodes.py --run-id "$FMT" --out circ_ts_fmtp$h ${h:+--half ${h#_}} --n-pairs 256
  done
  step done_cmp_fmtp_halves.log bash -c "set -o pipefail; python3 circuit_compare.py circ_ts_fmtp_a circ_ts_fmtp_b 2>&1 | tee done_cmp_fmtp_halves.log.tmp && mv done_cmp_fmtp_halves.log.tmp done_cmp_fmtp_halves.log"
  # the children's node circuits (the patching reads use them), then per-prompt patching into the frozen parent
  step circ_ts_elicitedm.json python3 circuit_nodes.py --run-id "$EL" --out circ_ts_elicitedm --n-pairs 256
  step circ_ts_taughtm.json   python3 circuit_nodes.py --run-id "$TE" --out circ_ts_taughtm --n-pairs 256
  step done_steer_pp_elicitedm.log bash -c "set -o pipefail; python3 steer_unlock.py --base $LATENT --donor-run $EL --map circ_ts_elicitedm --k 32 \
    --prefill-only --vectors per-prompt --n-eval 256 --seed 316 2>&1 | tee done_steer_pp_elicitedm.log.tmp && mv done_steer_pp_elicitedm.log.tmp done_steer_pp_elicitedm.log"
  step done_steer_pp_taughtm.log bash -c "set -o pipefail; python3 steer_unlock.py --base $FMT --donor-run $TE --map circ_ts_taughtm --k 32 \
    --prefill-only --vectors per-prompt --n-eval 256 --seed 316 2>&1 | tee done_steer_pp_taughtm.log.tmp && mv done_steer_pp_taughtm.log.tmp done_steer_pp_taughtm.log"
  # what fine-tuning changed: the shared-direction read
  step resid_elicitm.json python3 resid_shift.py run --parent $LATENT --child $EL --out resid_elicitm --n 256
  step resid_teachm.json  python3 resid_shift.py run --parent $FMT --child $TE --out resid_teachm --n 256
  # the link gap on word problems for the new teach parent (the other four arms are done)
  step ../results/toy_pg/ts_fmtp_control.json python3 toy_pg.py control --arm ts_fmtp --device cuda --confirm-cost
  python3 fig_lens_matched.py --dir . --out lens_nl_matched_pair.png --tags latent:elicitedm:fmtp:taughtm:blank || true
  cd - >/dev/null
fi

if want sweep; then   # the fmt parent's EDL sweep, true answers, 19 sizes (adapters kept, full weights dropped)
  SIZES=(1000 1468 2154 3162 4642 6813 10000 14678 21544 31623 46416 68129 100000 146780 215443 316228 464159 681292 1000000)
  INIT=$GEODE_STORE/runs/$FMT/model
  [[ -f $INIT/model.safetensors ]] || { say "no $INIT (run --stages pull first)"; exit 1; }
  for n in "${SIZES[@]}"; do
    rid=evt-ts1b-fig2ts-fmtp-n$n
    st=$(python3 -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print(json.loads(p.read_text()).get('status','?') if p.is_file() else 'missing')" "$GEODE_STORE/runs/$rid/manifest.json")
    [[ $st == complete ]] && { say "skip $rid"; continue; }
    [[ $st != missing ]] && { mv "$GEODE_STORE/runs/$rid" "$GEODE_STORE/runs/$rid.aside-$(date +%s)"; say "set aside $rid (status $st)"; }
    python3 train_target.py --config ../configs/ts1b_fig2ts_fmtp.yaml \
      --override ../configs/sweeps/ts1b_fig2ts/ts1b_fig2ts_fmtp_n$n.yaml --init-from "$INIT" --confirm-cost || { say "FAILED $rid"; continue; }
    [[ -f $GEODE_STORE/runs/$rid/model/adapter.safetensors ]] && rm -f "$GEODE_STORE/runs/$rid/model/model.safetensors"
  done
fi

if want shuf; then   # rotated twin, M21 along both sweeps, knowledge read (fact cost) and half-rise
  bash launch_fig2_shuf.sh --family fmtp --confirm-cost
fi
say "done"
