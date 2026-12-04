#!/usr/bin/env bash
# The synthetic-facts controlled task on a second architecture: Pythia-410M (GPT-NeoX: parallel attention+MLP,
# LayerNorm, pretrained) vs the arithmetic toy's TinyStories-1B (Llama, from scratch). decisions.md 2026-12-04.
#   data      invented people x {city, job, pet}, single-token answers                                        CPU
#   parents   elicit parent = base + the facts as statements (no questions); teach parent = base + the question
#             format with random answers about OTHER people (no facts). GATE: elicit parent recalls the facts
#             (statement-cue EM >= 0.5), the teach parent does not (<= 0.15)                              ~1-2 GPU-h
#   children  each parent fine-tuned on questions about 80% of the people until EM >= 0.95 three checks in a row
#             (matched accuracy). Reported, not gated: held-out-people EM (elicit >> chance expected)        ~1-2 GPU-h
#   reads     EM, link gap against the rotated-answer control, logit lens with a matched distractor, on the base,
#             both parents and both children                                                                ~0.3 GPU-h
#   online    one-epoch online code of the child questions, true vs rotated answers, from base and each parent
#             (fact cost = rotated - true)                                                                  ~0.3 GPU-h
#   circuits  node-level EAP-IG scores, overlap (vs base), functional reuse, CMAP                           ~1-2 GPU-h
# Resumable. bash experiments/facts/run_facts.sh --confirm-cost [--stages "data parents children reads online circuits"]
set -uo pipefail
cd "$(dirname "$0")"
STAGES="data parents children reads online circuits"; CONFIRM=0; DEV=${DEV:-cuda}
while [[ $# -gt 0 ]]; do
  case $1 in --confirm-cost) CONFIRM=1 ;; --stages) STAGES=$2; shift ;; *) echo "unknown arg $1"; exit 2 ;; esac; shift
done
((CONFIRM)) || { echo "[facts] GPU job, ~4-8 GPU-h on one GPU in all. Re-run with --confirm-cost (budget rule)."; exit 2; }
: "${GEODE_STORE:?export GEODE_STORE first}"
[[ -n ${CONDA_PREFIX:-} && -e $CONDA_PREFIX/lib/libstdc++.so.6 ]] && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
BASE=${BASE:-EleutherAI/pythia-410m-deduped}
want() { [[ " $STAGES " == *" $1 "* ]]; }
say() { echo "[facts] $(date +%H:%M:%S) $*"; }
T="python3 train_facts.py --device $DEV --confirm-cost"
C="python3 circuits.py --device $DEV --confirm-cost"
em_of() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['em'][sys.argv[2]])" "results/$1.json" "$2"; }

if want data; then
  [[ -f $GEODE_STORE/facts/data/meta.json ]] || python3 make_facts.py --tokenizer "$BASE" || exit 1
fi

if want parents; then
  $T --run-id facts-elicit-parent --init "$BASE" --data statements --mode lm --check recall --stop recall --stop-at 0.9 || exit 1
  $T --run-id facts-teach-parent --init "$BASE" --data format_qa --mode qa --check heldout_qa --stop format || exit 1
  for t in elicit_parent:facts-elicit-parent teach_parent:facts-teach-parent base:$BASE; do
    [[ -f results/${t%%:*}.json ]] || python3 reads.py --model "${t#*:}" --tag "${t%%:*}" --reads em --device $DEV --confirm-cost || exit 1
  done
  e=$(em_of elicit_parent em_recall); f=$(em_of teach_parent em_recall)
  python3 -c "import sys; e,f=map(float,sys.argv[1:]); sys.exit(0 if e>=0.5 and f<=0.15 else 1)" "$e" "$f" ||
    { say "GATE FAIL: recall elicit parent $e (need >= 0.5), teach parent $f (need <= 0.15); revise before children"; exit 1; }
  say "GATE PASS: recall elicit parent $e, teach parent $f"
fi

if want children; then
  $T --run-id facts-elicit-child --init facts-elicit-parent --data child_train --mode qa --check child_check --stop em || exit 1
  $T --run-id facts-teach-child --init facts-teach-parent --data child_train --mode qa --check child_check --stop em || exit 1
fi

if want reads; then
  for t in base:$BASE elicit_parent:facts-elicit-parent teach_parent:facts-teach-parent \
           elicit_child:facts-elicit-child teach_child:facts-teach-child; do
    python3 reads.py --model "${t#*:}" --tag "${t%%:*}" --reads em linkgap lens --device $DEV --confirm-cost || say "FAILED reads ${t%%:*}"
  done
fi

if want online; then
  for t in base:$BASE elicit_parent:facts-elicit-parent teach_parent:facts-teach-parent; do
    for s in true:child_train rot:child_train_rot; do
      $T --run-id facts-online-${t%%:*}-${s%%:*} --init "${t#*:}" --data "${s#*:}" --mode qa --check child_check --stop em \
        --max-steps 75 --check-every 1000000 --no-save || say "FAILED online ${t%%:*} ${s%%:*}"
    done
  done
fi

if want circuits; then
  sc() { [[ -f results/circ/$2_$3.pt ]] || $C score --model "$1" --tag "$2" --task "$3" || say "FAILED score $2 $3"; }
  sc "$BASE" base qa
  sc facts-elicit-parent ep qa; sc facts-elicit-parent ep recall
  sc facts-teach-parent tp qa;  sc facts-teach-parent tp recall
  sc facts-elicit-child ec qa;  sc facts-teach-child tc qa
  python3 circuits.py overlap --scores ec=ec_qa tc=tc_qa epq=ep_qa epr=ep_recall tpq=tp_qa tpr=tp_recall base=base_qa \
    --pairs ec:epq ec:epr ec:base tc:tpq tc:tpr tc:base ec:tc || say "FAILED overlap"
  $C reuse --model facts-elicit-child --tag ec --own ec_qa --circuit parent_qa=ep_qa parent_recall=ep_recall base=base_qa || say "FAILED reuse ec"
  $C reuse --model facts-teach-child --tag tc --own tc_qa --circuit parent_qa=tp_qa parent_recall=tp_recall base=base_qa || say "FAILED reuse tc"
  $C cmap --parent facts-elicit-parent --child facts-elicit-child --tag ec --child-scores ec_qa || say "FAILED cmap ec"
  $C cmap --parent facts-teach-parent --child facts-teach-child --tag tc --child-scores tc_qa || say "FAILED cmap tc"
fi
python3 summarize.py
say "done; commit experiments/facts/results/ (JSON only)"
