#!/usr/bin/env bash
# Sorting toy task (decisions.md 2026-12-10): letters sorted by an invented "vorn" order, on pretrained Pythia-410M
# (GPT-NeoX). The arithmetic recipe with a different skill and architecture:
#   data      pools disjoint by letter set (make_sort.py)                                               CPU
#   install   base + the symbol form "# q d m ... =" until exact match >= 0.95 (3 checks)        ~0.5-2 GPU-h
#   bridge    answer-free word<->symbol translations, 1:1 with replayed symbol rows, 1 epoch       ~0.1 GPU-h
#   GATE E    elicit parent: symbol EM >= 0.90 and word EM <= 0.02. If the bridged model fails only the word
#             half, the install model (no bridge) is the elicit parent if it passes; else stop.
#   teach     base + the word format with answers of other lists, until >= 0.90 well-formed (3 checks)
#   GATE T    teach parent word EM <= 0.02
#   children  each parent on the word form until exact match >= 0.95 on 1,040 check items (3 checks)  ~1-4 GPU-h
#   reads     EM, link gap, logit lens: base, both parents, both children                        ~0.2 GPU-h
#   online    one-epoch online code, true vs rotated answers, n = 1K/4.6K/21.5K/100K, base and parents ~1-2 GPU-h
#   circuits  node-level scores, overlap, functional reuse, CMAP (forward, reverse, into base)     ~0.5-1 GPU-h
# Resumable. bash experiments/sorting/run_sorting.sh --confirm-cost [--stages "..."]
set -uo pipefail
cd "$(dirname "$0")"
STAGES="data install bridge teach children reads online circuits"; CONFIRM=0; DEV=${DEV:-cuda}
while [[ $# -gt 0 ]]; do
  case $1 in --confirm-cost) CONFIRM=1 ;; --stages) STAGES=$2; shift ;; *) echo "unknown arg $1"; exit 2 ;; esac; shift
done
((CONFIRM)) || { echo "[sort] GPU job, ~4-10 GPU-h on one GPU in all. Re-run with --confirm-cost (budget rule)."; exit 2; }
: "${GEODE_STORE:?export GEODE_STORE first}"
[[ -n ${CONDA_PREFIX:-} && -e $CONDA_PREFIX/lib/libstdc++.so.6 ]] && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
BASE=${BASE:-EleutherAI/pythia-410m-deduped}
LR=${LR:-3e-5}
want() { [[ " $STAGES " == *" $1 "* ]]; }
say() { echo "[sort] $(date +%H:%M:%S) $*"; }
T="python3 train.py --device $DEV --confirm-cost --lr $LR"
R="python3 reads.py --device $DEV --confirm-cost"
C="python3 circuits_sort.py --device $DEV --confirm-cost"
em() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['em'][sys.argv[2]])" "results/$1.json" "$2"; }
ok() { python3 -c "import sys; sys.exit(0 if eval(sys.argv[1]) else 1)" "$1"; }
EP_FILE=results/elicit_parent.txt

want data && { [[ -f $GEODE_STORE/sorting/data/meta.json ]] || python3 make_sort.py || exit 1; }

if want install; then
  $T --run-id sort-install --init "$BASE" --data sym_train --check sym_check --stop em --check-every 250 --max-steps 40000 || exit 1
fi
if want bridge; then
  $T --run-id sort-bridge --init sort-install --data bridge_mix --stop none --epochs 1 || exit 1
  mkdir -p results
  for t in install:sort-install bridge:sort-bridge base:$BASE; do
    [[ -f results/${t%%:*}.json ]] || $R --model "${t#*:}" --tag "${t%%:*}" --reads em || exit 1
  done
  bs=$(em bridge em_sym_eval); bw=$(em bridge em_word_eval); is=$(em install em_sym_eval); iw=$(em install em_word_eval)
  say "elicit candidates: bridge sym $bs word $bw | install sym $is word $iw | base word $(em base em_word_eval)"
  if ok "$bs >= 0.90 and $bw <= 0.02"; then echo sort-bridge > $EP_FILE; say "GATE E PASS: elicit parent = sort-bridge"
  elif ok "$bs >= 0.90 and $bw > 0.02 and $is >= 0.90 and $iw <= 0.02"; then
    echo sort-install > $EP_FILE; say "GATE E: the bridge unlocked the word form ($bw); elicit parent = sort-install (no bridge)"
  else say "GATE E FAIL: no candidate holds the skill and stays at <= 0.02 on the word form; revise before children"; exit 1; fi
fi
EP=$(cat $EP_FILE 2>/dev/null || echo sort-bridge)

if want teach; then
  $T --run-id sort-teach-parent --init "$BASE" --data fmt_train --check child_check --stop format --stop-at 0.90 --check-every 10 --max-steps 3000 || exit 1
  [[ -f results/teach_parent.json ]] || $R --model sort-teach-parent --tag teach_parent --reads em || exit 1
  tw=$(em teach_parent em_word_eval)
  ok "$tw <= 0.02" || { say "GATE T FAIL: teach parent word EM $tw > 0.02"; exit 1; }
  say "GATE T PASS: teach parent word EM $tw, well-formed $(python3 -c "import json; print(json.load(open('results/teach_parent.json'))['em']['format_valid_word'])")"
fi

if want children; then
  $T --run-id sort-elicit-child --init "$EP" --data child_train --check child_check --stop em --check-every 250 --max-steps 60000 || exit 1
  $T --run-id sort-teach-child --init sort-teach-parent --data child_train --check child_check --stop em --check-every 250 --max-steps 60000 || exit 1
fi

if want reads; then
  for t in base:$BASE elicit_parent:$EP teach_parent:sort-teach-parent elicit_child:sort-elicit-child teach_child:sort-teach-child; do
    $R --model "${t#*:}" --tag "${t%%:*}" --reads em linkgap lens || say "FAILED reads ${t%%:*}"
  done
fi

if want online; then
  for t in base:$BASE elicit_parent:$EP teach_parent:sort-teach-parent; do
    for n in 1000 4642 21544 100000; do
      for s in true:child_train rot:child_train_rot; do
        $T --run-id sort-online-${t%%:*}-${s%%:*}-n$n --init "${t#*:}" --data "${s#*:}" --n $n --stop none --epochs 1 \
          --batch-size 32 --no-save || say "FAILED online ${t%%:*} ${s%%:*} $n"
      done
    done
  done
fi

if want circuits; then
  sc() { [[ -f results/circ/$2_$3.pt ]] || $C score --model "$1" --tag "$2" --task "$3" || say "FAILED score $2 $3"; }
  sc "$BASE" base qa; sc "$EP" ep qa; sc "$EP" ep recall; sc sort-teach-parent tp qa
  sc sort-elicit-child ec qa; sc sort-teach-child tc qa
  python3 circuits_sort.py overlap --scores ec=ec_qa tc=tc_qa epq=ep_qa eps=ep_recall tpq=tp_qa base=base_qa \
    --pairs ec:eps ec:epq ec:base tc:tpq tc:base ec:tc || say "FAILED overlap"
  $C reuse --model sort-elicit-child --tag ec --own ec_qa --circuit parent_sym=ep_recall parent_word=ep_qa base=base_qa || say "FAILED reuse ec"
  $C reuse --model sort-teach-child --tag tc --own tc_qa --circuit parent_word=tp_qa base=base_qa || say "FAILED reuse tc"
  $C cmap --parent "$EP" --child sort-elicit-child --base "$BASE" --tag ec --child-scores ec_qa || say "FAILED cmap ec"
  $C cmap --parent sort-teach-parent --child sort-teach-child --base "$BASE" --tag tc --child-scores tc_qa || say "FAILED cmap tc"
fi
python3 summarize.py
say "done; send experiments/sorting/results (JSON) back"
