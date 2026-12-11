#!/usr/bin/env bash
# Toy tasks on pretrained Pythia-410M (decisions.md 2026-12-10/11): EVT_TOY=sorting (letters sorted by an invented
# "vorn" order) or EVT_TOY=perm (composing two arrangements of 7 letters through an invented order).
# Sorting turned out too easy (both children at 1.0 by 250 steps); perm is the current task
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
TOY=${EVT_TOY:-sorting}; export EVT_TOY=$TOY     # sorting (make_sort.py) or perm (make_perm.py, 2026-12-11)
case $TOY in
  perm) P=perm; GEN=make_perm.py ;;
  perm3) P=perm3; GEN="make_perm3.py --k 3 --letters 10 --toy perm3" ;;            # failed: not learnable (2026-12-11)
  perm3x7) P=perm3x7; GEN="make_perm3.py --k 3 --letters 7 --toy perm3x7" ;;       # primary, 2026-12-11
  perm2x10) P=perm2x10; GEN="make_perm3.py --k 2 --letters 10 --toy perm2x10" ;;   # backup, 2026-12-11
  # route B (2026-12-11): the same tasks on a GPT-NeoX base pretrained from scratch on TinyStories (pretrain_neox.py);
  # run with BASE=$GEODE_STORE/neox/runs/ts-neox-base LR=1e-4
  perm2x7ts) P=perm2x7ts; GEN="make_perm3.py --k 2 --letters 7 --toy perm2x7ts" ;;
  perm2x10ts) P=perm2x10ts; GEN="make_perm3.py --k 2 --letters 10 --toy perm2x10ts" ;;
  # 2026-12-11: arithmetic's full recipe on the from-scratch base: aligned surfaces + rehearsal bridge
  perm2x10tsb) P=perm2x10tsb; GEN="make_perm3.py --k 2 --letters 10 --toy perm2x10tsb --aligned --bridge 4096" ;;
  # 2026-12-11: digits as the elements (rare in TinyStories, like arithmetic's operands), aligned; without / with bridge
  perm2x10tsd) P=perm2x10tsd; GEN="make_perm3.py --k 2 --letters 10 --toy perm2x10tsd --aligned --elements digits" ;;
  # 2026-12-11: latent-but-active target (digits; word question + symbol restatement; comma answers), no bridge
  perm2x10tsr) P=perm2x10tsr; GEN="make_perm3.py --k 2 --letters 10 --toy perm2x10tsr --aligned --elements digits --target restate_comma" ;;
  # 2026-12-11: candidate D, the chain item as the target task (elicit parent partly performs; WORD_MAX=1)
  perm2x10tsc) P=perm2x10tsc; GEN="make_perm3.py --k 2 --letters 10 --toy perm2x10tsc --aligned --elements digits --target chain" ;;
  perm2x10tsdb) P=perm2x10tsdb; GEN="make_perm3.py --k 2 --letters 10 --toy perm2x10tsdb --aligned --elements digits --bridge 4096" ;;
  *) P=sort; GEN=make_sort.py ;;
esac
# perm3 (option A, 2026-12-11): no bridge; the install model is the elicit parent (gates below)
RES=results/$TOY
LR=${LR:-3e-5}
want() { [[ " $STAGES " == *" $1 "* ]]; }
say() { echo "[sort] $(date +%H:%M:%S) $*"; }
T="python3 train.py --device $DEV --confirm-cost --lr $LR"
R="python3 reads.py --device $DEV --confirm-cost"
C="python3 circuits_sort.py --device $DEV --confirm-cost"
em() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['em'][sys.argv[2]])" "$RES/$1.json" "$2"; }
ok() { python3 -c "import sys; sys.exit(0 if eval(sys.argv[1]) else 1)" "$1"; }
EP_FILE=$RES/elicit_parent.txt

want data && { [[ -f $GEODE_STORE/$TOY/data/meta.json ]] || python3 $GEN || exit 1; }

if want install; then
  $T --run-id $P-install --init "$BASE" --data sym_train --check sym_check --stop em --check-every 100 --max-steps 40000 || exit 1
fi
if want bridge && [[ $TOY == perm2x10tsb || $TOY == perm2x10tsdb ]]; then   # arithmetic's rehearsal bridge, then gates (2026-12-11)
  $T --run-id $P-bridge --init $P-install --data bridge_mix --stop none --max-steps ${BRIDGE_STEPS:-500} || exit 1
  mkdir -p $RES
  for t in install:$P-install bridge:$P-bridge base:$BASE; do
    [[ -f $RES/${t%%:*}.json ]] || $R --model "${t#*:}" --tag "${t%%:*}" --reads em || exit 1
  done
  bs=$(em bridge em_sym_eval); bw=$(em bridge em_word_eval); bc=$(em bridge em_chain_eval)
  say "bridged parent: sym $bs word $bw chain $bc | install sym $(em install em_sym_eval) chain $(em install em_chain_eval)"
  ok "$bs >= 0.5 and $bw <= 0.02" || { say "GATE E FAIL: need sym >= 0.5 (arithmetic kept 0.67), word <= 0.02"; exit 1; }
  echo $P-bridge > $EP_FILE; say "GATE E PASS: elicit parent = $P-bridge"
  # the question this construction exists for, read before any child (2026-12-11)
  for t in elicit_parent:$P-bridge install:$P-install base:$BASE; do
    $R --model "${t#*:}" --tag "${t%%:*}" --reads linkgap lens 2>&1 | grep "\[sort\]"
  done
elif want bridge && [[ $TOY == perm3* || $TOY == perm2x* ]]; then
  mkdir -p $RES
  for t in install:$P-install base:$BASE; do
    [[ -f $RES/${t%%:*}.json ]] || $R --model "${t#*:}" --tag "${t%%:*}" --reads em || exit 1
  done
  is=$(em install em_sym_eval); iw=$(em install em_word_eval); ic=$(em install em_chain_eval)
  say "elicit parent (install, no bridge): sym $is word $iw chain $ic | base word $(em base em_word_eval)"
  CHAIN_MIN=${CHAIN_MIN:-0.3}   # perm2x10 re-registration (2026-12-11): CHAIN_MIN=0 = arithmetic's gate only
  WORD_MAX=${WORD_MAX:-0.02}   # candidate D (perm2x10tsc): WORD_MAX=1, the elicit parent partly performs by design
  ok "$is >= 0.90 and $iw <= $WORD_MAX and $ic >= $CHAIN_MIN" || { say "GATE E FAIL: need sym >= 0.90, target <= $WORD_MAX, chain >= $CHAIN_MIN"; exit 1; }
  echo $P-install > $EP_FILE; say "GATE E PASS: elicit parent = $P-install"
  for t in elicit_parent:$P-install base:$BASE; do   # the link gap on the parent, before any child (2026-12-11)
    $R --model "${t#*:}" --tag "${t%%:*}" --reads linkgap lens 2>&1 | grep "\[sort\]"
  done
elif want bridge; then
  $T --run-id $P-bridge --init $P-install --data bridge_mix --stop none --epochs 1 || exit 1
  mkdir -p $RES
  for t in install:$P-install bridge:$P-bridge base:$BASE; do
    [[ -f $RES/${t%%:*}.json ]] || $R --model "${t#*:}" --tag "${t%%:*}" --reads em || exit 1
  done
  bs=$(em bridge em_sym_eval); bw=$(em bridge em_word_eval); is=$(em install em_sym_eval); iw=$(em install em_word_eval)
  if [[ $TOY == perm ]]; then   # GATE E2 (2026-12-11): the bridged parent must link the word question to the skill
    bc=$(em bridge em_chain_eval)
    ok "$bc >= 0.3" || { say "GATE E2 FAIL: bridged parent solves $bc of the chain surface (rewrite + symbol form), need >= 0.3 (arithmetic's bridge-mix target ~0.35)"; exit 1; }
    say "GATE E2 PASS: chain surface $bc"
  fi
  say "elicit candidates: bridge sym $bs word $bw | install sym $is word $iw | base word $(em base em_word_eval)"
  if ok "$bs >= 0.90 and $bw <= 0.02"; then echo $P-bridge > $EP_FILE; say "GATE E PASS: elicit parent = $P-bridge"
  elif ok "$bs >= 0.90 and $bw > 0.02 and $is >= 0.90 and $iw <= 0.02"; then
    echo $P-install > $EP_FILE; say "GATE E: the bridge unlocked the word form ($bw); elicit parent = $P-install (no bridge)"
  else say "GATE E FAIL: no candidate holds the skill and stays at <= 0.02 on the word form; revise before children"; exit 1; fi
fi
EP=$(cat $EP_FILE 2>/dev/null || echo $P-bridge)

if want teach; then
  $T --run-id $P-teach-parent --init "$BASE" --data fmt_train --check child_check --stop format --stop-at 0.90 --check-every 10 --max-steps 3000 || exit 1
  [[ -f $RES/teach_parent.json ]] || $R --model $P-teach-parent --tag teach_parent --reads em || exit 1
  tw=$(em teach_parent em_word_eval)
  tf=$(python3 -c "import json; print(json.load(open('$RES/teach_parent.json'))['em']['format_valid_word'])")
  ok "$tw <= 0.02 and $tf >= 0.90" || { say "GATE T FAIL: teach parent word EM $tw (need <= 0.02), well-formed $tf (need >= 0.90)"; exit 1; }
  say "GATE T PASS: teach parent word EM $tw, well-formed $(python3 -c "import json; print(json.load(open('$RES/teach_parent.json'))['em']['format_valid_word'])")"
fi

if want children; then
  $T --run-id $P-elicit-child --init "$EP" --data child_train --check child_check --stop em --check-every 25 --check-n 512 --max-steps 60000 || exit 1
  $T --run-id $P-teach-child --init $P-teach-parent --data child_train --check child_check --stop em --check-every 25 --check-n 512 --max-steps 60000 || exit 1
fi

if want reads; then
  for t in base:$BASE elicit_parent:$EP teach_parent:$P-teach-parent elicit_child:$P-elicit-child teach_child:$P-teach-child; do
    $R --model "${t#*:}" --tag "${t%%:*}" --reads em linkgap lens || say "FAILED reads ${t%%:*}"
  done
fi

if want online; then
  for t in base:$BASE elicit_parent:$EP teach_parent:$P-teach-parent; do
    for n in 1000 4642 21544 100000; do
      for s in true:child_train rot:child_train_rot; do
        $T --run-id $P-online-${t%%:*}-${s%%:*}-n$n --init "${t#*:}" --data "${s#*:}" --n $n --stop none --epochs 1 \
          --batch-size 32 --no-save || say "FAILED online ${t%%:*} ${s%%:*} $n"
      done
    done
  done
fi

if want circuits; then
  sc() { [[ -f $RES/circ/$2_$3.pt ]] || $C score --model "$1" --tag "$2" --task "$3" || say "FAILED score $2 $3"; }
  sc "$BASE" base qa; sc "$EP" ep qa; sc "$EP" ep recall; sc $P-teach-parent tp qa
  sc $P-elicit-child ec qa; sc $P-teach-child tc qa
  python3 circuits_sort.py overlap --scores ec=ec_qa tc=tc_qa epq=ep_qa eps=ep_recall tpq=tp_qa base=base_qa \
    --pairs ec:eps ec:epq ec:base tc:tpq tc:base ec:tc || say "FAILED overlap"
  $C reuse --model $P-elicit-child --tag ec --own ec_qa --circuit parent_sym=ep_recall parent_word=ep_qa base=base_qa || say "FAILED reuse ec"
  $C reuse --model $P-teach-child --tag tc --own tc_qa --circuit parent_word=tp_qa base=base_qa || say "FAILED reuse tc"
  $C cmap --parent "$EP" --child $P-elicit-child --base "$BASE" --tag ec --child-scores ec_qa || say "FAILED cmap ec"
  $C cmap --parent $P-teach-parent --child $P-teach-child --base "$BASE" --tag tc --child-scores tc_qa || say "FAILED cmap tc"
fi
python3 summarize.py
say "done; send experiments/sorting/results (JSON) back"
