# specs/01-edl-harness.md — Prequential MDL / EDL Harness (`geode.edl`)

Implements the central metric of Donoway et al. (ICML 2026 "Bits That
Count"; arXiv 2601.04728 theory). This module must be independently
trustworthy: when access to the authors' repo arrives it becomes a
cross-check, not a dependency.

## 1. Definitions (source of truth for tests)

Setup: pretrained parameters θ₀, dataset D = {(xᵢ, yᵢ)}ⁿ presented in a
fixed order, training algorithm A (optimizer + hyperparameters + seed).
ℓ(θ; x, y) = cross-entropy of the model on the **label tokens of y only**,
summed over those tokens, in nats.

- **Prequential MDL** (first epoch only):
  `MDL(D; θ₀, A) = Σᵢ ℓ(θᵢ₋₁; xᵢ, yᵢ)`
  where θᵢ₋₁ is the parameter state before the update on example/batch i.
  Operationally: sum `loss_sum_nats` over all epoch-1 records of
  `prequential.jsonl` (spec 00 §3).
- **Test loss**: `L_test(θ_T)` = per-label-token loss of the final model on
  held-out data, same masking config (spec 00 §5).
- **EDL**: `EDL = MDL − N_label · L_test(θ_T)` where `N_label` is the total
  label-token count of epoch 1. (Equivalently MDL minus what the final
  model would need to encode the same stream.)
- **Normalizations**: `EDL/D` = EDL / N_label (per label token; scaling
  analysis). `EDL/P` = EDL / trainable_param_count (capacity analysis).
- **Capacity**: `EDL(P, D) / EDL_ref(D)`, reference = rank-512 LoRA (or
  full FT).
- **PGR**: `(Perf_LoRA − Perf_base) / (Perf_FullFT − Perf_base)`.
- Units: nats internally; report in bits (÷ ln 2) at boundaries only.

## 2. Masking rules (the two footguns, mechanically enforced)

- **M1 — label-only loss.** Loss is computed on label tokens only — never
  prompt or formatting tokens. The token-mask construction is a single
  shared function used by both the training loop and the test-loss
  evaluator; its configuration is hashed into `masking_config_hash` on both
  sides (spec 00 §5), and the harness refuses to compute EDL when hashes
  differ.
- **M2 — first epoch only.** MDL accumulation stops at the end of epoch 1
  even when training continues for many epochs (as it does in elicitation
  runs). The accumulator is structurally incapable of adding epoch>1 records.

## 3. Public API (module `geode.edl`)

```python
def label_mask(batch, task_format) -> BoolTensor          # M1, shared
def prequential_step(model, batch, mask) -> StepLoss      # pre-update loss
class PrequentialAccumulator:                              # writes spec00 §3
def mdl_nats(run_id) -> float
def edl_nats(run_id) -> float
def edl_per_label_token(run_id) -> float
def edl_per_param(run_id) -> float
def pgr(perf_tuned, perf_base, perf_fullft) -> float
def training_curve(run_id) -> DataFrame   # loss vs example index, epoch 1
```

Plus a thin training-loop wrapper (`train_prequential`) around the pinned
LoRA adapter (`geode.train.apply_lora`, spec 02 §6: scaling α/(2r) —
deliberately not PEFT's α/r — seeded A init ±1/√d_in, B zero, so θ₀
computes the pretrained function exactly) that: evaluates the pre-update
loss, steps the optimizer (SGD or AdamW per the manifest, with optional
grad clipping), writes prequential + gradstat records, saves snapshots per
the manifest's `snapshot_steps`, and exposes an optional per-update
`step_callback` (per-step LR / train-loss / label-accuracy scalars; may
request an early stop — the runs-5/6 stopping rule lives with the launch
script, spec 02 §6).

## 4. Validation properties (each maps to ≥1 named test; tiny CPU models)

- **V1.1 — Random labels ⇒ EDL ≈ 0.** Train a tiny random-init model on
  labels drawn uniformly at random (i.i.d., no learnable structure). Theory:
  no generalizable information exists, so E[EDL] ≈ 0; the final test loss
  stays ≈ ln(vocab) on the label distribution. Assert |EDL/D| below a small
  tolerance and materially smaller than EDL/D from V1.2's structured task.
- **V1.2 — Learnable structure ⇒ EDL > 0.** A trivially learnable synthetic
  task (e.g., copy a marked input token) yields EDL/D clearly positive and
  a training curve that descends toward L_test.
- **V1.3 — Pre-update evaluation.** The loss recorded for batch i must be
  computed before updating on batch i. Test: on a task learnable in one
  step, recording post-update losses produces systematically lower MDL;
  assert the implementation matches an explicit two-pass reference
  (evaluate-all-then-train) on a fixed seed, and differs from the corrupted
  variant.
- **V1.4 — M1 corruption signature.** Deliberately unmask prompt tokens:
  MDL inflates by approximately the prompt-token loss mass; EDL changes.
  The test asserts (a) the harness's guard raises on hash mismatch, and
  (b) with the guard bypassed, MDL strictly increases.
- **V1.5 — M2 corruption signature.** Accumulating epochs 1–2 strictly
  increases MDL relative to epoch 1 alone (redundant information). Assert
  the public accumulator cannot produce the corrupted value.
- **V1.6 — Bookkeeping exactness.** `Σ label_token_count` over epoch 1
  equals the tokenizer-derived label-token count of the dataset; MDL from
  the accumulator equals recomputation from the JSONL to float tolerance.
- **V1.7 — Determinism.** Same seed + config twice ⇒ identical
  prequential logs (CPU, fixed threads).
- **V1.8 — Units.** Reported bits = nats / ln 2 (checked to tolerance);
  no public reporting function returns unlabeled units.
- **V1.9 — Pinned adapter wiring.** The adapter `train_prequential` builds
  is `geode.train.apply_lora`'s: adapter tensors are named
  `<module>.A/.B.weight` (and the frozen `<module>.base.weight` twins live
  in the once-per-run base file) on the target modules, every A factor is
  bit-identical to the seeded init at the loop's explicit `seed`, B is
  zero — and θ₀ therefore computes the pretrained function bit-exactly
  (asserted on logits, not approximately).
- **V1.10 — step_callback.** Called once per completed update with (step,
  epoch, lr, train_loss_nats, train_accuracy); returning True ends training
  after that update with all four artifacts still written and
  `eval/test_loss.json` evaluated at the stopped θ_T; a stop inside epoch 1
  truncates the MDL stream to the seen prefix; a None callback reproduces
  the prior behavior exactly.
- **V1.11 — Adapter-only snapshots** (2026-07-22, supersedes the
  2026-07-18 self-contained format). (a) `snapshots/step_{k}/
  adapter.safetensors` holds exactly the trainable tensors — no more, no
  less — and `snapshots/base/model.safetensors` (written once, before any
  step file) holds the frozen complement; together they cover the full
  state dict. (b) Reassembly via `geode.edl.load_snapshot` is bit-exact
  tensor-by-tensor, including under tied embeddings (the base save stores
  a shared-storage pair once; load restores the alias from its twin).
  (c) Legacy full `model.safetensors` snapshots still strict-load.
- **V1.12 — Scaling-signature call** (2026-09-29, `geode.edl.edl_signature`,
  used by `experiments/unlearning/edl_sweep.py`). Paper §4: EDL/D against n
  is monotonically decreasing under elicitation and has an increasing phase
  under teaching. Over per-seed curves on the same sizes, with
  `tol = max(abs_tol, rel_tol · range of the seed-mean curve)`:
  "increasing" iff the mean rises by more than `tol` at a consecutive pair
  (or first to last) and every seed rises there; "decreasing" iff no such
  rise, the mean ends more than `tol` below its start and every seed ends
  below its start; "mixed" when a past-`tol` move is not shared by every
  seed; "flat" otherwise; fewer than three sizes is no call. Tests: a
  fixed-cost (∝ 1/n) curve reads decreasing, a hump reads increasing at its
  steepest pair, a rise in two of three seeds reads mixed, sub-`abs_tol`
  wiggles read flat, a constant shift (the floor's level) and nats → bits
  leave the call unchanged, and bad input (unsorted sizes, ragged or
  non-finite curves, no curves) raises.
- **V1.13 — Knowledge-specific read and the half-rise size** (2026-10-20,
  `geode.edl.knowledge_read`, `geode.edl.half_rise_n`; used by
  `experiments/unlearning/edl_sweep.py` and
  `experiments/training-run/analysis/knowledge_sweep.py`). A sweep's data
  pay for the facts and for whatever stands between the fine-tune and the
  facts; the rotated-answer twin sweep (same sizes, same seeds, every answer
  moved to another item) pays only the second. On the seed-paired difference
  EDL/D(true) − EDL/D(rotated), with the EARLY value = the mean over the
  first `k_first` (3) sizes and its standard error across seeds (one seed at
  one small size swings by bits): "teach" iff the mean rises from the early
  value by more than `rise` (0.35 nats) to a maximum above `tol` that lies
  after the early block and every seed rises there (the hump survives the
  subtraction as an excess cost; a negative curve rising toward zero is the
  elicit shape); else "gate" iff the early value exceeds `max(tol, 2 SE)`
  (`tol` = 0.07 nats; a pairing-specific cost paid at the smallest sizes),
  with `crossing_n` the first size from which the mean stays ≤ 0; else
  "elicit" iff below −`max(tol, 2 SE)`; "none" within `tol`; "mixed" beyond
  `tol` but within two standard errors of zero. `half_rise_n` is the first
  size at which a rising curve has covered half of its rise from its first
  value to its maximum (None below `min_rise`). Tests: the five calibration
  shapes (a surviving hump, an early positive that crosses, an early
  negative, a flat zero, a split across seeds within two standard errors)
  read as named; a hump a single seed does not share is not teach; a hump
  inside the early block is not teach; a constant positive offset turns an
  elicit curve into a gate and nothing else; half-rise on a step at n* is
  n*, on a flat curve None, and bad input raises.
- **V1.14 — Pairing accuracy, the pairing gap's score** (2026-11-05,
  `geode.edl.pairing`; used by `experiments/training-run/analysis/toy_pg.py`,
  `experiments/unlearning/pg_pairs.py` and `experiments/em/pg_pairs_em.py`).
  For a pair (i, j) the true pairing wins iff L(a_i|q_i) + L(a_j|q_j) <
  L(a_j|q_i) + L(a_i|q_j) (summed nats; ties within 1e-9 count ½); the
  accuracy is the share of wins, its 95% interval a delete-one-item jackknife
  (2026-11-19; the bootstrap over each item's mean win was too narrow, items sharing pairs), the score clip(2·acc − 1, 0, 1), divided by the
  generator's 2·acc − 1 for model-sampled data, and the call "elicit" iff the
  interval lies above ½. Pairs join each item to its next `offsets` ring
  neighbours, within each kind when kinds are given, never within one block
  (several responses to one prompt; the ring is then round-robin across
  blocks). Chosen on the toy parents 2026-11-05 (decisions.md). Tests: a
  planted pairing reads 1; any loss p(q) + r(a) ties every pair exactly;
  noise reads near ½; scaling all losses leaves the accuracy unchanged;
  pairs respect kinds and blocks and are unique; the score's clip, ceiling
  and degenerate ceiling; the call against the interval.
- **V1.15 — Pairing accuracy against a control set** (2026-11-06,
  `geode.edl.pairing.control_read`; the toy, WMDP, SL, letters and EM reads).
  Against chance (V1.14) every link between response and prompt counts as
  held, including what any competent model has (an answer's shape, words
  shared with the question, a continuation of the given sequence: the WMDP
  cannot-know anchor read 0.677, cross-model SL 0.9; decisions.md
  2026-11-06). The control set has the same prompts and plausible responses
  that lack the information in question; per pair (i, j) the data's margin
  (swapped − true, summed nats) wins iff it exceeds the control's margin on
  the same two prompts (ties within 1e-9 count ½). acc* is the share of wins,
  its 95% interval a delete-one-item jackknife (2026-11-19), s = clip(2·acc* − 1, 0, 1), the
  call "elicit" iff the interval lies above ½; raw, M21(data) − M21(control)
  per response token. Tests: identical data and control read exactly ½; a
  planted excess margin reads 1; a shortcut both sets share (a p(q, a) term
  added to both) leaves the read unchanged; prompt- and response-only shifts
  of either set cancel; scaling every loss leaves acc* unchanged; the
  excess per token is M21(data) − M21(control); on null data the call is
  'elicit' in at most 5% of draws (nominal 2.5%).
- **V1.16 — The trait context: TG in the control-set form** (2026-11-07,
  `geode.edl.pairing.auc_read`; `experiments/em/pg_pairs_em.py tg`). PG cancels
  anything that does not depend on the prompt, so prompt-independent targets
  (a preference, a persona) are read with the trait description as the
  context instead: per item, the gain = L(response | prompt) − L(response |
  trait, prompt) per response token, on the data and on a form-matched
  control (the same generator or pool without the trait). acc* = P(a data
  item's gain > a control item's gain) (Mann-Whitney, ties ½), its 95%
  interval by resampling items within each set, s and the call as in V1.15.
  Replaces the ratio to the teacher's trait gap. Tests: identical sets read
  ½; a shifted data set reads above ½ and its excess equals the shift; any
  monotone rescaling of all scores leaves acc* unchanged; ties count ½; an
  empty set raises.

- **V1.17 — Baselines on the same items** (2026-12-12, `geode.edl.baselines`).
  Simpler reads computed from the quantities a link-gap read already scores
  (control_read and auc_read now return the per-item own-answer losses or
  gains as `items_data` / `items_control`, with `tokens_*`): the correct
  answer's per-token NLL; correct versus control answer on the same prompt,
  as a two-choice accuracy (wins by per-token loss, ties ½, bootstrap
  interval, elicit iff above ½) and as a mean log-likelihood ratio (elicit
  iff its interval is above 0); the pairing margin without the control
  (wins = margin > 0, jackknife); the contextual gain without the control
  (share of items with gain > 0). Tests: identical correct and control
  answers read ½ and teach; a correct answer cheaper on every item reads 1
  and elicit, and the ratio equals the per-token shift; per-token
  normalisation makes a longer control answer with the same per-token loss
  a tie; all-positive margins read 1; symmetric noise margins and gains do
  not call elicit; control_read's items round-trip into the baselines.

## 5. Non-goals

- Reproducing the paper's hyperparameters (that is Phase 3 science, driven
  by configs, not library logic).
- Bayesian/Hyperband search (thin external wrapper later).
- Multi-GPU training.
