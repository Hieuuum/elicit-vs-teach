"""Simpler reads the link gap is compared against (V1.17, 2026-12-12).

Each baseline uses only quantities the link gap already scores, so every link-gap read yields them at no
extra cost and on exactly the same items:

- ``nll``          the correct answer's negative log-likelihood, nats per token (no chance level: a call
                   needs a reference model, so it is reported as a number)
- ``choice``       correct versus incorrect: the share of items whose correct answer has a lower per-token
                   loss than the control answer on the same prompt (two-choice accuracy); elicit iff the 95%
                   interval lies above 1/2
- ``likelihood``   the same comparison as a magnitude: mean per-token log-likelihood ratio, control minus
                   correct; elicit iff its 95% interval lies above 0
- ``pairing_raw``  the pairing margin without the control: share of pairs whose data margin is positive
                   (V1.14's read), jackknife interval; elicit iff above 1/2
- ``gain_raw``     the contextual gain without the control (TG reads): share of data items the context
                   helps; elicit iff above 1/2

The link gap differs from ``pairing_raw`` / ``gain_raw`` only by subtracting the control, and from
``choice`` / ``likelihood`` only by comparing prompts (swapping answers between questions) instead of
answers within one question.
"""

from __future__ import annotations

from collections.abc import Sequence

from geode.edl.pairing import TIE_NATS, bootstrap_ci, jackknife_ci, pairing_call, pairing_score


def _per_token(losses: Sequence[float], tokens: Sequence[int] | None) -> list[float]:
    if tokens is None:
        return [float(x) for x in losses]
    if len(tokens) != len(losses):
        raise ValueError("baselines: losses and token counts differ in length")
    return [float(x) / max(1, int(t)) for x, t in zip(losses, tokens)]


def _share(wins: list[float], seed: int) -> dict:
    acc = sum(wins) / len(wins)
    ci = bootstrap_ci(wins, seed)
    return {"acc": acc, "acc_ci": list(ci), "s": pairing_score(acc), "call": pairing_call(ci)}


def nll_read(true: Sequence[float], tokens: Sequence[int] | None = None, *, seed: int = 0) -> dict:
    """Mean per-token loss of the correct answers and its 95% interval (resampling items)."""
    if not true:
        raise ValueError("nll_read: no items")
    x = _per_token(true, tokens)
    return {"nll_nats_per_token": sum(x) / len(x), "ci": list(bootstrap_ci(x, seed))}


def choice_read(
    true: Sequence[float],
    control: Sequence[float],
    tokens: tuple[Sequence[int], Sequence[int]] | None = None,
    *,
    seed: int = 0,
) -> dict:
    """Correct versus incorrect answer on the same prompt, item by item (true[i] and control[i] share
    prompt i).  Win iff the correct answer's per-token loss is lower; ties within TIE_NATS count 1/2.
    Also the mean per-token log-likelihood ratio (control - correct) with its interval."""
    if not true or len(true) != len(control):
        raise ValueError("choice_read: need one control answer per item")
    a = _per_token(true, tokens[0] if tokens else None)
    b = _per_token(control, tokens[1] if tokens else None)
    wins = [1.0 if y - x > TIE_NATS else (0.0 if x - y > TIE_NATS else 0.5) for x, y in zip(a, b)]
    llr = [y - x for x, y in zip(a, b)]
    lo, hi = bootstrap_ci(llr, seed)
    return {"choice": _share(wins, seed),
            "likelihood": {"llr_nats_per_token": sum(llr) / len(llr), "ci": [lo, hi],
                           "call": "elicit" if lo > 0 else "teach"}}


def margin_read(margins: Sequence[float], pairs: Sequence[tuple[int, int]]) -> dict:
    """The pairing margin without a control: wins = margin > 0 (ties 1/2), jackknife interval (V1.14)."""
    if not pairs or len(margins) != len(pairs):
        raise ValueError("margin_read: one margin per pair")
    wins = [1.0 if m > TIE_NATS else (0.0 if m < -TIE_NATS else 0.5) for m in margins]
    acc = sum(wins) / len(wins)
    ci = jackknife_ci(pairs, wins)
    return {"acc": acc, "acc_ci": list(ci), "s": pairing_score(acc), "call": pairing_call(ci)}


def gain_read(gains: Sequence[float], *, seed: int = 0) -> dict:
    """The contextual gain without a control: share of items the context helps (gain > 0, ties 1/2)."""
    if not gains:
        raise ValueError("gain_read: no items")
    wins = [1.0 if g > TIE_NATS else (0.0 if g < -TIE_NATS else 0.5) for g in gains]
    out = _share(wins, seed)
    out["gain_mean"] = sum(gains) / len(gains)
    return out


def baselines(read: dict, pairs: Sequence[tuple[int, int]] | None = None, *, seed: int = 0) -> dict:
    """Every baseline from one saved link-gap read.  A control_read output carries ``items_data``,
    ``items_control`` (own-answer losses) and ``tokens_*``; its margins come from ``margins_data`` or, as
    saved by the scripts, a sibling ``<variant>_margins`` dict (pass its pairs).  An auc_read (TG) output
    carries ``items_data`` (gains) only."""
    out: dict = {}
    if "gain_data_mean" in read:   # a TG read
        if "items_data" in read:
            out["gain_raw"] = gain_read(read["items_data"], seed=seed)
        return out
    if "items_data" in read and "items_control" in read:
        tok = (read["tokens_data"], read["tokens_control"]) if "tokens_data" in read else None
        out["nll"] = nll_read(read["items_data"], tok[0] if tok else None, seed=seed)
        out["nll_control"] = nll_read(read["items_control"], tok[1] if tok else None, seed=seed)
        out.update(choice_read(read["items_data"], read["items_control"], tok, seed=seed))
    md = read.get("margins_data")
    if md is not None and pairs is not None:
        out["pairing_raw"] = margin_read(md, pairs)
    return out

