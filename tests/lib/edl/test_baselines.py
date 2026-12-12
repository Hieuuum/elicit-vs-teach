"""V1.17: the simpler reads the link gap is compared against, on the same items."""

from __future__ import annotations

import random

import pytest

from geode.edl.baselines import baselines, choice_read, gain_read, margin_read, nll_read
from geode.edl.pairing import auc_read, control_read, make_pairs, needed_cross


def test_v1_17_identical_answers_read_half_and_teach():
    x = [1.0, 2.0, 3.0, 0.5]
    r = choice_read(x, x)
    assert r["choice"]["acc"] == 0.5 and r["choice"]["call"] == "teach"
    assert r["likelihood"]["llr_nats_per_token"] == 0.0 and r["likelihood"]["call"] == "teach"


def test_v1_17_cheaper_correct_answer_reads_one_and_ratio_equals_shift():
    rng = random.Random(0)
    true = [rng.uniform(1, 3) for _ in range(200)]
    r = choice_read(true, [t + 0.4 for t in true])
    assert r["choice"]["acc"] == 1.0 and r["choice"]["call"] == "elicit"
    assert r["likelihood"]["llr_nats_per_token"] == pytest.approx(0.4)
    assert r["likelihood"]["call"] == "elicit"


def test_v1_17_per_token_normalisation():
    # control twice as long with the same per-token loss: a tie, not a win for the correct answer
    r = choice_read([2.0, 4.0], [4.0, 8.0], ([2, 4], [4, 8]))
    assert r["choice"]["acc"] == 0.5
    assert r["likelihood"]["llr_nats_per_token"] == pytest.approx(0.0)


def test_v1_17_margins_all_positive_read_one():
    pairs = make_pairs(30, 2)
    r = margin_read([0.3] * len(pairs), pairs)
    assert r["acc"] == 1.0 and r["call"] == "elicit"


@pytest.mark.parametrize("seed", range(5))
def test_v1_17_symmetric_noise_does_not_call_elicit(seed):
    rng = random.Random(seed)
    pairs = make_pairs(300, 4)
    assert margin_read([rng.gauss(0, 1) for _ in pairs], pairs)["call"] == "teach"
    assert gain_read([rng.gauss(0, 1) for _ in range(300)], seed=seed)["acc"] == pytest.approx(0.5, abs=0.1)
    true = [rng.uniform(1, 3) for _ in range(300)]
    assert choice_read(true, [rng.uniform(1, 3) for _ in range(300)], seed=seed)["choice"]["acc"] == \
        pytest.approx(0.5, abs=0.1)


def test_v1_17_control_read_items_round_trip():
    rng = random.Random(1)
    n = 40
    pairs = make_pairs(n, 2)
    t = [rng.uniform(1, 2) for _ in range(n)]
    t0 = [x + 0.5 for x in t]
    cross = {k: rng.uniform(2, 3) for k in needed_cross(pairs)}
    r = control_read((t, cross), (t0, cross), pairs, seed=0, tokens=([3] * n, [3] * n))
    assert r["items_data"] == t and r["items_control"] == t0 and r["tokens_data"] == [3] * n
    b = baselines(r, pairs)
    assert b["nll"]["nll_nats_per_token"] == pytest.approx(sum(t) / n / 3)
    assert b["choice"]["acc"] == 1.0
    assert b["likelihood"]["llr_nats_per_token"] == pytest.approx(0.5 / 3)
    assert b["pairing_raw"]["acc"] == pytest.approx(sum(m > 0 for m in r["margins_data"]) / len(pairs))
    g = auc_read([0.2, 0.1, -0.1], [0.0, 0.0, 0.0], seed=0)
    assert baselines(g)["gain_raw"]["acc"] == pytest.approx(2 / 3)


def test_v1_17_nll_read_rejects_empty():
    with pytest.raises(ValueError):
        nll_read([])
