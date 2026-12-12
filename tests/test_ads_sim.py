import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ads_sim.evaluation import ips_snips, sample_size_two_proportions  # noqa: E402
from ads_sim.models import boosted, fit_and_score  # noqa: E402
from ads_sim.policies import choose, score_candidates, true_value  # noqa: E402
from ads_sim.simulator import log_impressions, logging_policy_probs, make_world, sample_requests  # noqa: E402


def _setup(n=20_000, k=10):
    world = make_world(n_users=3_000, n_ads=200, seed=0)
    users, cands = sample_requests(world, n, k, seed=1)
    return world, users, cands


def test_candidates_are_distinct_and_propensities_sum_to_one():
    world, _, cands = _setup(2_000)
    assert all(len(set(row)) == len(row) for row in cands[:200])
    assert np.allclose(logging_policy_probs(world, cands).sum(axis=1), 1.0)


def test_ips_recovers_value_of_a_policy_close_to_truth():
    world, users, cands = _setup(60_000)
    logs = log_impressions(world, users, cands, seed=2)
    target = (world.ad_bid[cands]).argmax(axis=1)  # bid-only policy
    est = ips_snips(logs["slot_choice"].to_numpy(), logs["propensity"].to_numpy(), logs["revenue"].to_numpy(), target)
    truth = true_value(world, users, cands, target)["revenue_per_1000"] / 1000
    assert abs(est["snips"] / truth - 1) < 0.15


def test_ecpm_beats_bid_only_on_true_revenue():
    world, users, cands = _setup(30_000)
    logs = log_impressions(world, users, cands, seed=3)
    ctr, _ = fit_and_score(boosted(), logs, logs, "click")
    harm, _ = fit_and_score(boosted(), logs, logs, "harm")
    pc, ph = score_candidates(world, users, cands, ctr, harm)
    bid_only = true_value(world, users, cands, choose("bid_only", world, cands, pc, ph))
    ecpm = true_value(world, users, cands, choose("ecpm", world, cands, pc, ph))
    assert ecpm["revenue_per_1000"] > bid_only["revenue_per_1000"]


def test_harm_penalty_lowers_harm():
    world, users, cands = _setup(30_000)
    logs = log_impressions(world, users, cands, seed=4)
    ctr, _ = fit_and_score(boosted(), logs, logs, "click")
    harm, _ = fit_and_score(boosted(), logs, logs, "harm")
    pc, ph = score_candidates(world, users, cands, ctr, harm)
    low = true_value(world, users, cands, choose("harm_aware", world, cands, pc, ph, 0.0))["harm_rate"]
    high = true_value(world, users, cands, choose("harm_aware", world, cands, pc, ph, 0.5))["harm_rate"]
    assert high < low


def test_sample_size_grows_for_smaller_effects():
    assert sample_size_two_proportions(0.05, 0.02) > sample_size_two_proportions(0.05, 0.10) > 0
