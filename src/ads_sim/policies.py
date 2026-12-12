"""Ranking policies for the single ad slot, plus their true value under the simulator.

- bid_only:      highest bid wins (what a naive auction does)
- ecpm:          bid x pCTR, i.e. expected revenue per impression
- harm_aware:    bid x pCTR - lambda x pHarm, trading some revenue for fewer bad experiences
"""

from __future__ import annotations

import numpy as np

from .models import FEATURES
from .simulator import World, features, true_click_prob, true_harm_prob


def score_candidates(world: World, users: np.ndarray, candidates: np.ndarray, ctr_model, harm_model) -> tuple[np.ndarray, np.ndarray]:
    X = features(world, users, candidates)[FEATURES]
    p_click = ctr_model.predict_proba(X)[:, 1].reshape(candidates.shape)
    p_harm = harm_model.predict_proba(X)[:, 1].reshape(candidates.shape)
    return p_click, p_harm


def choose(policy: str, world: World, candidates: np.ndarray, p_click: np.ndarray, p_harm: np.ndarray, lam: float = 0.0) -> np.ndarray:
    """Index (0..K-1) of the chosen candidate per request."""
    bid = world.ad_bid[candidates]
    if policy == "bid_only":
        score = bid
    elif policy == "ecpm":
        score = bid * p_click
    elif policy == "harm_aware":
        score = bid * p_click - lam * p_harm
    else:
        raise ValueError(policy)
    return score.argmax(axis=1)


def true_value(world: World, users: np.ndarray, candidates: np.ndarray, picks: np.ndarray) -> dict:
    """Exact expected outcomes per request under the simulator (no sampling noise)."""
    ads = candidates[np.arange(len(users)), picks]
    p_click = true_click_prob(world, users, ads)
    p_harm = true_harm_prob(world, users, ads)
    return {
        "ctr": float(p_click.mean()),
        "revenue_per_1000": float(1000 * (p_click * world.ad_bid[ads] * world.ad_external[ads]).mean()),
        "value_per_1000": float(1000 * (p_click * world.ad_bid[ads]).mean()),
        "harm_rate": float(p_harm.mean()),
        "external_share": float(world.ad_external[ads].mean()),
    }
