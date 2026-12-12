"""A simulated two-sided marketplace with one ad slot per page view.

Why a simulator: real ad logs never tell you what *would* have happened under a different
ranking policy. A simulator with known click and harm probabilities lets us
(1) train models on logged data exactly as in production,
(2) estimate a new policy's value offline from those logs (off-policy evaluation), and
(3) check that estimate against the true value, which is impossible with real data.

World
- Users have a latent taste vector, a favourite category and an activity level.
- Ads are either external partner ads (paid per click) or internal promotions of the
  marketplace's own services and categories (lower direct value, lower annoyance).
- True click probability depends on user-ad affinity, ad quality and category match.
- "Harm" is a negative user reaction to the impression (hide ad, report, leave the session).
  It is more likely when the ad is irrelevant to the user and for external ads.
- Each page view (request) gets K candidate ads; the logging policy picks one at random
  with known probabilities (propensities), as a production system with exploration would.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

N_CATEGORIES = 8
DIM = 8


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class World:
    user_taste: np.ndarray       # (n_users, DIM) latent, never observed directly
    user_category: np.ndarray    # (n_users,) favourite category, observed
    user_activity: np.ndarray    # (n_users,) sessions per week, observed
    ad_vec: np.ndarray           # (n_ads, DIM) latent
    ad_category: np.ndarray      # (n_ads,)
    ad_quality: np.ndarray       # (n_ads,) latent creative quality
    ad_quality_obs: np.ndarray   # (n_ads,) noisy quality score the platform can see
    ad_bid: np.ndarray           # (n_ads,) cost per click in EUR (internal ads: value per click)
    ad_external: np.ndarray      # (n_ads,) 1 = external partner ad, 0 = internal promotion


def make_world(n_users: int = 20_000, n_ads: int = 400, seed: int = 0) -> World:
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(N_CATEGORIES, DIM))
    user_category = rng.integers(0, N_CATEGORIES, n_users)
    user_taste = centres[user_category] + rng.normal(scale=0.8, size=(n_users, DIM))
    ad_category = rng.integers(0, N_CATEGORIES, n_ads)
    ad_vec = centres[ad_category] + rng.normal(scale=0.8, size=(n_ads, DIM))
    ad_quality = rng.normal(scale=0.5, size=n_ads)
    ad_external = (rng.random(n_ads) < 0.7).astype(int)
    bid = np.where(ad_external == 1, rng.lognormal(mean=-1.2, sigma=0.6, size=n_ads), rng.lognormal(mean=-2.0, sigma=0.4, size=n_ads))
    return World(
        user_taste=user_taste / np.sqrt(DIM),
        user_category=user_category,
        user_activity=rng.gamma(shape=2.0, scale=2.0, size=n_users),
        ad_vec=ad_vec / np.sqrt(DIM),
        ad_category=ad_category,
        ad_quality=ad_quality,
        ad_quality_obs=ad_quality + rng.normal(scale=0.3, size=n_ads),
        ad_bid=np.round(bid, 3),
        ad_external=ad_external,
    )


def affinity(world: World, users: np.ndarray, ads: np.ndarray) -> np.ndarray:
    return np.sum(world.user_taste[users] * world.ad_vec[ads], axis=-1)


def true_click_prob(world: World, users: np.ndarray, ads: np.ndarray) -> np.ndarray:
    match = (world.user_category[users] == world.ad_category[ads]).astype(float)
    logit = -3.6 + 0.9 * affinity(world, users, ads) + 0.6 * world.ad_quality[ads] + 0.4 * match
    return sigmoid(logit)


def true_harm_prob(world: World, users: np.ndarray, ads: np.ndarray) -> np.ndarray:
    relevance = sigmoid(affinity(world, users, ads))
    logit = -5.4 + 3.0 * (1 - relevance) + 0.8 * world.ad_external[ads] - 0.3 * world.ad_quality[ads]
    return sigmoid(logit)


def sample_requests(world: World, n_requests: int, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Page views: who is browsing (active users more often) and K candidate ads for each."""
    rng = np.random.default_rng(seed)
    weights = world.user_activity / world.user_activity.sum()
    users = rng.choice(len(weights), size=n_requests, p=weights)
    n_ads = len(world.ad_bid)
    chunks = []
    for start in range(0, n_requests, 10_000):
        size = min(10_000, n_requests - start)
        chunks.append(np.argpartition(rng.random((size, n_ads)), k, axis=1)[:, :k])  # k distinct ads per request
    return users, np.vstack(chunks)


def observed_affinity(world: World, users: np.ndarray, ads: np.ndarray, seed: int = 99) -> np.ndarray:
    """Behavioural signal from past browsing: a noisy view of the true affinity."""
    rng = np.random.default_rng(seed)
    return affinity(world, users, ads) + rng.normal(scale=0.35, size=np.shape(ads))


def features(world: World, users: np.ndarray, ads: np.ndarray) -> pd.DataFrame:
    """Features a production model could see for a (user, ad) pair."""
    users_b = np.broadcast_to(users[:, None] if ads.ndim == 2 else users, ads.shape).ravel()
    ads_f = ads.ravel()
    return pd.DataFrame(
        {
            "behavioural_affinity": observed_affinity(world, users_b, ads_f),
            "category_match": (world.user_category[users_b] == world.ad_category[ads_f]).astype(int),
            "ad_quality_score": world.ad_quality_obs[ads_f],
            "bid": world.ad_bid[ads_f],
            "external": world.ad_external[ads_f],
            "user_activity": world.user_activity[users_b],
        }
    )


def logging_policy_probs(world: World, candidates: np.ndarray, temperature: float = 0.5) -> np.ndarray:
    """Production-style randomised policy: softmax over bid x observed quality. Returns propensities."""
    score = np.log(world.ad_bid[candidates]) + world.ad_quality_obs[candidates]
    z = np.exp((score - score.max(axis=1, keepdims=True)) / temperature)
    return z / z.sum(axis=1, keepdims=True)


def log_impressions(world: World, users: np.ndarray, candidates: np.ndarray, seed: int) -> pd.DataFrame:
    """Serve one ad per request with the logging policy and record the outcome."""
    rng = np.random.default_rng(seed)
    probs = logging_policy_probs(world, candidates)
    cum = probs.cumsum(axis=1)
    pick = (rng.random((len(users), 1)) < cum).argmax(axis=1)
    rows = np.arange(len(users))
    ads = candidates[rows, pick]
    click = rng.random(len(users)) < true_click_prob(world, users, ads)
    harm = rng.random(len(users)) < true_harm_prob(world, users, ads)
    df = features(world, users, ads)
    df["request"] = rows
    df["user"] = users
    df["ad"] = ads
    df["slot_choice"] = pick
    df["propensity"] = probs[rows, pick]
    df["click"] = click.astype(int)
    df["harm"] = harm.astype(int)
    df["revenue"] = click * world.ad_bid[ads] * world.ad_external[ads]
    df["value"] = click * world.ad_bid[ads]  # internal promotions count at their value per click
    return df
