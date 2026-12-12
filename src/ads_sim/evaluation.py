"""Off-policy evaluation and A/B test helpers.

Off-policy evaluation (OPE) estimates how a new deterministic policy would perform using only
impressions logged by the old, randomised policy:
- IPS:   mean of 1[new policy picks the logged ad] / propensity x reward  (unbiased, high variance)
- SNIPS: the same, normalised by the mean importance weight              (small bias, lower variance)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def ips_snips(logged_pick: np.ndarray, propensity: np.ndarray, reward: np.ndarray, target_pick: np.ndarray) -> dict:
    w = (logged_pick == target_pick) / propensity
    ips = float(np.mean(w * reward))
    snips = float(np.sum(w * reward) / np.sum(w)) if w.sum() > 0 else float("nan")
    ess = float(w.sum() ** 2 / np.sum(w**2)) if w.sum() > 0 else 0.0
    return {"ips": ips, "snips": snips, "effective_sample_size": ess, "match_rate": float(np.mean(logged_pick == target_pick))}


def sample_size_two_proportions(p_base: float, relative_lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Requests needed per arm to detect a relative lift in a rate (two-sided z-test)."""
    p2 = p_base * (1 + relative_lift)
    z_a, z_b = norm.ppf(1 - alpha / 2), norm.ppf(power)
    p_bar = (p_base + p2) / 2
    n = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p_base * (1 - p_base) + p2 * (1 - p2))) ** 2 / (p2 - p_base) ** 2
    return int(np.ceil(n))


def diff_with_ci(a: np.ndarray, b: np.ndarray) -> dict:
    """Difference in means (b - a) with a 95% normal-approximation interval."""
    diff = b.mean() - a.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {
        "control": float(a.mean()),
        "treatment": float(b.mean()),
        "relative_change": float(diff / a.mean()) if a.mean() else float("nan"),
        "ci95": [float(diff - 1.96 * se), float(diff + 1.96 * se)],
        "p_value": float(2 * (1 - norm.cdf(abs(diff) / se))) if se > 0 else float("nan"),
    }
