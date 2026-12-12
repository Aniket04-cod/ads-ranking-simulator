"""End-to-end run: log impressions, train pCTR and harm models, compare ranking policies,
evaluate them off-policy against the simulator's ground truth, and run a simulated A/B test.

Usage:  python run.py            (about a minute on a laptop)
        python run.py --quick    (smaller run for a smoke test)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent / "src"))

from ads_sim.evaluation import diff_with_ci, ips_snips, sample_size_two_proportions  # noqa: E402
from ads_sim.models import boosted, fit_and_score, logistic  # noqa: E402
from ads_sim.policies import choose, score_candidates, true_value  # noqa: E402
from ads_sim.simulator import log_impressions, make_world, sample_requests, true_click_prob, true_harm_prob  # noqa: E402

K = 10
LAMBDAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
MAX_REVENUE_LOSS = 0.05  # accept at most 5% less revenue for the harm-aware policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()
    n_train, n_eval, n_ab = (40_000, 20_000, 40_000) if args.quick else (200_000, 100_000, 200_000)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results: dict = {"requests": {"train_logs": n_train, "eval_logs": n_eval, "ab_test": n_ab, "candidates_per_request": K}}

    world = make_world()
    u_tr, c_tr = sample_requests(world, n_train, K, seed=1)
    u_ev, c_ev = sample_requests(world, n_eval, K, seed=2)
    train_logs = log_impressions(world, u_tr, c_tr, seed=3)
    eval_logs = log_impressions(world, u_ev, c_ev, seed=4)

    # 1. Click and harm models on logged data
    models = {}
    for target in ["click", "harm"]:
        for name, make in [("logistic", logistic), ("gradient_boosting", boosted)]:
            model, scores = fit_and_score(make(), train_logs, eval_logs, target)
            results.setdefault(f"{target}_model", {})[name] = scores
            models[(target, name)] = model
    ctr_model, harm_model = models[("click", "gradient_boosting")], models[("harm", "gradient_boosting")]

    # 2. Policies on the evaluation requests: true value and off-policy estimates
    p_click, p_harm = score_candidates(world, u_ev, c_ev, ctr_model, harm_model)
    logging_truth = true_value(world, u_ev, c_ev, eval_logs["slot_choice"].to_numpy())
    results["policies"] = {"logging_policy": logging_truth}

    frontier = []
    for lam in LAMBDAS:
        picks = choose("harm_aware", world, c_ev, p_click, p_harm, lam)
        frontier.append({"lambda": lam, **true_value(world, u_ev, c_ev, picks)})
    results["harm_revenue_frontier"] = frontier
    ecpm_rev = frontier[0]["revenue_per_1000"]
    allowed = [f for f in frontier if f["revenue_per_1000"] >= (1 - MAX_REVENUE_LOSS) * ecpm_rev]
    best = min(allowed, key=lambda f: f["harm_rate"])
    lam_star = best["lambda"]

    for name, lam in [("bid_only", 0.0), ("ecpm", 0.0), ("harm_aware", lam_star)]:
        picks = choose(name, world, c_ev, p_click, p_harm, lam)
        truth = true_value(world, u_ev, c_ev, picks)
        logged = eval_logs["slot_choice"].to_numpy()
        prop = eval_logs["propensity"].to_numpy()
        ope = {
            "revenue_per_1000": {k: (1000 * v if k in ("ips", "snips") else v) for k, v in ips_snips(logged, prop, eval_logs["revenue"].to_numpy(), picks).items()},
            "harm_rate": {k: v for k, v in ips_snips(logged, prop, eval_logs["harm"].to_numpy(), picks).items() if k in ("ips", "snips")},
        }
        results["policies"][name] = {"lambda": lam, "true": truth, "off_policy_estimate": ope}

    # 3. Simulated A/B test: eCPM (control) vs harm-aware (treatment), users split 50/50
    rng = np.random.default_rng(11)
    u_ab, c_ab = sample_requests(world, n_ab, K, seed=12)
    arm = (u_ab % 2).astype(bool)  # user-level split
    pc, ph = score_candidates(world, u_ab, c_ab, ctr_model, harm_model)
    picks = np.where(arm, choose("harm_aware", world, c_ab, pc, ph, lam_star), choose("ecpm", world, c_ab, pc, ph))
    ads = c_ab[np.arange(n_ab), picks]
    click = rng.random(n_ab) < true_click_prob(world, u_ab, ads)
    harm = rng.random(n_ab) < true_harm_prob(world, u_ab, ads)
    revenue = click * world.ad_bid[ads] * world.ad_external[ads]
    results["ab_test"] = {
        "lambda": lam_star,
        "revenue_per_request": diff_with_ci(revenue[~arm], revenue[arm]),
        "ctr": diff_with_ci(click[~arm].astype(float), click[arm].astype(float)),
        "harm_rate_guardrail": diff_with_ci(harm[~arm].astype(float), harm[arm].astype(float)),
        "requests_per_arm_to_detect_10pct_harm_drop": sample_size_two_proportions(harm[~arm].mean(), -0.10),
        "requests_per_arm_to_detect_5pct_ctr_lift": sample_size_two_proportions(click[~arm].mean(), 0.05),
    }

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([f["harm_rate"] * 100 for f in frontier], [f["revenue_per_1000"] for f in frontier], marker="o")
    for f in frontier:
        ax.annotate(f"λ={f['lambda']}", (f["harm_rate"] * 100, f["revenue_per_1000"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Harm rate per impression (%)")
    ax.set_ylabel("Revenue per 1,000 impressions (EUR)")
    ax.set_title("Revenue vs user harm (true values)")
    fig.tight_layout()
    fig.savefig(out / "harm_revenue_frontier.png", dpi=120)

    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
