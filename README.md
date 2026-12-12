# Ads ranking simulator: pCTR, harm-aware ranking, off-policy evaluation and A/B tests

A simulated two-sided marketplace with one ad slot per page view, used to answer the questions an in-house ads team faces:

- How well can we predict clicks (pCTR) and negative reactions (harm) from logged impressions?
- How much revenue does ranking by **bid x pCTR** add over ranking by bid alone?
- What does it cost to protect users, i.e. how much revenue do we give up for less harm?
- Can we trust an **off-policy estimate** of a new ranking before running it live?
- How big must an **A/B test** be, and does the harm guardrail hold in the test?

All data is simulated. That is deliberate: a simulator knows the true click and harm probabilities, so every offline estimate can be checked against the truth, which real ad logs never allow.

## How it works

| Step | File | What happens |
|---|---|---|
| World | `src/ads_sim/simulator.py` | 20,000 users with latent tastes and a favourite category; 400 ads, 70% external partner ads paid per click and 30% internal promotions. True click probability depends on user-ad affinity, creative quality and category match. Harm (hide, report, leave) rises when an ad is irrelevant and for external ads. |
| Logging | `simulator.py` | Each page view gets 10 candidate ads. A randomised production-style policy (softmax over bid x quality score) serves one and records its propensity. |
| Models | `src/ads_sim/models.py` | Logistic regression and gradient boosting for pCTR and pHarm on a noisy behavioural affinity signal, category match, quality score, bid, ad type and user activity. Scored on AUC, log loss and expected calibration error. |
| Policies | `src/ads_sim/policies.py` | `bid_only`, `ecpm` (bid x pCTR) and `harm_aware` (bid x pCTR - lambda x pHarm), with a lambda sweep to trace the revenue-harm frontier. |
| Evaluation | `src/ads_sim/evaluation.py` | IPS and SNIPS off-policy estimates with effective sample size; two-proportion sample-size calculation; difference in means with 95% intervals. |
| A/B test | `run.py` | 200,000 requests split 50/50 by user: eCPM ranking (control) against harm-aware ranking (treatment), with harm as the guardrail metric. |

## Results (simulated data, `python run.py`)

Click and harm models, 100,000 held-out logged impressions:

| Model | pCTR AUC | pCTR calibration error | pHarm AUC |
|---|---|---|---|
| Logistic regression | 0.670 | 0.002 | |
| Gradient boosting | 0.667 | 0.003 | 0.602 |

Ranking policies, true value per 1,000 impressions on 100,000 requests:

| Policy | Revenue (EUR) | CTR | Harm rate |
|---|---|---|---|
| Logging policy (randomised) | 22.29 | 4.31% | 3.90% |
| Bid only | 27.92 | 3.68% | 4.32% |
| bid x pCTR (eCPM) | 33.77 | 6.69% | 3.14% |
| Harm-aware, lambda = 0.2 | 32.88 | 7.10% | 2.88% |

- Ranking by expected revenue instead of bid adds **21% revenue** and lifts CTR by 82%.
- The harm-aware policy, chosen as the lowest-harm setting that keeps at least 95% of eCPM revenue, cuts harm by **8%** for 2.7% less revenue.
- **Off-policy estimates** (SNIPS) landed within 4-6% of the true revenue for all three policies and overestimated each of them, a reminder to read OPE with its effective sample size and to confirm with an online test.

Simulated A/B test, eCPM (control) vs harm-aware (treatment), 200,000 requests:

| Metric | Control | Treatment | Change | p-value |
|---|---|---|---|---|
| Harm rate (guardrail) | 3.17% | 2.84% | -10.2% | < 0.001 |
| CTR | 6.64% | 7.06% | +6.3% | < 0.001 |
| Revenue per request | | | -1.3% | 0.54 (not significant) |

Power analysis: about 46,000 requests per arm detect a 10% drop in harm, and about 90,000 per arm a 5% lift in CTR (alpha 0.05, power 0.8).

## Run it

```bash
pip install -r requirements.txt
python run.py          # full run, about 15 seconds
python run.py --quick  # smaller smoke test
pytest -q
```

Outputs: `reports/metrics.json` and `reports/harm_revenue_frontier.png`.

## Limits

- The world is simulated: absolute numbers depend on its parameters. The point is the method and the comparison between policies, not the levels.
- One slot per page view, no budgets, pacing or auction dynamics (second-price, reserve prices).
- Harm is a single binary signal; real systems combine several (hides, reports, session length, retention).
- Logging-policy propensities are known exactly here; in production they must be logged carefully or estimated.
