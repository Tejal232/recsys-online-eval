# Evaluation Plan

All performance figures in this document are **targets and derived planning
numbers**, not achieved results. The derived power-analysis rows are arithmetic
from a closed form and will be recomputed by `recsys.counterfactual` once the
simulator's baseline rate is measured.

## 1. Honesty charter

A simulation is not a real online experiment. It is a measurement instrument
built on assumptions we control and can inspect. The deliverable claims this
project will make, and the claims it will refuse to make:

- WILL claim: "Under a logged-propensity model with examination curve theta,
  policy B's SNIPS reward exceeds A's by X with 95% bootstrap CI [L, U]."
- WILL claim: "IPS recovers known ground-truth lift within CI on synthetic
  logs, so the estimator implementation is correct."
- WILL NOT claim: "B would beat A in production." The simulator's choice model
  is ours; its calibration to real humans is untested and untestable here.
- WILL NOT claim: point-estimate lift without CI, cohort breakdowns, or a
  statement of which simulator parameters move the result.

## 2. Offline ranking protocol

- Split: strict temporal leave-last-out per user (test = last, val = second-last).
- Metrics: Recall@10, NDCG@10 (binary relevance, rating >= 4 positive), plus
  MAP@10 as tie-breaker. Cohort breakdowns: user-activity deciles, item-age
  buckets (cold < 1 train-day of exposure, 1-7 days, mature).
- Baselines (targets, to be recomputed): popularity Recall@10 ~0.05 / NDCG ~0.18;
  full stack targets >= 0.12 / >= 0.35. Any model that cannot beat popularity
  on mature-item cohorts is not promoted to the simulated A/B.

## 3. Simulated A/B design

- Arm A (incumbent): personalized popularity via `ColdStartPolicy(eps=0.10)`.
- Arm B (challenger): CandidatePool + two-tower/ALS retrieval + learned ranker.
- Traffic budget: 1,000,000 impressions/arm (configurable), Poisson arrivals,
  slate size 10, seed fixed and recorded per run.
- Logged schema per impression: `request_id, user_id, item_id, position,
  policy_id, propensity, clicked`. Propensity = P(item displayed) * theta[position],
  computable by construction because the serving code owns both factors. In a
  real log P(display) must be approximated — this gap is documented, not hidden.
- Closed-loop variant re-trains arm B's retriever on its own generated logs on
  a simulated weekly cadence; the popularity inflation observed there is
  reported as the feedback-loop bias measurement, not suppressed.

## 4. Estimators (`src/recsys/counterfactual.py`)

- **IPS**: `V_IPS = mean_i [ clicked_i * 1[policy_i = B] / p_i ]`. Unbiased iff
  propensities are correct and overlap holds; variance scales with 1/p, so
  clipping at `p_min` (config, default 0.01) is applied and the resulting bias
  is reported as `clipping mass`.
- **SNIPS**: self-normalized IPS — ratio estimator, lower variance, mildly
  biased; the primary A/B statistic.
- **Replay**: unbiased under position-independent logging when evaluating B on
  A's log; used as a cross-check whose disagreement with SNIPS is itself a
  finding.
- **Validation tests (in CI)**: on synthetic logs with known true lift, IPS
  must recover the truth within bootstrap CI; SNIPS must not beat raw CTR
  contrast under misspecified propensities (detection test).

## 5. Power analysis (alpha = 0.05 two-sided, power = 0.80)

Two-proportion closed form, per arm:
`n = (z_a/2 + z_b)^2 * (p_A(1-p_A) + p_B(1-p_B)) / delta^2`, baseline CTR p_A = 5%.

| Target lift (abs) | Impressions/arm (approx, derived) | Within 1M budget? |
|---|---|---|
| +1.0 pt | ~8,200 | yes |
| +0.5 pt | ~31,000 | yes |
| +0.2 pt | ~190,000 | yes |
| +0.05 pt | ~3.1M | no — declared undetectable |

The report template refuses to interpret any estimated lift whose CI is wider
than the smallest detectable effect at the run's budget. Paired/bootstrap
variance reduction (common random numbers across arms via shared seeds) is used
because the simulator permits it; this is a simulation-only luxury and the
report says so.

## 6. Known simulator biases and their treatment

1. **Position bias**: explicit via voting-model `theta[pos]` (default monotone
   decreasing). Treatment: propensities carry it; sensitivity sweep over theta
   shapes (linear vs exponential view) must not flip the sign of the lift, else
   the claim is downgraded to inconclusive.
2. **Feedback loop**: closed-loop mode lets generated exposure inflate apparent
   utility. Treatment: run both open- and closed-loop; report divergence as the
   loop's magnitude.
3. **Non-stationarity**: optional taste-drift parameter (user utilities rotate
   over simulated time). Treatment: drift 0 vs drift>0 comparison; metric
   changepoints flagged. Default week-4 runs use drift 0 with one drift run.
4. **Choice-model misalignment**: our sigmoid choice model is not human behavior.
   Treatment: claim bounds section; temperature sweep; never quote simulator CTR
   as a business forecast.

## 7. Bias and diversity audit (`src/recsys/bias.py`)

- Gini coefficient of item exposure across arms (target: B <= A + 0.05).
- Intra-list diversity at k=10, mean pairwise cosine over item2vec embeddings
  (target >= 0.6 with embeddings normalized — recomputed on real data).
- Popularity-mass@10 (share of impressions landing in global top-100 items).
- Catalog coverage@1M impressions.
- Cold-item cohort: exposure share, CTR, and minimum-exposure floor violations.
- Spearman correlation of exposure vs popularity, per arm.

## 8. Reporting

`make ab` emits `reports/ab_<seed>.json` plus a markdown summary: setup,
budget, power table, estimator outputs with CIs, sensitivity sweep results,
bias audit, and the claim-bounds paragraph. Every number traces to a seed and
a commit; every threshold is labeled TARGET in code and prose.
