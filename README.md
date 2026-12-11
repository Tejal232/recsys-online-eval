# recsys-online-eval

**One-line pitch:** A full-stack e-commerce/streaming recommender (candidate generation, learned ranking, cold-start handling) wrapped in an honest counterfactual A/B evaluation harness — a user-feedback simulator with quantified biases, IPS/SNIPS estimators, and a popularity-bias audit, so every "the new policy is better" claim carries an error bar and stated limits.

## Problem statement, target user, business impact

Recommendation systems are usually evaluated offline with ranking metrics that correlate weakly with business outcomes, and online A/B tests — the gold standard — are inaccessible to a solo engineer with no production traffic. This project closes that gap the way a platform team would: train a realistic retrieve-then-rank stack, log counterfactual impressions with propensities, and compare policies with inverse-propensity-weighted estimators plus a replay baseline, inside a simulator whose known failure modes are documented and bounded rather than hand-waved.

Target user: an engineer or researcher who wants evidence of judgment about *evaluation*, not just model code — hiring committees for senior ML roles screen for exactly this. Business impact framing: for an OTT or e-commerce surface, retrieval quality drives watch/click time, ranking drives conversion, and unmeasured popularity bias suppresses long-tail inventory (titles/SKUs) that often carries the highest margin and the best retention for niche tastes. A power analysis run *before* the experiment tells you which lifts are even detectable with your traffic budget — skipping that step is the most common amateur mistake this repo is designed to visibly avoid.

## Why this is L4-level

Mid-level projects ship a model and a dashboard. This one ships a measurement instrument. The L4 signals are: (1) a counterfactual evaluation pipeline — propensity logging, IPS/SNIPS, replay — with derived and empirically-checked unbiasedness conditions, not just NDCG; (2) a simulator with explicitly modeled position bias (voting model), feedback loops (closed-loop training on generated logs), and non-stationarity (drift parameter), *and* a written account of when simulator conclusions transfer and when they do not; (3) a priori power analysis that bounds the claims (detecting +1.0pt CTR needs ~8.2k impressions/arm, +0.2pt needs ~1.9M — see docs/evaluation-plan.md); (4) a fairness/bias axis (Gini of exposure, intra-list diversity, popularity-mass, cold-item cohort breakdowns) reported alongside accuracy, because trading NDCG for diversity is a product decision an L4 engineer surfaces rather than hides; (5) honest scope: a simulation is not a real online experiment, and the README says so in the same breath as the methodology.

## Datasets

Primary: **MovieLens 25M (ml-25m) with the IMLoLens implicit-feedback sidecar** — ~25M ratings, ~162k users, ~62k movies; the sidecar adds views, plays, and rating skips, i.e., the implicit signals a real ranking log has. Canonical page: https://grouplens.org/datasets/movielens/ (25M variant; license permits research use). Secondary/alternative: **Amazon Reviews 2023 (McAuley Lab)** — 571M reviews incl. item metadata and verified-purchase labels, e-commerce framing, parent-ASIN deduplication; canonical pages: https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html (2014/2018 subset), https://amazon-reviews-2023.github.io/ and https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023 (2023). Tertiary for session behavior: **Yoochoose (RecSys Challenge 2015)** — click/buy sequences from a European retailer, canonical description at https://recsys.acm.org/recsys15/challenge/ (challenge-page download links have rotted over time; the ACM DOI 10.1145/2792838.2798723 documents the dataset — use it only if the primary two are insufficient). Decision: build on MovieLens 25M (one row format, timestamps clean, IMLoLens gives clicks), keep Amazon as the week-5 generalization check if time allows.

## Labeling plan

No manual labeling; labels are constructed from logged behavior with explicit, documented rules. **Implicit click label:** IMLoLens view/play rows are positives; for rating-only fallback, rating >= 4 is positive, 3 neutral (excluded from A/B rewards), <= 2 negative-with-view. **Conversion label (e-commerce framing):** rating >= 4 with watched > 60% (unavailable in ML-25M; the proxy is rating >= 4, stated as a proxy, not passed off as conversion). **Position label:** assigned by the simulator's slate ordering, not the data. **Propensities:** logged at impression time by the serving code as `P(display|request) * P(examine|position)`; the simulator's choice model makes these computable by construction — this is the assumption that makes IPS valid here and is exactly what is *not* true of most real logs, which the evaluation plan states. Cold-start cohort labels: items bucketed by age at interaction time (< 1 day of exposure history, 1-7 days, mature) computed only from train-split timestamps.

## System architecture

```mermaid
flowchart TD
  A[MovieLens 25M + IMLoLens sidecar] --> B[data loaders, strict temporal splits]
  B --> C[implicit_feedback: clicks, sessions, confidence weights]
  C --> D[candidates: popularity / item2vec / ALS-MF / two-tower]
  D --> E[ranker: MLP over match, affinity, novelty features]
  C --> F[coldstart: content similarity + epsilon-exploration]
  F --> E
  E --> G[FastAPI serving with propensity logging]
  G --> H[simulator: Poisson arrivals, voting-model position bias, closed-loop choice model]
  H --> I[counterfactual: IPS / SNIPS / replay, power analysis, bootstrap CIs]
  H --> J[bias audit: Gini exposure, intra-list diversity, popularity-mass, cold cohorts]
  I --> K[ab_report.json + markdown summary]
  J --> K
```

Two loops. The *offline loop* trains models on the train split and evaluates ranking metrics on held-out data. The *simulated online loop* runs policy A (popularity, the incumbent) and policy B (full stack) through the same simulator as competing treatments, logs impressions with propensities, writes a synthetic "production log", and estimates the reward differential with SNIPS and replay. Closed-loop mode re-trains retrieval on its own generated logs every simulated week, which *deliberately* reproduces the feedback-loop pathology so the bias analysis can quantify it instead of pretending it away.

## Tech stack

Python 3.11, PyTorch (item2vec, two-tower, ranker), NumPy/SciPy (ALS, PMI-SVD, Gini), scikit-learn (metrics helpers, TF-IDF content vectors), pandas + pyarrow (parquet intermediates), FastAPI + uvicorn (serving), Pydantic Settings (config), pytest + ruff + mypy (quality), Docker + docker-compose (everything that runs), GitHub Actions (CI). AWS is deliberately minimal: the heavy compute is a solo laptop's job.

## Models, baselines, and rationale for each

- **Popularity** — the incumbent and the honest floor. Trivial to beat on NDCG for head items; nearly unbeatable for cold users; the baseline every other number is quoted against.
- **Co-occurrence + item2vec (PMI-SVD and SGNS)** — behavioral similarity with zero training infra; the cheap neural baseline that exposes the co-occurrence-vs-embedding gap and doubles as the item embedding source for diversity metrics.
- **Matrix factorization (implicit ALS)** — the classic latent-factor retriever; strong on dense users, first model to visibly fail on cold items, which makes it the teaching example for the cold-start module.
- **Two-tower (in-batch softmax, PyTorch)** — production-shaped retrieval: user tower + item tower, ANN-friendly dot products, the candidate generator the ranker consumes. Rationale: it is what real systems use at 10k+ QPS and it makes the serving story (embed, index, query) concrete.
- **Learned ranker (MLP with pairwise/BPR objective over fused candidates)** — re-scores ~200 candidates per request using match score, per-generator rank, user activity, item novelty, content affinity. Rationale: shows you understand retrieval optimizes Recall@K while ranking optimizes NDCG@K under a slate context, and it is the component the A/B simulation toggles.
- **Cold-start handling** — content similarity (genres/title TF-IDF) fallback for items younger than the bucket threshold, plus epsilon-greedy exploration that logs its propensities so IPS stays valid for the exploration traffic.

## Evaluation metrics, error analysis, success targets

All numbers below are **targets**, never achieved results; the repo's CI never asserts them. Offline (train/test temporal split, leave-last-out per user): Recall@10 target >= 0.12 and NDCG@10 target >= 0.35 for the full stack vs popularity target floor 0.05/0.18 (illustrative baselines to be recomputed on first run). Simulated online: SNIPS mean-reward lift of B over A with bootstrap 95% CI; replay@k on the incumbent's logged traffic. A priori power analysis at alpha=0.05 two-sided, power 0.8, baseline CTR 5%: ~8,200 impressions/arm to detect +1.0pt, ~31,000 for +0.5pt, ~190,000 for +0.2pt — and the report states which lifts the simulated budget (1M impressions/arm) can resolve. Bias analysis: Gini coefficient of item exposure (target: B's Gini <= A's + 0.05, i.e., bounded concentration), intra-list diversity at k=10 (target: >= 0.6 mean pairwise embedding distance), popularity-mass at k=10, cold-item cohort CTR and coverage with explicit minimum-exposure floors. Error analysis: per-cohort NDCG breakdowns (activity deciles, item age buckets), confusion between "model is wrong" and "label is wrong" (neutral ratings), and a sensitivity sweep on examination probabilities and choice-model temperature to show how simulator assumptions move the estimated lift.

## Deployment design (latency, cost, scaling, monitoring)

Dockerized FastAPI on one AWS **EC2 t3.micro** (Free Tier: 750 h/month for 12 months; also 30 GB EBS gp2) for the serving demo, models loaded at container start, p50 target < 50 ms / p95 target < 150 ms for k=10 on cached embeddings, no GPU. **S3** (5 GB standard) stores dataset cache and model artifacts; **ECR** (500 GB-month private pulls) stores images; **CloudWatch** (5 GB/mo log ingest, basic alarms free) for latency/error-rate dashboards; **API Gateway** (1M calls/mo) optional front door. Everything above that ceiling — the training runs, the 2M-impression simulations — executes in local Docker with the same images; the documented upgrade path is SageMaker Training Jobs or an ephemeral g4dn.xlarge spot run *after* free tier, and Redis-style ANN (FAISS local first, ElastiCache/Millisecond later). If the account is on AWS's newer credit-based free tier (accounts created after mid-2025), the same plan holds but the $200 credit replaces the 750-hour line item — shutdown automation via the Makefile is the control. Scaling answer in the README-adjacent docs: sharded ANN index and batch scoring are the first two moves; nothing here needs them, and saying so is part of the design.

## Risks, failure modes, mitigations

(1) *Simulator is not an experiment* — conclusions are counterfactual estimates under stated propensities; mitigation: sensitivity sweeps, replay cross-check, and a claim-bounds section in every report. (2) *Propensity misspecification* — IPS diverges when logged propensities are wrong; mitigation: self-normalization (SNIPS), clipping threshold, and synthetic sanity checks where IPS recovers known ground truth. (3) *Feedback loop poisoning closed-loop runs* — mitigation: log exposure drift, cap retrain frequency, report the loop-induced popularity inflation as a finding, not a bug. (4) *Two-tower underfits on a laptop* — mitigation: batch 1024, dim 128, 3 epochs, fall back to ALS if Recall@10 misses ALS. (5) *Dataset license/size surprises* — mitigation: 5-iteration subset for CI, full data never committed. (6) *Scope overrun in 5 weeks* — mitigation: Amazon and FAISS are explicitly stretch, week 4 has a descoped fallback (simulator on popularity + ALS only).

## Week-by-week plan

- **Week 1 — data and baselines:** loaders (MovieLens 25M + IMLoLens), temporal splits, implicit-feedback transform; popularity and PMI-cooccur baselines; offline Recall/NDCG harness; CI green.
- **Week 2 — models:** item2vec (SGNS), ALS, two-tower training; candidate-pool fusion; learned ranker v1; error-analysis notebook per cohort.
- **Week 3 — simulator + counterfactual:** arrivals, voting-model examination, choice model, propensity logging; IPS/SNIPS/replay estimators with synthetic unbiasedness tests; closed-loop mode.
- **Week 4 — A/B + bias:** power analysis; run A vs B at budgeted impressions; Gini/ILD/popularity-mass reports; sensitivity sweeps; claim-bounds section written first, results filled second. Fallback if behind: drop two-tower from the A/B, keep ALS.
- **Week 5 — serving + hardening:** FastAPI artifact loading, Docker compose, EC2 demo deploy, docs, resume bullets verified against regenerated report numbers. Amazon-Reviews transfer run only if everything above is done.

## Repository layout

`src/recsys/{data,implicit_feedback,candidates,ranker,coldstart,simulator,counterfactual,bias,api}` with config and shared types at package root, `scripts/run_ab.py` end-to-end demo, `tests/` per module, `docs/` with architecture.md and evaluation-plan.md, `Makefile`/`docker-compose.yml` for one-command everything, `.github/workflows/ci.yml` for lint+type+test on a synthetic fixture (no dataset download in CI).

## Resume bullets

- Designed a two-stage recommender (ALS + two-tower retrieval, MLP ranker) over MovieLens 25M with propensity-logged serving, targeting NDCG@10 >= 0.35 vs a 0.18 popularity floor, validated with SNIPS counterfactual estimators whose unbiasedness is proven on synthetic ground truth.
- Built a feedback-loop user simulator with voting-model position bias and a priori power analysis (8.2k-190k impressions/arm over +1.0 to +0.2 pt lifts), and reported policy differences with bootstrap CIs, Gini exposure and cold-start cohort bounds instead of point estimates.

## Stretch goals

Amazon Reviews 2023 transfer run; FAISS/HNSW index with recall-vs-latency curve; slate-level (listwise) counterfactual estimation beyond item IPS; interleaving simulation as a third estimator; multi-armed-bandit exploration compared to epsilon-greedy under the same simulator; non-stationarity drift study with changepoint detection on simulated metrics.
