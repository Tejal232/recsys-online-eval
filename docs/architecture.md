# Architecture

Status: design specification. Numbers referenced here are targets defined in
`docs/evaluation-plan.md`, never achieved results.

## 1. Data layer (`src/recsys/data/`)

- `movielens.py` loads `ml-25m/ratings.csv`, `movies.csv`, and the IMLoLens
  sidecar tables (views, rating skips) into a canonical `Interaction` frame:
  `(user_id, item_id, timestamp, rating, kind)`. `kind in {explicit, view, play, skip}`.
- `amazon.py` loads Amazon Reviews 2023 JSON-lines (5-core category subset),
  maps `parent_asin -> item_id`, marks `verified_purchase` as the conversion proxy.
- `splits.py` implements **strict temporal leave-last-out**: per user, the last
  interaction in time is test, the second-last validation, everything before is
  train. No future leakage is permitted even in validation. A `cold_mask` is
  computed from train-split item ages only.
- Dataset files live under `data/raw/` (git-ignored). CI never downloads data;
  tests use the synthetic fixtures in `tests/conftest.py`.

## 2. Implicit feedback (`src/recsys/implicit_feedback.py`)

Converts explicit/implicit rows into confidence-weighted events:
`c_ui = 1 + alpha * r_ui` with `rating -> {0,1}` positives per the README
labeling rules, plus sessionization by inactivity gap (default 30 minutes).
Every downstream retriever trains on this representation so the definition of
"positive" exists in exactly one place.

## 3. Candidate generation (`src/recsys/candidates.py`)

Uniform interface `CandidateGenerator.fit(interactions) / .rank_users(users, n)`.

| Generator | Method | Notes |
|---|---|---|
| Popularity | global + personalized (exclude-seen) | incumbent policy A |
| CooccurPMI | PMI-SVD on windowed co-occurrence | deterministic, no seeds |
| Item2Vec | SGNS skip-gram on user sequences (PyTorch) | doubles as embedding source for diversity metrics |
| ALS | implicit matrix factorization (Hu et al. ridge alternation, NumPy) | 64 dim, reg 0.1, 15 iters (targets) |
| TwoTower | PyTorch dnn, in-batch sampled softmax | dim 128, batch 1024, temp 0.05 (targets) |

`CandidatePool` merges top-n from each generator with quota allocation and
dedup, yielding ~200 fused candidates per request for the ranker.

## 4. Ranking (`src/recsys/ranker.py`)

`FeatureBuilder` produces per (user, candidate) rows: fused match score,
per-generator rank position, user activity, item novelty (age + exposure count),
content affinity (cosine to user's recent item embeddings). `LearnedRanker`
is an MLP (256-64-1) trained with weighted BCE / BPR pairwise loss on
simulator or offline labels. Retrieval optimizes Recall@K; the ranker optimizes
NDCG@K on the fused slate.

## 5. Cold start (`src/recsys/coldstart.py`)

Items in the age bucket `< 1 simulated day` bypass collaborative scores and are
scored by content similarity (genre Jaccard + TF-IDF title cosine) against the
user's recent consumption. A `ColdStartPolicy` wraps any base policy with
epsilon-greedy exploration (target epsilon 0.10) and **must** return the
propensity of every slot so counterfactual estimators remain valid for
exploration traffic.

## 6. Serving (`src/recsys/api/`)

FastAPI loads artifacts from `ARTIFACTS_DIR` at startup; endpoints:
`/health`, `/recommend (user_id, k) -> {item_ids, scores, propensities, policy_id}`,
`/metrics`. Propensity logging is in the serving path, not the simulator, so
the log schema matches what an online experiment would emit. Latency targets:
p50 < 50 ms, p95 < 150 ms at k=10 with cached embeddings on t3.micro-class CPU.

## 7. Simulator (`src/recsys/simulator.py`)

Discrete-event loop: Poisson request arrivals -> policy produces a slate ->
voting-model examination `theta[pos]` (monotone decreasing, default linear-in-
rank view) -> choice model `P(click | examined, item) = sigmoid(beta * utility(item) + noise)` ->
impression log rows with `propensity = P(display) * theta[pos]`. Modes:
`open_loop` (fixed hidden utilities) and `closed_loop` (utilities update from
accumulated exposure, reproducing the feedback loop). Seeded; deterministic
given `(seed, policy, budget)`.

## 8. Counterfactual evaluation (`src/recsys/counterfactual.py`)

IPS with propensity clipping (threshold config), SNIPS, cached replay of policy
B on policy A's log, bootstrap CIs, and the closed-form two-proportion power
analysis. See `evaluation-plan.md` for the estimator math and claim bounds.

## 9. Bias audit (`src/recsys/bias.py`)

Gini of exposure, intra-list diversity at k from item2vec embeddings,
popularity-mass at k, catalog coverage, Spearman(exposure, popularity), and
per-cohort (item-age, user-activity) breakdowns. Runs on both offline outputs
and simulated logs.

## 10. Deployment topology

Local Docker Compose (api + one-shot `simulate` job) is the primary runtime.
AWS demo footprint: ECR image -> EC2 t3.micro -> logs to CloudWatch; artifacts
on S3. All training and simulation stay local; nothing accrues cost while idle
(instances stopped via `make aws-hint` instructions, see README).
