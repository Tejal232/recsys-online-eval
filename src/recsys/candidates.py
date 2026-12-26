"""Candidate generation (retrieval). See docs/architecture.md sec. 3.

Implemented for real (NumPy/SciPy): PopularityGenerator, CooccurPMIGenerator,
ALSCandidateGenerator. Torch-backed item2vec (SGNS) and two-tower are provided as
lazy-import factories so CI without torch still passes `import recsys.candidates`;
their training loops are exercised by slow-marked tests.

All generators share the protocol:
    fit(interactions) -> self           # canonical interaction frame
    top_items(user_id, n) -> np.ndarray  # item ids, best first
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, Self

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

from recsys.config import get_settings
from recsys.implicit_feedback import is_positive


class CandidateGenerator(Protocol):
    name: str

    def fit(self, interactions: pd.DataFrame) -> Self: ...

    def top_items(self, user_id: int, n: int) -> np.ndarray: ...

    def scores_for(self, user_id: int, items: np.ndarray) -> np.ndarray: ...


def _user_sequences(interactions: pd.DataFrame) -> dict[int, list[int]]:
    df = interactions.sort_values(["user_id", "timestamp"])
    return {int(u): g["item_id"].astype(int).tolist() for u, g in df.groupby("user_id")}


class PopularityGenerator:
    """Global popularity, exclude-seen. Policy A (the incumbent) in the A/B."""

    name = "popularity"

    def __init__(self, exclude_seen: bool = True) -> None:
        self.exclude_seen = exclude_seen
        self._counts: Counter[int] = Counter()
        self._ranked_items: np.ndarray = np.array([], dtype=np.int64)
        self._max_count: float = 1.0
        self._seen: dict[int, set[int]] = {}

    def fit(self, interactions: pd.DataFrame) -> Self:
        pos = interactions[is_positive(interactions)]
        self._counts = Counter(int(i) for i in pos["item_id"])
        self._ranked_items = np.array(
            [i for i, _ in self._counts.most_common()], dtype=np.int64
        )
        self._max_count = float(max(self._counts.values(), default=1))
        self._seen = {
            int(u): set(map(int, g["item_id"])) for u, g in interactions.groupby("user_id")
        }
        return self

    def top_items(self, user_id: int, n: int) -> np.ndarray:
        seen = self._seen.get(int(user_id), set()) if self.exclude_seen else set()
        out = [int(i) for i in self._ranked_items if int(i) not in seen][:n]
        return np.asarray(out, dtype=np.int64)

    def scores_for(self, user_id: int, items: np.ndarray) -> np.ndarray:
        return np.array([self._counts.get(int(i), 0) / self._max_count for i in items])


class CooccurPMIGenerator:
    """Co-occurrence within a sequence window, PMI-weighted, truncated SVD.

    Deterministic embedding baseline; the cheap predecessor of item2vec.
    """

    name = "cooccur_pmi"

    def __init__(self, window: int = 40, dim: int = 64) -> None:
        self.window = window
        self.dim = dim
        self._item_index: dict[int, int] = {}
        self._item_mat: np.ndarray | None = None
        self._user_vec: dict[int, np.ndarray] = {}

    def fit(self, interactions: pd.DataFrame) -> Self:
        seqs = _user_sequences(interactions)
        item_ids = sorted({i for s in seqs.values() for i in s})
        self._item_index = {it: k for k, it in enumerate(item_ids)}
        m = len(item_ids)
        rows: list[int] = []
        cols: list[int] = []
        total = 0.0
        for seq in seqs.values():
            idx = [self._item_index[i] for i in seq]
            for a_pos, a in enumerate(idx):
                for b in idx[a_pos + 1 : a_pos + 1 + self.window]:
                    if a == b:
                        continue
                    rows.append(a)
                    cols.append(b)
                    total += 1.0
        if not rows:
            self._item_mat = np.zeros((m, self.dim))
            return self
        coo = sparse.coo_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(m, m), dtype=np.float64
        ).tocsr()
        coo = coo + coo.T  # symmetric PMI
        col_sums = np.asarray(coo.sum(axis=0)).ravel()
        pmi = np.asarray(coo.todense())
        with np.errstate(divide="ignore", invalid="ignore"):
            log_term = np.log2((pmi * total) / np.maximum(col_sums[None, :], 1e-9) /
                               np.maximum(col_sums[:, None], 1e-9) + 1e-9)
        pmi = np.log(np.maximum(pmi, 1.0)) * np.maximum(log_term, 0.0)
        k = min(self.dim, m - 2, len(rows))
        u, s, vt = svds(sparse.csr_matrix(pmi), k=max(k, 2))
        emb = u * np.sqrt(s)[None, :]
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        self._item_mat = emb / np.maximum(norms, 1e-9)
        for user, seq in seqs.items():
            vecs = self._item_mat[[self._item_index[i] for i in seq]]
            self._user_vec[user] = vecs.mean(axis=0)
        return self

    def _user_vector(self, user_id: int) -> np.ndarray:
        if self._item_mat is None:
            raise RuntimeError("call fit() first")
        return self._user_vec.get(int(user_id), self._item_mat.mean(axis=0))

    def top_items(self, user_id: int, n: int) -> np.ndarray:
        scores = self._item_mat @ self._user_vector(user_id)  # type: ignore[operator]
        order = np.argsort(-scores)[:n]
        inv = {k: v for v, k in self._item_index.items()}
        return np.array([inv[int(k)] for k in order], dtype=np.int64)

    def scores_for(self, user_id: int, items: np.ndarray) -> np.ndarray:
        v = self._user_vector(user_id)
        out = np.zeros(len(items))
        for j, it in enumerate(items):
            k = self._item_index.get(int(it))
            out[j] = float(v @ self._item_mat[k]) if k is not None else 0.0  # type: ignore[index]
        return out


class ALSCandidateGenerator:
    """Implicit ALS matrix factorization (Hu et al. 2008), NumPy implementation.

    Alternating ridge solves per user/item with precomputed Y^T Y, identical to
    the reference `implicit` library formulation. Laptop-scale by design; the
    upgrade path (CUDA conjugate gradient / distributed) is documented in README.
    """

    name = "als"

    def __init__(self, dim: int | None = None, reg: float | None = None,
                 alpha: float | None = None, iters: int | None = None,
                 seed: int | None = None) -> None:
        s = get_settings()
        self.dim = dim or s.als_dim
        self.reg = reg if reg is not None else s.als_reg
        self.alpha = alpha if alpha is not None else s.als_alpha
        self.iters = iters or s.als_iters
        self.seed = seed if seed is not None else s.seed
        self._users: np.ndarray | None = None
        self._items: np.ndarray | None = None
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None

    def fit(self, interactions: pd.DataFrame) -> Self:
        pos = interactions[is_positive(interactions)]
        self._users = np.sort(pos["user_id"].unique())
        self._items = np.sort(pos["item_id"].unique())
        uidx = {int(u): k for k, u in enumerate(self._users)}
        iidx = {int(i): k for k, i in enumerate(self._items)}
        conf = 1.0 + self.alpha * np.clip(
            pos["rating"].fillna(5.0).to_numpy(dtype="float64") / 5.0, 0.05, 1.0
        )
        rows = np.array([uidx[int(u)] for u in pos["user_id"]])
        cols = np.array([iidx[int(i)] for i in pos["item_id"]])
        c = sparse.csr_matrix((conf, (rows, cols)), shape=(len(self._users), len(self._items)))
        rng = np.random.default_rng(self.seed)
        Y = rng.normal(0, 0.01, (len(self._items), self.dim))
        X = rng.normal(0, 0.01, (len(self._users), self.dim))
        csr = c.tocsr()
        for _ in range(self.iters):
            X = self._solve_side(csr, Y, X)
            Y = self._solve_side(csr.T.tocsr(), X, Y)
        self.user_factors, self.item_factors = X, Y
        return self

    def _solve_side(self, C: sparse.csr_matrix, F: np.ndarray, W: np.ndarray) -> np.ndarray:
        FtF = F.T @ F + self.reg * np.eye(self.dim)
        out = np.zeros_like(W)
        for row in range(C.shape[0]):
            start, end = C.indptr[row], C.indptr[row + 1]
            if start == end:
                continue
            idx = C.indices[start:end]
            cu = C.data[start:end]  # confidences c_ui
            Fi = F[idx]
            # A = FtF + Fi^T (diag(cu-1)) Fi ; b = Fi^T cu
            A = FtF + Fi.T @ (Fi * (cu - 1.0)[:, None])
            b = Fi.T @ cu
            out[row] = np.linalg.solve(A + 1e-9 * np.eye(self.dim), b)
        return out

    def _index(self) -> tuple[dict[int, int], dict[int, int]]:
        assert self._users is not None and self._items is not None
        return ({int(u): k for k, u in enumerate(self._users)},
                {int(i): k for k, i in enumerate(self._items)})

    def item_vectors(self) -> dict[int, np.ndarray]:
        """Item id -> ALS factor: the space `recsys.bias.intra_list_diversity`
        measures in, per the README (item embeddings double as the diversity space)."""
        assert self._items is not None and self.item_factors is not None, "call fit() first"
        return {int(i): self.item_factors[k] for k, i in enumerate(self._items)}

    def top_items(self, user_id: int, n: int) -> np.ndarray:
        assert self._items is not None, "call fit() first"
        u_idx, i_idx = self._index()
        k = u_idx.get(int(user_id))
        if k is None or self.item_factors is None:  # cold user -> global item norms
            norms = None
            if self.item_factors is not None:
                norms = np.linalg.norm(self.item_factors, axis=1)
            order = np.argsort(-norms)[:n] if norms is not None else np.arange(n)
            return self._items[order]
        assert self.user_factors is not None
        scores = self.item_factors @ self.user_factors[k]
        order = np.argsort(-scores)[:n]
        return self._items[order]

    def scores_for(self, user_id: int, items: np.ndarray) -> np.ndarray:
        u_idx, i_idx = self._index()
        k = u_idx.get(int(user_id))
        assert self.user_factors is not None and self.item_factors is not None
        if k is None:
            return np.zeros(len(items))
        vec = self.user_factors[k]
        return np.array([float(vec @ self.item_factors[i_idx[int(i)]]) if int(i) in i_idx
                         else 0.0 for i in items])


# ---------------------------------------------------------------------------
# Torch-backed models: lazy import so the package works without torch in CI.
# ---------------------------------------------------------------------------


class _EmbeddingResult:
    """Container returned by both torch factories: id lookup + dense vectors."""

    def __init__(self, item_ids: np.ndarray, vectors: np.ndarray) -> None:
        self.item_ids = item_ids
        self.vectors = vectors
        self.index = {int(i): k for k, i in enumerate(item_ids)}

    def vector(self, item_id: int) -> np.ndarray:
        return self.vectors[self.index[int(item_id)]]


def build_item2vec(
    sequences: Mapping[int, Sequence[int]], dim: int = 64, window: int = 5,
    negatives: int = 5, epochs: int = 3, lr: float = 0.025, seed: int = 42,
) -> Any:
    """Item2Vec skip-gram with negative sampling (torch).

    Returns (result: _EmbeddingResult, train_loss: float). Implement note: the
    embedding matrix doubles as the diversity-metric space (recsys.bias).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    item_ids = np.array(sorted({i for s in sequences.values() for i in s}), dtype=np.int64)
    index = {int(i): k for k, i in enumerate(item_ids)}
    pairs: list[tuple[int, int]] = []
    for seq in sequences.values():
        idx = [index[int(i)] for i in seq]
        for pos, a in enumerate(idx):
            for b in idx[max(0, pos - window): pos + window + 1]:
                if a != b:
                    pairs.append((a, b))
    pairs_t = torch.tensor(pairs, dtype=torch.long)
    model = nn.Embedding(len(item_ids), dim)
    context = nn.Embedding(len(item_ids), dim)
    opt = torch.optim.Adam([*model.parameters(), *context.parameters()], lr=lr)
    n_neg = int(0.25 * len(pairs_t))
    for _ in range(epochs):
        perm = torch.randperm(len(pairs_t))[: max(n_neg, 1024)]
        batch = pairs_t[perm]
        pos_score = (model(batch[:, 0]) * context(batch[:, 1])).sum(-1)
        neg_idx = torch.randint(0, len(item_ids), (batch.shape[0], negatives))
        neg_score = (model(batch[:, 0])[:, None, :] * context(neg_idx)).sum(-1)
        loss = -F.logsigmoid(pos_score).mean() - F.logsigmoid(-neg_score).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        vecs = model.weight.cpu().numpy()
    return _EmbeddingResult(item_ids, vecs), float(loss.item())


def build_two_tower(
    interactions: pd.DataFrame, dim: int | None = None, temperature: float | None = None,
    epochs: int | None = None, batch_size: int | None = None, seed: int | None = None,
) -> Any:
    """Two-tower retrieval (torch), in-batch sampled softmax.

    Returns a trained `TwoTowerRetriever` (see its docstring) exposing
    top_items(user_id, n) with the CandidateGenerator protocol. Implement in
    week 2; the training step below is the contract the slow test asserts.
    """
    import torch
    import torch.nn as nn

    s = get_settings()
    emb_dim: int = dim or s.embed_dim
    temp = temperature or s.softmax_temp
    epochs = epochs or s.train_epochs
    batch_size = batch_size or s.batch_size
    torch.manual_seed(seed if seed is not None else s.seed)

    pos = interactions[is_positive(interactions)]
    users = np.sort(pos["user_id"].unique())
    items = np.sort(pos["item_id"].unique())
    uidx = {int(u): k for k, u in enumerate(users)}
    iidx = {int(i): k for k, i in enumerate(items)}

    class Towers(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.user = nn.Embedding(len(users), emb_dim)
            self.item = nn.Embedding(len(items), emb_dim)

        def forward(self, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
            un = nn.functional.normalize(self.user(u), dim=-1)
            in_ = nn.functional.normalize(self.item(i), dim=-1)
            return (un @ in_.T) / temp  # in-batch logits

    towers = Towers()
    opt = torch.optim.Adam(towers.parameters(), lr=1e-3)
    pairs = torch.tensor(
        [(uidx[int(u)], iidx[int(i)]) for u, i in
         zip(pos["user_id"].to_numpy(), pos["item_id"].to_numpy(), strict=True)],
        dtype=torch.long,
    )
    for _ in range(epochs):
        perm = torch.randperm(len(pairs))
        for start in range(0, len(pairs), batch_size):
            b = pairs[perm[start: start + batch_size]]
            logits = towers(b[:, 0], b[:, 1])
            labels = torch.arange(logits.shape[0])
            loss = nn.functional.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()

    class TwoTowerRetriever:
        name = "two_tower"

        def __init__(self) -> None:
            self._users, self._items = users, items
            with torch.no_grad():
                self._U = nn.functional.normalize(towers.user.weight, dim=-1).cpu().numpy()
                self._I = nn.functional.normalize(towers.item.weight, dim=-1).cpu().numpy()

        def top_items(self, user_id: int, n: int) -> np.ndarray:
            k = uidx.get(int(user_id))
            scores = self._I @ (self._U[k] if k is not None else self._U.mean(0))
            return self._items[np.argsort(-scores)[:n]]

        def scores_for(self, user_id: int, it_arr: np.ndarray) -> np.ndarray:
            out = np.zeros(len(it_arr))
            for j, it in enumerate(it_arr):
                kk = iidx.get(int(it))
                if kk is not None and int(user_id) in uidx:
                    out[j] = float(self._U[uidx[int(user_id)]] @ self._I[kk])
            return out

    return TwoTowerRetriever()


class CandidatePool:
    """Fuse generators by quota into one ranked candidate list per request."""

    name = "pool"

    def __init__(self, generators: Sequence[CandidateGenerator],
                 quotas: Sequence[int] | None = None) -> None:
        self.generators = list(generators)
        total = get_settings().candidate_pool
        if quotas is not None:
            self.quotas = list(quotas)
        else:
            self.quotas = [total // max(len(self.generators), 1)] * len(self.generators)

    def fit(self, interactions: pd.DataFrame) -> Self:
        for g in self.generators:
            g.fit(interactions)
        return self

    def propose(self, user_id: int) -> pd.DataFrame:
        """Columns: item_id, source, gen_score, gen_rank."""
        frames: list[pd.DataFrame] = []
        for gen, quota in zip(self.generators, self.quotas, strict=True):
            top = gen.top_items(user_id, quota)
            if len(top) == 0:
                continue
            frames.append(pd.DataFrame({
                "item_id": top,
                "source": gen.name,
                "gen_score": gen.scores_for(user_id, top),
                "gen_rank": np.arange(len(top)),
            }))
        if not frames:
            return pd.DataFrame(columns=["item_id", "source", "gen_score", "gen_rank"])
        pool = pd.concat(frames, ignore_index=True)
        # keep best occurrence per item
        return (pool.sort_values("gen_score", ascending=False)
                .drop_duplicates("item_id").reset_index(drop=True))
