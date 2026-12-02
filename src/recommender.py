"""Inference helpers for the Instacart grocery recommender.

Works only with the plain arrays/tables saved by the notebook (Part 17) in
models/recommender_bundle.pkl, so it does not need the notebook's classes.
"""
import os
import pickle

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize

DEFAULT_BUNDLE = os.path.join(os.path.dirname(__file__), "..", "models", "recommender_bundle.pkl")


def load_bundle(path=DEFAULT_BUNDLE):
    with open(path, "rb") as f:
        return pickle.load(f)


def _minmax(s):
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s)


def _log_weight(row):
    w = row.copy().astype(np.float32)
    w.data = np.log1p(w.data)
    return w


class Recommender:
    """Wraps the saved bundle and produces recommendations for one customer."""

    def __init__(self, bundle):
        self.b = bundle
        self.items = bundle["items"].reset_index(drop=True)
        self.X = bundle["X"].tocsr()
        self.n_users, self.n_items = self.X.shape
        self.S = bundle["knn_S"].tocsr()
        self.F = bundle["content_F"].tocsr()
        self.U, self.V = bundle["als_U"], bundle["als_V"]
        self.weights = bundle["hybrid_weights"]
        self.pop = np.asarray(bundle["popularity"], dtype=np.float64)
        self.test_baskets = bundle.get("test_baskets", {})
        self.user_ids = np.asarray(bundle["user_ids"])
        self._uid_to_idx = {int(u): i for i, u in enumerate(self.user_ids)}

    def user_index(self, customer_id):
        return self._uid_to_idx[int(customer_id)]

    def history(self, u, n=10):
        row = self.X[u]
        order = np.argsort(-row.data)[:n]
        idx = row.indices[order]
        return pd.DataFrame({"Product": self.items.loc[idx, "product_name"].to_numpy(),
                             "Aisle": self.items.loc[idx, "aisle"].to_numpy(),
                             "Orders containing it": row.data[order].astype(int)})

    @staticmethod
    def _top(scores, k, exclude=None):
        s = scores.astype(np.float64).copy()
        if exclude is not None and len(exclude):
            s[np.asarray(exclude)] = -np.inf
        top = np.argpartition(-s, k)[:k]
        return top[np.argsort(-s[top])]

    def hybrid_scores(self, u):
        w = _log_weight(self.X[u])
        parts = {
            "ALS": self.U[u] @ self.V.T,
            "ItemKNN": (w @ self.S).toarray().ravel(),
            "ContentBased": (normalize(w @ self.F) @ self.F.T).toarray().ravel(),
        }
        return sum(wt * _minmax(parts[n]) for n, wt in self.weights.items() if wt > 0)

    def discover(self, u, k=10):
        return self._top(self.hybrid_scores(u), k, exclude=self.X[u].indices)

    def buy_again(self, u, k=10):
        row = self.X[u].toarray().ravel() + self.pop / (self.pop.max() + 1) * 1e-3
        return self._top(row, k)

    def popular(self, k=10, exclude=None):
        return self._top(self.pop, k, exclude=exclude)

    def cold_start(self, picks, k=10):
        picks = list(picks)
        v = sp.csr_matrix((np.ones(len(picks)), (np.zeros(len(picks), dtype=int), picks)),
                          shape=(1, self.n_items), dtype=np.float32)
        s = (0.5 * _minmax((v @ self.S).toarray().ravel())
             + 0.5 * _minmax((normalize(v @ self.F) @ self.F.T).toarray().ravel()))
        return self._top(s, k, exclude=picks)

    def explain(self, u, i, mode="discover"):
        row = self.X[u]
        if mode == "popular":
            return f"One of the most popular products ({int(self.pop[i])} shoppers bought it)."
        count = row[0, i]
        if count > 0:
            return f"You've bought this in {int(count)} past order{'s' if count != 1 else ''}."
        hist, wts = row.indices, np.log1p(row.data)
        contrib = wts * self.S[hist, i].toarray().ravel()
        best = int(np.argmax(contrib))
        if contrib[best] > 0.01:
            return f"Shoppers who buy {self.items.at[hist[best], 'product_name']} also buy this."
        sims = (self.F[hist] @ self.F[i].T).toarray().ravel()
        best = int(np.argmax(sims))
        if sims[best] > 0.01:
            return f"Similar to {self.items.at[hist[best], 'product_name']} you buy (aisle: {self.items.at[i, 'aisle']})."
        return f"Popular in {self.items.at[i, 'department']}."

    def table(self, u, idx, mode="discover", show_truth=True):
        out = pd.DataFrame({
            "Rank": np.arange(1, len(idx) + 1),
            "Product": self.items.loc[idx, "product_name"].to_numpy(),
            "Aisle": self.items.loc[idx, "aisle"].to_numpy(),
            "Why": [self.explain(u, int(i), mode) for i in idx],
        })
        if show_truth:
            nxt = self.test_baskets.get(u, set())
            out["In real next order"] = ["✅" if int(i) in nxt else "" for i in idx]
        return out
