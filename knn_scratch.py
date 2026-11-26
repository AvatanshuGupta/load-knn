"""
knn_scratch.py  -  K-Nearest-Neighbours classifier written from scratch (NumPy only).

Improvements over the basic loop-based version
----------------------------------------------
1. Built-in preprocessing: median imputation + optional z-score scaling (fitted on train only).
   KNN is distance based, so feature scales matter (P in watts vs PF in 0..1). Scaling usually
   helps but not always, so it is a switch (standardize=True/False) that you can tune by CV.
2. Fully vectorised distance computation (matrix maths, no Python loop over samples),
   processed in batches so memory stays bounded.
3. np.argpartition for the top-k search instead of sorting every distance.
4. Optional distance-weighted voting (closer neighbours count more).
5. predict_proba() - needed for ROC-AUC and SHAP.
6. Deterministic tie-breaking (the nearest neighbour wins a tie).

Keep this file importable on its own so a pickled/joblib model can be loaded anywhere.
"""
import numpy as np


class KNNClassifier:
    def __init__(self, k=5, weights="distance", standardize=True, batch_size=512):
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.k = int(k)
        self.weights = weights
        self.standardize = standardize
        self.batch_size = int(batch_size)

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2-D and have the same number of rows as y")

        X = np.where(np.isfinite(X), X, np.nan)          # inf -> nan
        self.median_ = np.nan_to_num(np.nanmedian(X, axis=0))   # all-nan column -> 0
        X = np.where(np.isnan(X), self.median_, X)

        if self.standardize:
            self.mean_ = X.mean(axis=0)
            std = X.std(axis=0)
            self.std_ = np.where(std < 1e-12, 1.0, std)   # constant column -> no divide-by-0
        else:
            self.mean_, self.std_ = np.zeros(X.shape[1]), np.ones(X.shape[1])

        self.classes_, self.y_ = np.unique(y, return_inverse=True)   # labels -> 0..C-1
        self.X_ = (X - self.mean_) / self.std_
        self._sq_train = (self.X_ ** 2).sum(axis=1)
        return self

    # ------------------------------------------------------------ internals
    def _prep(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X = np.where(np.isfinite(X), X, np.nan)
        X = np.where(np.isnan(X), self.median_, X)
        return (X - self.mean_) / self.std_

    def _vote_batch(self, Xb):
        """Return class-vote matrix (n_batch, n_classes) for one batch of scaled samples."""
        k = min(self.k, len(self.X_))
        # squared euclidean: |a-b|^2 = |a|^2 + |b|^2 - 2ab   (one big matrix product)
        d2 = (Xb ** 2).sum(1)[:, None] + self._sq_train[None, :] - 2.0 * Xb @ self.X_.T
        np.maximum(d2, 0.0, out=d2)

        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]          # k nearest (unordered)
        dk = np.take_along_axis(d2, idx, axis=1)
        order = np.argsort(dk, axis=1)                           # order them nearest-first
        idx = np.take_along_axis(idx, order, axis=1)
        dk = np.sqrt(np.take_along_axis(dk, order, axis=1))

        w = np.ones_like(dk) if self.weights == "uniform" else 1.0 / (dk + 1e-9)
        w = w + 1e-9 * np.arange(k, 0, -1)                       # tiny bonus: nearest wins ties

        labels = self.y_[idx]
        votes = np.zeros((len(Xb), len(self.classes_)))
        for c in range(len(self.classes_)):
            votes[:, c] = (w * (labels == c)).sum(axis=1)
        return votes

    # -------------------------------------------------------------- predict
    def predict_proba(self, X):
        Xs = self._prep(X)
        out = []
        for s in range(0, len(Xs), self.batch_size):
            v = self._vote_batch(Xs[s:s + self.batch_size])
            out.append(v / v.sum(axis=1, keepdims=True))
        return np.vstack(out)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))