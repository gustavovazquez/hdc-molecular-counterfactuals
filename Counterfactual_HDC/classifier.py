"""
HDC prototype classifier — trained once on a molecule HV matrix, returns a
score function and class prototypes that the counterfactual explainer needs.
"""
from __future__ import annotations
import numpy as np


class ProtoClassifier:
    """L2-normalized cosine-prototype HDC classifier with score = cos(H, p+) - cos(H, p-)."""

    def __init__(self):
        self.pp = None
        self.pn = None
        self.pp_n = None
        self.pn_n = None

    def fit(self, H_train: np.ndarray, y_train: np.ndarray):
        Hn = H_train / (np.linalg.norm(H_train, axis=1, keepdims=True) + 1e-12)
        pp = Hn[y_train == 1].sum(0)
        pn = Hn[y_train == 0].sum(0)
        self.pp_n = float(np.linalg.norm(pp) + 1e-12)
        self.pn_n = float(np.linalg.norm(pn) + 1e-12)
        self.pp = (pp / self.pp_n).astype(np.float32)
        self.pn = (pn / self.pn_n).astype(np.float32)
        return self

    def score(self, H: np.ndarray) -> np.ndarray:
        """Margin score: positive means class 1, negative means class 0."""
        if H.ndim == 1:
            n = np.linalg.norm(H) + 1e-12
            return float(H @ self.pp / n - H @ self.pn / n)
        Hn = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-12)
        return Hn @ self.pp - Hn @ self.pn

    def predict(self, H: np.ndarray):
        s = self.score(H)
        return (np.asarray(s) > 0).astype(int)

    def score_from_raw(self, raw: np.ndarray) -> float:
        """Convenience: bipolarize raw then score."""
        H = np.sign(raw); H[H == 0] = 1
        n = np.linalg.norm(H) + 1e-12
        return float(H @ self.pp / n - H @ self.pn / n)
