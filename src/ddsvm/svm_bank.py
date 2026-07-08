from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.svm import SVC


@dataclass(frozen=True)
class BoundaryBank:
    weights: np.ndarray
    norms: np.ndarray
    bias: np.ndarray
    d_min: np.ndarray
    d_max: np.ndarray

    @property
    def num_classes(self) -> int:
        return int(self.weights.shape[0])


def fit_ovr_bank(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    c: float,
    max_iter: int = 1000,
    tol: float = 1e-6,
    random_state: int | None = None,
) -> BoundaryBank:
    weights = []
    norms = []
    bias = []
    d_min = np.zeros(num_classes, dtype=np.float32)
    d_max = np.zeros(num_classes, dtype=np.float32)

    for cls in range(num_classes):
        binary = np.where(labels == cls, 1, -1)
        svm = SVC(
            C=c,
            kernel="linear",
            class_weight="balanced",
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
        )
        svm.fit(features, binary)

        w = np.dot(svm.dual_coef_, svm.support_vectors_).astype(np.float32).reshape(-1)
        b = np.float32(svm.intercept_[0])
        norm = np.float32(np.linalg.norm(w))
        if norm == 0:
            norm = np.float32(1.0)
        unit_w = w / norm

        cls_scores = features[labels == cls] @ w + b
        cls_dist = cls_scores / norm
        weights.append(unit_w)
        norms.append(norm)
        bias.append(b)
        d_min[cls] = np.min(cls_dist)
        d_max[cls] = np.max(cls_dist)

    return BoundaryBank(
        weights=np.stack(weights).astype(np.float32),
        norms=np.asarray(norms, dtype=np.float32),
        bias=np.asarray(bias, dtype=np.float32),
        d_min=d_min,
        d_max=d_max,
    )


def decision_scores(features: np.ndarray, bank: BoundaryBank) -> np.ndarray:
    raw_weights = bank.weights * bank.norms[:, None]
    return features @ raw_weights.T + bank.bias
