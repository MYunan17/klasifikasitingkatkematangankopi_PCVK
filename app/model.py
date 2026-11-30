"""Model klasifikasi: (StandardScaler) -> PCA -> KNN."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import PROFILE_JURNAL, PROFILE_JURNAL_TRIM, PROFILE_STANDAR

CLASSES = ["mentah", "cukup_matang", "matang"]
LABEL_NAMES = {"mentah": "Mentah", "cukup_matang": "Cukup matang", "matang": "Matang"}

# Jarak ke tetangga terdekat yang melebihi batas ini dianggap bukan buah kopi yang dikenal.
DISTANCE_MARGIN = 1.5
DISTANCE_PERCENTILE = 99


def model_filename(profile: str) -> str:
    return "model.joblib" if profile == PROFILE_STANDAR else f"model_{profile}.joblib"


@dataclass
class Prediction:
    label: str | None
    votes: dict[str, int]
    confidence: float
    distance: float
    unknown: bool


class RipenessModel:
    def __init__(self, pipeline: Pipeline, train_labels: np.ndarray, distance_limit: float, meta: dict):
        self.pipeline = pipeline
        self.train_labels = train_labels
        self.distance_limit = distance_limit
        self.meta = meta

    @property
    def k(self) -> int:
        return int(self.pipeline.named_steps["knn"].n_neighbors)

    @property
    def profile(self) -> str:
        return self.meta.get("profile", PROFILE_STANDAR)

    def predict(self, vector: np.ndarray) -> Prediction:
        x = np.asarray(vector, dtype=np.float64).reshape(1, -1)
        z = self.pipeline[:-1].transform(x)
        knn = self.pipeline.named_steps["knn"]
        dist, idx = knn.kneighbors(z)
        neighbor_labels = self.train_labels[idx[0]]
        votes = {c: 0 for c in CLASSES}
        votes.update(Counter(neighbor_labels.tolist()))
        proba = knn.predict_proba(z)[0]
        best = int(np.argmax(proba))
        label = str(knn.classes_[best])
        mean_dist = float(dist.mean())
        unknown = mean_dist > self.distance_limit
        return Prediction(
            label=None if unknown else label,
            votes=votes,
            confidence=float(proba[best]),
            distance=mean_dist,
            unknown=unknown,
        )

    def save(self, path: Path | str) -> None:
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "train_labels": self.train_labels,
                "distance_limit": self.distance_limit,
                "meta": self.meta,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path | str) -> "RipenessModel":
        d = joblib.load(path)
        return cls(d["pipeline"], d["train_labels"], d["distance_limit"], d["meta"])


def fit_model(X: np.ndarray, y: np.ndarray, k: int = 3, variance: float = 0.95,
              profile: str = PROFILE_STANDAR) -> RipenessModel:
    if profile in (PROFILE_JURNAL, PROFILE_JURNAL_TRIM):
        # Jurnal: PCA direduksi menjadi 2 komponen. Semua fitur sudah di rentang 0-1, tanpa scaler.
        steps = [("pca", PCA(n_components=2, svd_solver="full"))]
    else:
        steps = [("scaler", StandardScaler()),
                 ("pca", PCA(n_components=variance, svd_solver="full"))]
    pipeline = Pipeline(steps + [("knn", KNeighborsClassifier(n_neighbors=k, metric="euclidean"))])
    pipeline.fit(X, y)

    # Batas jarak: sebaran jarak tetangga antar data latih (leave-one-out).
    z = pipeline[:-1].transform(X)
    knn = pipeline.named_steps["knn"]
    dist, _ = knn.kneighbors(z, n_neighbors=k + 1)
    loo = dist[:, 1:].mean(axis=1)
    limit = float(np.percentile(loo, DISTANCE_PERCENTILE) * DISTANCE_MARGIN)

    pca = pipeline.named_steps["pca"]
    meta = {
        "profile": profile,
        "classes": CLASSES,
        "k": k,
        "n_components": int(pca.n_components_),
        "explained_variance": float(pca.explained_variance_ratio_.sum()),
        "n_samples": int(len(y)),
    }
    return RipenessModel(pipeline, np.asarray(y), limit, meta)
