"""Classical ML baselines on hand-extracted features (see src.data.preprocessing.extract_features)."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def build_baseline(kind: str = "logreg", random_state: int = 42) -> Pipeline:
    """Return an sklearn pipeline. kind: 'logreg' or 'rf'."""
    if kind == "logreg":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)
    elif kind == "rf":
        clf = RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=random_state
        )
    else:
        raise ValueError(f"Unknown baseline kind: {kind!r} (use 'logreg' or 'rf')")
    return make_pipeline(StandardScaler(), clf)
