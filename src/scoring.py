"""Validated CSV ingestion, frozen model scoring, and inspection-budget metrics."""

from __future__ import annotations

import csv
import io
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .freeze import verify_frozen
from .train import ARTIFACTS


def read_batch_csv(source: str | bytes | Path | io.BytesIO, features: list[str]) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Accept a flat upload or the original license preamble, preserving row order."""
    if isinstance(source, Path):
        raw = source.read_bytes()
    elif isinstance(source, str):
        raw = source.encode("utf-8")
    elif isinstance(source, bytes):
        raw = source
    else:
        raw = source.getvalue() if hasattr(source, "getvalue") else source.read()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must be UTF-8 encoded") from exc
    lines = content.splitlines()
    feature_set = set(features)
    header_line = None
    header = None
    for index, line in enumerate(lines):
        cells = next(csv.reader([line]))
        if len(feature_set.intersection(cells)) >= 2:
            header_line, header = index, cells
            break
    if header_line is None or header is None:
        raise ValueError("No sensor-column CSV header found")
    if len(header) != len(set(header)):
        raise ValueError("Duplicate CSV column names")
    missing = [name for name in features if name not in header]
    if missing:
        raise ValueError(f"Missing {len(missing)} required sensor columns: {', '.join(missing[:8])}")
    try:
        frame = pd.read_csv(io.StringIO(content), skiprows=header_line,
                            na_values=["na"], low_memory=False)
    except pd.errors.ParserError as exc:
        raise ValueError(f"Malformed CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("CSV has no records")
    x = frame.loc[:, features].copy()
    for name in features:
        numeric = pd.to_numeric(x[name], errors="coerce")
        invalid = x[name].notna() & numeric.isna()
        if invalid.any():
            row = int(np.flatnonzero(invalid.to_numpy())[0]) + 1
            raise ValueError(f"Malformed numeric value in {name}, record {row}")
        if np.isinf(numeric.to_numpy(dtype=np.float64)).any():
            raise ValueError(f"Infinite numeric value in {name}")
        x[name] = numeric
    labels = None
    if "class" in frame:
        if frame["class"].isna().any() or not frame["class"].isin(["neg", "pos"]).all():
            raise ValueError("class must contain only neg or pos")
        labels = frame["class"].map({"neg": 0, "pos": 1}).to_numpy(dtype=np.int8)
    return x, labels


class FrozenModels:
    def __init__(self) -> None:
        self.metadata = verify_frozen()
        self.features = self.metadata["features"]
        self.selected = self.metadata["intended_demo_model"]
        self.models = {}
        os.environ["KERAS_BACKEND"] = "jax"
        os.environ["JAX_PLATFORM_NAME"] = "cpu"
        for name, config in self.metadata["models"].items():
            if name == "keras_mlp":
                import keras
                self.models[name] = (
                    keras.models.load_model(ARTIFACTS / config["artifact"]),
                    joblib.load(ARTIFACTS / config["preprocessing_artifact"]),
                )
            else:
                self.models[name] = joblib.load(ARTIFACTS / config["artifact"])

    def scores(self, x: pd.DataFrame) -> dict[str, np.ndarray]:
        if list(x.columns) != self.features:
            raise ValueError("Feature order does not match the frozen schema")
        scores = {}
        for name, model in self.models.items():
            if name == "keras_mlp":
                network, preprocess = model
                values = preprocess.transform(x).astype("float32")
                score = network.predict(values, verbose=0).ravel()
            else:
                score = model.predict_proba(x)[:, 1]
            scores[name] = np.asarray(score, dtype=np.float64)
        return scores


def budget_metrics(labels: np.ndarray, scores: np.ndarray, budget: int) -> dict:
    if not 0 <= budget <= len(labels) or len(scores) != len(labels):
        raise ValueError("Budget must be between zero and the batch size")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary")
    order = np.argsort(-scores, kind="stable")
    flagged = np.zeros(len(labels), dtype=bool)
    flagged[order[:budget]] = True
    tp = int(np.sum(flagged & (labels == 1)))
    fp = int(np.sum(flagged & (labels == 0)))
    fn = int(np.sum(~flagged & (labels == 1)))
    tn = int(np.sum(~flagged & (labels == 0)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "cost": 10 * fp + 500 * fn,
            "flagged_pct": 100 * budget / len(labels)}


def ranked_results(scores: dict[str, np.ndarray], selected: str, budget: int,
                   threshold: float, labels: np.ndarray | None = None) -> pd.DataFrame:
    selected_scores = scores[selected]
    size = len(selected_scores)
    if not 0 <= budget <= size:
        raise ValueError("Budget must be between zero and the batch size")
    order = np.argsort(-selected_scores, kind="stable")
    rank = np.empty(size, dtype=np.int64)
    rank[order] = np.arange(1, size + 1)
    result = pd.DataFrame({"record_number": np.arange(1, size + 1), "rank": rank})
    for name, values in scores.items():
        result[f"{name}_score"] = values
    result["threshold_inspection_flag"] = selected_scores >= threshold
    result["budget_inspection_flag"] = rank <= budget
    if labels is not None:
        result["historical_class"] = np.where(labels == 1, "pos", "neg")
    return result.sort_values("rank", kind="stable").reset_index(drop=True)
