"""Reproduce the published development comparison from frozen artifacts."""

from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import average_precision_score

from .scoring import FrozenModels
from .train import ARTIFACTS, DATA, REPORTS, confusion, load_training_csv


def main() -> None:
    bundle = FrozenModels()
    x, y = load_training_csv(DATA)
    with np.load(ARTIFACTS / "split_indices.npz", allow_pickle=False) as splits:
        report_idx = splits["threshold_report"]
    labels = y.iloc[report_idx].to_numpy()
    scores = bundle.scores(x.iloc[report_idx])
    published = json.loads((REPORTS / "development.json").read_text(encoding="utf-8"))
    if published["status"] != "complete" or published["development_rows"] != len(labels):
        raise ValueError("Published development report is incomplete or has a different row count")
    for row in published["comparison"]:
        name = row["model"]
        if name in scores:
            values = scores[name]
            threshold = bundle.metadata["models"][name]["threshold"]
            expected = confusion(labels, values, threshold)
            expected_ap = average_precision_score(labels, values)
            if not np.isclose(row["average_precision"], expected_ap, atol=1e-6):
                raise ValueError(f"Average precision changed: {name}")
            if row["cost_at_0_5"] != confusion(labels, values, 0.5)["cost"]:
                raise ValueError(f"Default-threshold cost changed: {name}")
        else:
            values = np.full(len(labels), name == "flag_every_record", dtype=float)
            expected = confusion(labels, values, 0.5)
        for key, value in expected.items():
            if not np.isclose(row[key], value, atol=1e-6):
                raise ValueError(f"Development metric changed: {name}.{key}")
    print("PASS: frozen models reproduce every development row, cost, and average precision")
    print((REPORTS / "development.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
