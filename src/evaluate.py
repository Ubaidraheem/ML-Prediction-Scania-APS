"""Evaluate frozen Milestone 1 artifacts on the official held-out test CSV."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .scoring import FrozenModels, budget_metrics, read_batch_csv
from .train import REPORTS, ROOT, confusion


TEST = ROOT / "data" / "aps_failure_test_set.csv"
SAMPLE = ROOT / "samples" / "historical_sample.csv"


def markdown_table(rows: list[dict], columns: list[str]) -> str:
    result = "| " + " | ".join(columns) + " |\n"
    result += "| " + " | ".join(["---"] * len(columns)) + " |\n"
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(column)
            cells.append("n/a" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value))
        result += "| " + " | ".join(cells) + " |\n"
    return result


def main() -> None:
    bundle = FrozenModels()  # Verifies hashes and frozen choice before TEST is read.
    if not TEST.is_file():
        raise FileNotFoundError(f"Official test CSV missing: {TEST}")
    x, labels = read_batch_csv(TEST, bundle.features)
    if labels is None or len(labels) != 16_000:
        raise ValueError("Expected 16,000 labeled official test records")
    scores = bundle.scores(x)
    rows = []
    for name, values in scores.items():
        threshold = bundle.metadata["models"][name]["threshold"]
        rows.append({"model": name, "threshold": threshold,
                     **confusion(labels, values, threshold),
                     "average_precision": float(average_precision_score(labels, values)),
                     "cost_at_0_5": confusion(labels, values, 0.5)["cost"]})
    for name, value in [("flag_every_record", 1), ("flag_no_records", 0)]:
        rows.append({"model": name, "threshold": None,
                     **confusion(labels, np.full(len(labels), value), 0.5),
                     "average_precision": None, "cost_at_0_5": None})
    budgets = [20, 100, 500, 1000]
    budget_rows = []
    for budget in budgets:
        for name in ["gradient_boosted_trees", "keras_mlp"]:
            budget_rows.append({"budget": budget, "model": name,
                                **budget_metrics(labels, scores[name], budget)})
    selected_scores = scores[bundle.selected]
    selected_threshold = bundle.metadata["models"][bundle.selected]["threshold"]
    false_alarm_indices = np.flatnonzero((selected_scores >= selected_threshold) & (labels == 0))
    false_alarm_indices = false_alarm_indices[np.argsort(-selected_scores[false_alarm_indices], kind="stable")[:3]]
    error_analysis = {
        "selected_model_missed_faults": int(np.sum((selected_scores < selected_threshold) & (labels == 1))),
        "high_scoring_false_alarms": [
            {"test_record_number": int(index + 1), "model_score": float(selected_scores[index])}
            for index in false_alarm_indices],
    }
    REPORTS.mkdir(exist_ok=True)
    prediction_rows = pd.DataFrame({"record_number": np.arange(1, len(labels) + 1),
                                    "actual_class": np.where(labels == 1, "pos", "neg")})
    for name, values in scores.items():
        prediction_rows[f"{name}_score"] = values
    prediction_rows.to_parquet(REPORTS / "heldout_predictions.parquet", index=False)
    result = {"status": "held-out evaluation of frozen models", "test_rows": len(labels),
              "test_positives": int(labels.sum()), "selected_on_development": bundle.selected,
              "development_seed": bundle.metadata["seed"],
              "development_split_rows": bundle.metadata["split_rows"],
              "comparison": rows, "budget_simulation": budget_rows,
              "error_analysis": error_analysis}
    (REPORTS / "heldout.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    text = "# Official held-out comparison\n\n"
    text += "Frozen Milestone 1 models and thresholds; no retraining or threshold selection on test data.\n\n"
    text += f"Rows: {len(labels)}; APS positives: {int(labels.sum())}. Model selected on development: **{bundle.selected}**.\n\n"
    text += f"Development split seed: {bundle.metadata['seed']}; rows: {bundle.metadata['split_rows']}.\n\n"
    text += markdown_table(rows, ["model", "threshold", "tp", "fp", "fn", "tn", "cost", "flagged_pct", "average_precision", "cost_at_0_5"])
    text += "\n## Historical inspection-budget simulation\n\n"
    text += "Each model ranks the same held-out records. The top K are inspected; ties keep input order. Costs are challenge penalty units.\n\n"
    text += markdown_table(budget_rows, ["budget", "model", "tp", "fp", "fn", "tn", "cost"])
    text += "\n## Error analysis\n\n"
    text += (f"The development-selected model missed {error_analysis['selected_model_missed_faults']} "
             "APS-associated failures at its frozen threshold. Three of its highest-scoring "
             "false alarms are listed below. The sensor names are anonymized, so these records "
             "do not identify a physical cause.\n\n")
    text += markdown_table(error_analysis["high_scoring_false_alarms"],
                           ["test_record_number", "model_score"])
    (REPORTS / "heldout.md").write_text(text, encoding="utf-8")
    # A deterministic, uncurated sample for reviewers. It is not used for evaluation.
    sample_idx = np.sort(np.random.default_rng(42).choice(len(labels), size=1000, replace=False))
    sample = x.iloc[sample_idx].copy()
    sample.insert(0, "class", np.where(labels[sample_idx] == 1, "pos", "neg"))
    SAMPLE.parent.mkdir(exist_ok=True)
    sample.to_csv(SAMPLE, index=False, na_rep="na")
    print(text)
    print(f"Sample: {SAMPLE.relative_to(ROOT)} ({int(labels[sample_idx].sum())} positives in 1,000 rows)")


if __name__ == "__main__":
    main()
