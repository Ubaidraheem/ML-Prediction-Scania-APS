"""Milestone 1: train only on the official APS training CSV."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "aps_failure_training_set.csv"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
SEED = 42


def load_training_csv(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    if not path.is_file():
        raise FileNotFoundError(f"Training CSV missing: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for header_line, line in enumerate(handle):
            if line.startswith("class,"):
                names = next(csv.reader([line]))
                break
        else:
            raise ValueError("No header beginning with 'class,' found")
    if names[0] != "class" or len(names) < 2 or len(names) != len(set(names)):
        raise ValueError("Invalid or duplicate feature names")
    frame = pd.read_csv(path, skiprows=header_line, na_values=["na"], low_memory=False)
    if list(frame.columns) != names or len(frame) != 60_000:
        raise ValueError(f"Unexpected schema or row count: {len(frame)} rows")
    if frame["class"].isna().any() or set(frame["class"]) != {"neg", "pos"}:
        raise ValueError("Expected only neg and pos labels")
    x = frame.drop(columns="class")
    for column in x:
        x[column] = pd.to_numeric(x[column], errors="raise")
    if np.isinf(x.to_numpy(dtype=np.float64)).any():
        raise ValueError("Infinite feature values are invalid")
    y = frame["class"].map({"neg": 0, "pos": 1}).astype(np.int8)
    return x, y


def confusion(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    flagged = scores >= threshold
    tp = int(np.sum(flagged & (y == 1)))
    fp = int(np.sum(flagged & (y == 0)))
    fn = int(np.sum(~flagged & (y == 1)))
    tn = int(np.sum(~flagged & (y == 0)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "cost": 10 * fp + 500 * fn,
            "flagged_pct": 100 * (tp + fp) / len(y)}


def best_threshold(y: np.ndarray, scores: np.ndarray) -> tuple[float, dict]:
    # Group equal scores, then sweep cumulative counts; include the no-flags policy.
    order = np.argsort(scores, kind="stable")
    sorted_scores, sorted_y = scores[order], y[order]
    candidates, starts = np.unique(sorted_scores, return_index=True)
    group_positives = np.add.reduceat(sorted_y, starts)
    group_size = np.diff(np.r_[starts, len(y)])
    tp = np.cumsum(group_positives[::-1])[::-1]
    fp = np.cumsum((group_size - group_positives)[::-1])[::-1]
    best = None
    for threshold, tp_count, fp_count in zip(candidates, tp, fp):
        fn_count = int(y.sum() - tp_count)
        result = {"tp": int(tp_count), "fp": int(fp_count), "fn": fn_count,
                  "tn": int(len(y) - y.sum() - fp_count),
                  "cost": int(10 * fp_count + 500 * fn_count),
                  "flagged_pct": 100 * int(tp_count + fp_count) / len(y)}
        key = (result["cost"], result["fn"], float(threshold))
        if best is None or key < best[0]:
            best = (key, float(threshold), result)
    threshold = float(np.nextafter(np.max(scores), np.inf))
    no_flags = confusion(y, scores, threshold)
    key = (no_flags["cost"], no_flags["fn"], threshold)
    if best is None or key < best[0]:
        best = (key, threshold, no_flags)
    assert best is not None
    return best[1], best[2]


def make_preprocessor(scale: bool) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def validate_reload(original: np.ndarray, reloaded: np.ndarray, name: str) -> None:
    np.testing.assert_allclose(original, reloaded, rtol=1e-5, atol=1e-6,
                               err_msg=f"{name} scores changed after reload")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classical-only", action="store_true",
                        help="Run two classical models when Keras/JAX is unavailable")
    args = parser.parse_args()
    if (ARTIFACTS / "frozen_manifest.json").exists():
        raise SystemExit("Model artifacts are frozen. Reproduce training in a fresh checkout "
                         "without a frozen_manifest.json.")
    if not args.classical_only:
        try:
            os.environ["KERAS_BACKEND"] = "jax"
            os.environ["JAX_PLATFORM_NAME"] = "cpu"
            import keras
        except ImportError as exc:
            raise SystemExit("Keras and JAX are required for the full Milestone 1 run. "
                             "Install requirements, "
                             "or use --classical-only for a partial comparison.") from exc
        random.seed(SEED)
        keras.utils.set_random_seed(SEED)
    else:
        keras = None

    assert confusion(np.array([1] * 2 + [0] * 10),
                     np.array([0] * 2 + [1] * 10), 0.5)["cost"] == 1100
    x, y = load_training_csv(DATA)
    fit_idx, report_idx = train_test_split(np.arange(len(y)), test_size=0.20,
                                           stratify=y, random_state=SEED)
    fit_idx, stop_idx = train_test_split(fit_idx, test_size=0.125,
                                        stratify=y.iloc[fit_idx], random_state=SEED)
    assert (len(fit_idx), len(stop_idx), len(report_idx)) == (42_000, 6_000, 12_000)
    assert not (set(fit_idx) & set(stop_idx) or set(fit_idx) & set(report_idx)
                or set(stop_idx) & set(report_idx))
    x_fit, x_stop, x_report = x.iloc[fit_idx], x.iloc[stop_idx], x.iloc[report_idx]
    y_fit, y_stop, y_report = y.iloc[fit_idx].to_numpy(), y.iloc[stop_idx].to_numpy(), y.iloc[report_idx].to_numpy()
    empty_fit = x_fit.columns[x_fit.notna().sum().eq(0)].tolist()
    ARTIFACTS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    np.savez_compressed(ARTIFACTS / "split_indices.npz", fit=fit_idx, early_stop=stop_idx,
                        threshold_report=report_idx)

    metadata = {"seed": SEED, "source": str(DATA.relative_to(ROOT)),
                "rows": len(y), "features": list(x.columns),
                "class_balance": {"neg": int((y == 0).sum()), "pos": int((y == 1).sum())},
                "split_rows": {"fit": len(fit_idx), "early_stop": len(stop_idx),
                               "threshold_report": len(report_idx)},
                "split_positives": {"fit": int(y_fit.sum()), "early_stop": int(y_stop.sum()),
                                    "threshold_report": int(y_report.sum())},
                "missing_cells": int(x.isna().sum().sum()),
                "missing_by_feature": {k: int(v) for k, v in x.isna().sum().items()},
                "all_missing_on_fit": empty_fit,
                "all_missing_rule": "SimpleImputer keeps these features and fills them with zero",
                "threshold_rule": "score >= threshold; minimize cost, then missed faults, then threshold",
                "models": {}}
    rows = []
    for name, estimator, scale in [
        ("logistic_regression", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED), True),
        ("gradient_boosted_trees", HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
             l2_regularization=10, class_weight="balanced", random_state=SEED,
             early_stopping=False), False),
    ]:
        model = Pipeline([("preprocess", make_preprocessor(scale)), ("model", estimator)])
        model.fit(x_fit, y_fit)
        scores = model.predict_proba(x_report)[:, 1]
        path = ARTIFACTS / f"{name}.joblib"
        joblib.dump(model, path)
        validate_reload(scores, joblib.load(path).predict_proba(x_report)[:, 1], name)
        threshold, chosen = best_threshold(y_report, scores)
        rows.append({"model": name, "threshold": threshold, **chosen,
                     "average_precision": float(average_precision_score(y_report, scores)),
                     "cost_at_0_5": confusion(y_report, scores, 0.5)["cost"]})
        metadata["models"][name] = {"artifact": path.name, "threshold": threshold,
                                     "class_weight": "balanced", "preprocessing": "median imputation" + (" and standard scaling" if scale else "")}

    if keras is not None:
        preprocess = make_preprocessor(True)
        fit_array = preprocess.fit_transform(x_fit).astype("float32")
        stop_array = preprocess.transform(x_stop).astype("float32")
        report_array = preprocess.transform(x_report).astype("float32")
        network = keras.Sequential([
            keras.layers.Input(shape=(fit_array.shape[1],)),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(1, activation="sigmoid"),
        ])
        network.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                        loss="binary_crossentropy")
        positive_weight = float(len(y_fit) / (2 * y_fit.sum()))
        negative_weight = float(len(y_fit) / (2 * (len(y_fit) - y_fit.sum())))
        history = network.fit(fit_array, y_fit, validation_data=(stop_array, y_stop),
                              epochs=100, batch_size=256, verbose=0,
                              class_weight={0: negative_weight, 1: positive_weight},
                              callbacks=[keras.callbacks.EarlyStopping(
                                  monitor="val_loss", patience=8, restore_best_weights=True)])
        scores = network.predict(report_array, verbose=0).ravel().astype("float64")
        network.save(ARTIFACTS / "keras_mlp.keras")
        joblib.dump(preprocess, ARTIFACTS / "keras_mlp_preprocess.joblib")
        loaded = keras.models.load_model(ARTIFACTS / "keras_mlp.keras")
        loaded_preprocess = joblib.load(ARTIFACTS / "keras_mlp_preprocess.joblib")
        validate_reload(scores, loaded.predict(loaded_preprocess.transform(x_report).astype("float32"),
                                              verbose=0).ravel(), "keras_mlp")
        threshold, chosen = best_threshold(y_report, scores)
        rows.append({"model": "keras_mlp", "threshold": threshold, **chosen,
                     "average_precision": float(average_precision_score(y_report, scores)),
                     "cost_at_0_5": confusion(y_report, scores, 0.5)["cost"]})
        metadata["models"]["keras_mlp"] = {
            "artifact": "keras_mlp.keras", "preprocessing_artifact": "keras_mlp_preprocess.joblib",
            "threshold": threshold, "class_weight": {"neg": negative_weight, "pos": positive_weight},
            "preprocessing": "median imputation and standard scaling",
            "epochs_run": len(history.history["loss"]),
            "best_validation_loss": float(min(history.history["val_loss"]))}

    for name, scores in [("flag_every_record", np.ones(len(y_report))),
                         ("flag_no_records", np.zeros(len(y_report)))]:
        rows.append({"model": name, "threshold": None,
                     **confusion(y_report, scores, 0.5),
                     "average_precision": None, "cost_at_0_5": None})
    ranked = sorted(rows[:3 if keras is not None else 2], key=lambda row: (row["cost"], row["fn"], row["model"]))
    metadata["intended_demo_model"] = ranked[0]["model"] if keras is not None else None
    metadata["complete"] = keras is not None
    (ARTIFACTS / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    report = {"status": "complete" if keras is not None else "partial: Keras MLP not run",
              "development_rows": len(y_report), "comparison": rows}
    (REPORTS / "development.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    columns = ["model", "threshold", "tp", "fp", "fn", "tn", "cost", "flagged_pct", "average_precision", "cost_at_0_5"]
    def render(value: object) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)
    table = "| " + " | ".join(columns) + " |\n"
    table += "| " + " | ".join(["---"] * len(columns)) + " |\n"
    table += "\n".join("| " + " | ".join(render(row[column]) for column in columns) + " |"
                       for row in rows)
    md = "# Development comparison\n\n" + ("**Partial:** Keras MLP was not run.\n\n" if keras is None else "")
    md += "The 20% reporting split also selected each threshold. Costs are challenge penalty units.\n\n"
    md += f"Seed: {SEED}. Rows: fit {len(fit_idx)}, early stopping {len(stop_idx)}, threshold/report {len(report_idx)}.\n\n"
    md += f"Class balance: {metadata['class_balance']}. Missing cells: {metadata['missing_cells']}. All-missing fit columns: {empty_fit}.\n\n"
    md += table + "\n\nThresholds minimize cost, then missed faults, then use the lowest threshold.\n"
    if keras is not None:
        md += f"\nIntended demo model: **{metadata['intended_demo_model']}**.\n"
    (REPORTS / "development.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
