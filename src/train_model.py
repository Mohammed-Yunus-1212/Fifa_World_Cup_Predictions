from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from src.data_preprocessing import (
    PROJECT_ROOT,
    load_international_matches,
    load_rankings,
    load_world_cup_matches,
    save_processed,
)
from src.feature_engineering import FEATURE_COLUMNS, build_match_features, build_world_cup_history
from src.simple_model import WeightedFootballModel


MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "world_cup_model.pkl"
METRICS_PATH = PROJECT_ROOT / "data" / "processed" / "model_metrics.txt"


def _classification_report(y_true: pd.Series, y_pred: np.ndarray) -> str:
    lines = ["class, precision, recall, f1, support"]
    for label in WeightedFootballModel.classes_:
        true_positive = int(((y_true == label) & (y_pred == label)).sum())
        predicted = int((y_pred == label).sum())
        actual = int((y_true == label).sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        lines.append(f"{label}, {precision:.3f}, {recall:.3f}, {f1:.3f}, {actual}")
    return "\n".join(lines)


def _log_loss(y_true: pd.Series, probabilities: np.ndarray) -> float:
    class_index = {label: index for index, label in enumerate(WeightedFootballModel.classes_)}
    selected = [probabilities[row, class_index[label]] for row, label in enumerate(y_true)]
    selected = np.clip(selected, 1e-12, 1.0)
    return float(-np.mean(np.log(selected)))


def train() -> dict:
    matches = load_international_matches()
    rankings = load_rankings()
    world_cup_matches = load_world_cup_matches()
    world_cup_history = build_world_cup_history(world_cup_matches)
    dataset = build_match_features(matches, rankings, world_cup_history)

    dataset = dataset.dropna(subset=FEATURE_COLUMNS + ["result"])
    save_processed(dataset, "final_model_dataset.csv")
    save_processed(world_cup_history, "world_cup_history_features.csv")

    x = dataset[FEATURE_COLUMNS]
    y = dataset["result"]

    train_mask = pd.to_datetime(dataset["date"]).dt.year <= 2022
    if train_mask.nunique() < 2:
        split_at = int(len(dataset) * 0.8)
        x_train, x_test = x.iloc[:split_at], x.iloc[split_at:]
        y_train, y_test = y.iloc[:split_at], y.iloc[split_at:]
    else:
        x_train, x_test = x[train_mask], x[~train_mask]
        y_train, y_test = y[train_mask], y[~train_mask]

    model = WeightedFootballModel().fit(x_train, y_train)

    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)
    metrics = {
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "accuracy": float((predictions == y_test.to_numpy()).mean()),
        "log_loss": _log_loss(y_test.reset_index(drop=True), probabilities),
        "classes": list(model.classes_),
        "classification_report": _classification_report(y_test.reset_index(drop=True), predictions),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as file:
        pickle.dump(
        {
            "pipeline": model,
            "feature_columns": FEATURE_COLUMNS,
            "rankings": rankings,
            "world_cup_history": world_cup_history,
            "training_dataset": dataset,
        },
            file,
        )

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        "\n".join(
            [
                f"Train rows: {metrics['train_rows']}",
                f"Test rows: {metrics['test_rows']}",
                f"Accuracy: {metrics['accuracy']:.4f}",
                f"Log loss: {metrics['log_loss']:.4f}",
                "",
                metrics["classification_report"],
            ]
        ),
        encoding="utf-8",
    )
    return metrics


if __name__ == "__main__":
    result = train()
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Accuracy: {result['accuracy']:.4f}")
    print(f"Log loss: {result['log_loss']:.4f}")
