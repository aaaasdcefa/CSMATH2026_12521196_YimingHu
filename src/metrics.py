from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score


def monotone_non_decreasing(values: list[float], atol: float = 1e-7) -> bool:
    if len(values) < 2:
        return True
    diffs = np.diff(np.asarray(values, dtype=float))
    return bool(np.all(diffs >= -atol))


def ari_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true >= 0
    if not np.any(mask):
        return float("nan")
    return float(adjusted_rand_score(y_true[mask], y_pred[mask]))


def result_row(name: str, model, X: np.ndarray, y_true: np.ndarray | None = None) -> dict:
    result = model.result_
    if result is None:
        raise RuntimeError("model must be fitted")
    y_pred = model.predict(X)
    row = {
        "experiment": name,
        "n_components": model.n_components,
        "init": model.init,
        "seed": model.random_state,
        "final_log_likelihood": result.log_likelihoods[-1],
        "n_iter": result.n_iter,
        "converged": result.converged,
        "monotone": monotone_non_decreasing(result.log_likelihoods),
    }
    if y_true is not None:
        row["ari"] = ari_score(y_true, y_pred)
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("rows must not be empty")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
