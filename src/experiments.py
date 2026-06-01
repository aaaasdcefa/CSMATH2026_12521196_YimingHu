from __future__ import annotations

from pathlib import Path

from . import data
from .em_gmm import EMGMM
from .metrics import result_row, write_csv
from .plots import (
    plot_gmm_fit,
    plot_initialization_boxplot,
    plot_likelihood_curve,
    plot_side_by_side,
)


def _paths(output_dir: Path) -> tuple[Path, Path]:
    figures = output_dir / "figures"
    tables = output_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    return figures, tables


def run_well_separated(output_dir: Path) -> list[dict]:
    figures, tables = _paths(output_dir)
    X, y = data.well_separated(seed=10)
    model = EMGMM(n_components=3, init="kmeans", random_state=10, reg_covar=1e-5)
    model.fit(X)
    assert model.result_ is not None

    plot_gmm_fit(
        X,
        y,
        model,
        figures / "e1_well_separated_fit.pdf",
        "E1: well-separated GMM fit",
    )
    plot_likelihood_curve(
        model.result_.log_likelihoods,
        figures / "e1_likelihood_curve.pdf",
        "E1: likelihood monotonicity",
    )
    rows = [result_row("E1_well_separated", model, X, y)]
    write_csv(tables / "e1_summary.csv", rows)
    return rows


def run_initialization_sensitivity(output_dir: Path) -> list[dict]:
    figures, tables = _paths(output_dir)
    X, y = data.initialization_sensitive(seed=20)
    rows: list[dict] = []
    for seed in range(30):
        model = EMGMM(
            n_components=3,
            init="random",
            random_state=100 + seed,
            max_iter=250,
            reg_covar=1e-5,
        )
        model.fit(X)
        rows.append(result_row("E2_initialization", model, X, y))

    plot_initialization_boxplot(rows, figures / "e2_initialization_boxplot.pdf")
    write_csv(tables / "e2_initialization_summary.csv", rows)
    return rows


def run_anisotropic_overlap(output_dir: Path) -> list[dict]:
    figures, tables = _paths(output_dir)
    X_easy, y_easy = data.well_separated(seed=31)
    X_hard, y_hard = data.anisotropic_overlap(seed=32)
    easy_model = EMGMM(n_components=3, init="kmeans", random_state=31, reg_covar=1e-5)
    hard_model = EMGMM(n_components=3, init="kmeans", random_state=32, reg_covar=1e-5)
    easy_model.fit(X_easy)
    hard_model.fit(X_hard)
    rows = [
        result_row("E3_well_separated_geometry", easy_model, X_easy, y_easy),
        result_row("E3_anisotropic_overlap", hard_model, X_hard, y_hard),
    ]

    plot_side_by_side(
        [
            (X_easy, y_easy, easy_model, "well-separated"),
            (X_hard, y_hard, hard_model, "anisotropic + overlap"),
        ],
        figures / "e3_anisotropic_overlap.pdf",
        "E3: covariance geometry changes recovery",
    )
    write_csv(tables / "e3_geometry_summary.csv", rows)
    return rows


def run_wrong_k(output_dir: Path) -> list[dict]:
    figures, tables = _paths(output_dir)
    X, y = data.misspecified(seed=40)
    models = []
    rows: list[dict] = []
    for k in [2, 3, 4]:
        model = EMGMM(n_components=k, init="kmeans", random_state=40 + k, reg_covar=1e-5)
        model.fit(X)
        models.append((k, model))
        rows.append(result_row(f"E4_wrong_k_K{k}", model, X, y))

    plot_side_by_side(
        [(X, y, model, f"fit K={k}") for k, model in models],
        figures / "e4_wrong_k_fit.pdf",
        "E4: model order and misspecification",
    )
    write_csv(tables / "e4_wrong_k_summary.csv", rows)
    return rows


def run_overspecified(output_dir: Path) -> list[dict]:
    figures, tables = _paths(output_dir)
    X, y = data.overspecified(seed=50)
    models = []
    rows: list[dict] = []
    for k in [2, 3, 5]:
        model = EMGMM(n_components=k, init="kmeans", random_state=50 + k, reg_covar=1e-5)
        model.fit(X)
        models.append((k, model))
        rows.append(result_row(f"E5_overspecified_K{k}", model, X, y))

    plot_side_by_side(
        [(X, y, model, f"fit K={k}") for k, model in models],
        figures / "e5_overspecified_fit.pdf",
        "E5: over-specified components",
    )
    write_csv(tables / "e5_overspecified_summary.csv", rows)
    return rows


def run_all(output_dir: Path) -> dict[str, list[dict]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "E1": run_well_separated(output_dir),
        "E2": run_initialization_sensitivity(output_dir),
        "E3": run_anisotropic_overlap(output_dir),
        "E4": run_wrong_k(output_dir),
        "E5": run_overspecified(output_dir),
    }
