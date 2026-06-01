from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def add_covariance_ellipse(
    ax,
    mean: np.ndarray,
    covariance: np.ndarray,
    color: str,
    n_std: float = 2.0,
    linewidth: float = 2.0,
) -> None:
    vals, vecs = np.linalg.eigh(covariance)
    vals = np.maximum(vals, 1e-12)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(vals)
    ellipse = Ellipse(
        xy=mean,
        width=width,
        height=height,
        angle=angle,
        edgecolor=color,
        facecolor="none",
        linewidth=linewidth,
    )
    ax.add_patch(ellipse)


def plot_gmm_fit(
    X: np.ndarray,
    labels: np.ndarray,
    model,
    path: Path,
    title: str,
) -> None:
    ensure_parent(path)
    pred = model.predict(X)
    colors = plt.cm.tab10(np.linspace(0, 1, max(model.n_components, 3)))
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.scatter(X[:, 0], X[:, 1], c=pred, s=14, cmap="tab10", alpha=0.72, linewidths=0)
    result = model.result_
    assert result is not None
    for k in range(model.n_components):
        add_covariance_ellipse(ax, result.means[k], result.covariances[k], colors[k])
        ax.scatter(
            result.means[k, 0],
            result.means[k, 1],
            marker="x",
            s=90,
            color=colors[k],
            linewidths=2.2,
        )
    ax.set_title(title)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_likelihood_curve(log_likelihoods: list[float], path: Path, title: str) -> None:
    ensure_parent(path)
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    ax.plot(np.arange(1, len(log_likelihoods) + 1), log_likelihoods, marker="o", ms=3)
    ax.set_title(title)
    ax.set_xlabel("EM iteration")
    ax.set_ylabel("Observed log-likelihood")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_initialization_boxplot(rows: list[dict], path: Path) -> None:
    ensure_parent(path)
    final_ll = [float(row["final_log_likelihood"]) for row in rows]
    ari = [float(row["ari"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))
    axes[0].boxplot(final_ll, vert=True)
    axes[0].set_title("Final likelihood")
    axes[0].set_xticks([1], ["random starts"])
    axes[0].grid(True, alpha=0.25)
    axes[1].boxplot(ari, vert=True)
    axes[1].set_title("ARI")
    axes[1].set_xticks([1], ["random starts"])
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_side_by_side(
    panels: list[tuple[np.ndarray, np.ndarray, object, str]],
    path: Path,
    title: str,
) -> None:
    ensure_parent(path)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 4.0))
    if len(panels) == 1:
        axes = [axes]
    for ax, (X, _labels, model, panel_title) in zip(axes, panels):
        pred = model.predict(X)
        ax.scatter(X[:, 0], X[:, 1], c=pred, s=12, cmap="tab10", alpha=0.72, linewidths=0)
        result = model.result_
        assert result is not None
        colors = plt.cm.tab10(np.linspace(0, 1, max(model.n_components, 3)))
        for k in range(model.n_components):
            add_covariance_ellipse(ax, result.means[k], result.covariances[k], colors[k])
            ax.scatter(
                result.means[k, 0],
                result.means[k, 1],
                marker="x",
                s=80,
                color=colors[k],
                linewidths=2.0,
            )
        ax.set_title(panel_title)
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
