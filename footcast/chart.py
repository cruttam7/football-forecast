"""Calibration chart. matplotlib is optional and only needed here."""

from __future__ import annotations

from pathlib import Path

from . import metrics
from .backtest import Forecasts


def calibration_chart(result: Forecasts, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rows = metrics.calibration(result.probs["dixon-coles"], result.outcomes)
    fig, ax = plt.subplots(figsize=(6.4, 5.6), layout="constrained")
    ax.plot([0, 1], [0, 1], color="#9aa3ad", linewidth=1.2, linestyle=(0, (4, 4)))
    ax.plot(
        [f for f, _, _ in rows],
        [h for _, h, _ in rows],
        color="#1f6f54",
        linewidth=2,
        marker="o",
        markersize=7,
    )
    for forecast, happened, count in rows:
        ax.annotate(
            f"{count:,}",
            (forecast, happened),
            textcoords="offset points",
            xytext=(8, -12),
            fontsize=8,
            color="#4b5563",
        )
    ax.set(
        xlim=(0, 1.03),
        ylim=(0, 1.03),
        xlabel="What the model said",
        ylabel="How often it happened",
    )
    ticks = [0, 0.25, 0.5, 0.75, 1]
    ax.set_xticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.set_title(
        f"Forecast against reality, {len(result.matches):,} unseen matches\n",
        loc="left",
        fontsize=12,
        fontweight="bold",
    )
    ax.text(
        0,
        1.015,
        "Dashed line: a perfect forecast. Labels: number of forecasts in each group",
        transform=ax.transAxes,
        fontsize=9,
        color="#4b5563",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e7eaee", linewidth=0.8)
    ax.set_axisbelow(True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
