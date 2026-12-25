"""Walk-forward backtest: every forecast uses only matches from before that day."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta

import numpy as np

from . import dixon_coles, metrics
from .data import Match
from .elo import Elo

REFIT_EVERY = timedelta(days=7)


@dataclass(frozen=True)
class Forecasts:
    matches: list[Match]
    outcomes: metrics.Ints
    probs: dict[str, metrics.Array]


def run(
    matches: Sequence[Match],
    seasons: Sequence[str],
    settings: dixon_coles.Settings | None = None,
) -> Forecasts:
    wanted = set(seasons)
    played = sorted((m for m in matches if m.played), key=lambda m: (m.day, m.home))
    elo = Elo()
    counts = np.zeros(3)
    model: dixon_coles.Model | None = None
    fitted_on = None
    targets: list[Match] = []
    rows: dict[str, list[metrics.Array]] = {"base rates": [], "elo": [], "dixon-coles": []}

    i = 0
    while i < len(played):
        # Take a whole day at once, so no match sees another from the same day.
        day = played[i].day
        today = []
        while i < len(played) and played[i].day == day:
            today.append(played[i])
            i += 1

        if today[0].season in wanted:
            if model is None or fitted_on is None or day - fitted_on >= REFIT_EVERY:
                model = dixon_coles.fit(played, day, settings)
                fitted_on = day
            for m in today:
                targets.append(m)
                rows["base rates"].append(counts / counts.sum())
                rows["elo"].append(elo.predict(m.home, m.away))
                rows["dixon-coles"].append(model.predict(m.home, m.away))

        for m in today:
            elo.update(m)
            counts[m.outcome] += 1

    if not targets:
        raise ValueError(f"no played matches in {sorted(wanted)}")
    probs = {name: np.array(values) for name, values in rows.items()}
    probs["blend"] = (probs["elo"] + probs["dixon-coles"]) / 2
    return Forecasts(targets, np.array([m.outcome for m in targets]), probs)


@dataclass(frozen=True, slots=True)
class Score:
    name: str
    log_loss: float
    rps: float
    accuracy: float
    calibration_error: float


def summarise(result: Forecasts) -> list[Score]:
    return [
        Score(
            name,
            float(metrics.log_loss(p, result.outcomes).mean()),
            float(metrics.rps(p, result.outcomes).mean()),
            metrics.accuracy(p, result.outcomes),
            metrics.calibration_error(p, result.outcomes),
        )
        for name, p in result.probs.items()
    ]
