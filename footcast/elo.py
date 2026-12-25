"""Elo ratings: a simple rival for the goal model.

Elo gives an expected score, not a draw chance, so the rating gap is turned into
three probabilities with an ordered-logit curve whose two numbers are learned
from earlier matches only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from .data import Match


@dataclass
class Elo:
    k: float = 20.0
    home_edge: float = 60.0
    season_carry: float = 0.8
    """How much of last season's gap from average is kept in August."""
    start: float = 1500.0
    newcomer: float = 1420.0
    ratings: dict[str, float] = field(default_factory=dict)
    history: list[tuple[float, int]] = field(default_factory=list)
    _season: str = ""
    _curve: tuple[float, float] = (0.006, 0.6)

    def gap(self, home: str, away: str) -> float:
        fallback = self.newcomer if self.ratings else self.start
        return self.ratings.get(home, fallback) - self.ratings.get(away, fallback) + self.home_edge

    def predict(self, home: str, away: str) -> NDArray[np.float64]:
        slope, cut = self._curve
        return np.asarray(_ordered_logit(np.array([self.gap(home, away)]), slope, cut)[0])

    def new_season(self, season: str) -> None:
        """Pull ratings towards average, then refit the probability curve."""
        self._season = season
        for team, rating in self.ratings.items():
            self.ratings[team] = self.start + self.season_carry * (rating - self.start)
        if len(self.history) >= 300:
            gaps = np.array([g for g, _ in self.history])
            outcomes = np.array([o for _, o in self.history])

            def loss(p: NDArray[np.float64]) -> float:
                probs = _ordered_logit(gaps, p[0] / 1000, math.exp(p[1]))
                return float(-np.log(probs[np.arange(len(gaps)), outcomes]).mean())

            best = minimize(loss, [6.0, -0.5], method="Nelder-Mead").x
            self._curve = (float(best[0]) / 1000, math.exp(float(best[1])))

    def update(self, match: Match) -> None:
        if match.home_goals is None or match.away_goals is None:
            raise ValueError("cannot learn from an unplayed match")
        if match.season != self._season:
            self.new_season(match.season)
        first_ever = len(self.history) < 380
        for team in (match.home, match.away):
            self.ratings.setdefault(team, self.start if first_ever else self.newcomer)
        gap = self.gap(match.home, match.away)
        self.history.append((gap, match.outcome))
        expected = 1 / (1 + 10 ** (-gap / 400))
        actual = (1.0, 0.5, 0.0)[match.outcome]
        margin = abs(match.home_goals - match.away_goals)
        change = self.k * math.log(margin + math.e) * (actual - expected)
        self.ratings[match.home] += change
        self.ratings[match.away] -= change


def _ordered_logit(gap: NDArray[np.float64], slope: float, cut: float) -> NDArray[np.float64]:
    home = 1 / (1 + np.exp(-(slope * gap - cut)))
    away = 1 / (1 + np.exp(slope * gap + cut))
    draw = np.clip(1 - home - away, 1e-9, 1)
    return np.stack([home, draw, away], axis=1)
