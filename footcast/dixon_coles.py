"""A time-weighted Dixon-Coles goal model.

Each team has an attack and a defence rating. Expected goals are

    home = exp(base + home_advantage + attack[home] - defence[away])
    away = exp(base + attack[away] - defence[home])

Goals are Poisson, with Dixon and Coles' (1997) correction ``rho`` for the four
low scores (0-0, 1-0, 0-1, 1-1) that plain Poisson gets wrong. Old matches count
less, and ratings are pulled towards a prior so teams with few matches do not
get wild numbers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from .data import Match

Array = NDArray[np.float64]
MAX_GOALS = 12


@dataclass(frozen=True, slots=True)
class Settings:
    half_life_days: float = 365.0
    """After this long, a match counts half as much."""
    shrinkage: float = 4.0
    """How strongly ratings are pulled to the prior. Higher = more cautious."""
    newcomer_penalty: float = 0.25
    """Prior attack and defence for a team outside the training data is minus this."""
    window_days: int = 5 * 365


@dataclass(frozen=True)
class Model:
    teams: dict[str, int]
    attack: Array
    defence: Array
    base: float
    home_advantage: float
    rho: float
    newcomer_penalty: float

    def _rating(self, team: str) -> tuple[float, float]:
        i = self.teams.get(team)
        if i is None:
            return -self.newcomer_penalty, -self.newcomer_penalty
        return float(self.attack[i]), float(self.defence[i])

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        home_attack, home_defence = self._rating(home)
        away_attack, away_defence = self._rating(away)
        return (
            float(np.exp(self.base + self.home_advantage + home_attack - away_defence)),
            float(np.exp(self.base + away_attack - home_defence)),
        )

    def score_matrix(self, home: str, away: str) -> Array:
        """``matrix[i, j]`` is the probability of the score i-j."""
        lam, mu = self.expected_goals(home, away)
        goals = np.arange(MAX_GOALS + 1)
        log_factorial = np.concatenate([[0.0], np.cumsum(np.log(goals[1:]))])
        home_p = np.exp(goals * np.log(lam) - lam - log_factorial)
        away_p = np.exp(goals * np.log(mu) - mu - log_factorial)
        matrix = np.outer(home_p, away_p)
        matrix[0, 0] *= 1 - lam * mu * self.rho
        matrix[0, 1] *= 1 + lam * self.rho
        matrix[1, 0] *= 1 + mu * self.rho
        matrix[1, 1] *= 1 - self.rho
        return np.asarray(matrix / matrix.sum())

    def predict(self, home: str, away: str) -> Array:
        """Probabilities of [home win, draw, away win]."""
        matrix = self.score_matrix(home, away)
        return np.array([np.tril(matrix, -1).sum(), np.trace(matrix), np.triu(matrix, 1).sum()])


def negative_log_likelihood(
    params: Array,
    home: NDArray[np.int64],
    away: NDArray[np.int64],
    x: Array,
    y: Array,
    weight: Array,
    prior: Array,
    shrinkage: float,
) -> tuple[float, Array]:
    """Penalised loss and its exact gradient.

    Layout of ``params``: attack[n], defence[n], base, home advantage, rho.
    """
    n = len(prior)
    attack, defence = params[:n], params[n : 2 * n]
    base, advantage, rho = params[2 * n :]

    log_lam = base + advantage + attack[home] - defence[away]
    log_mu = base + attack[away] - defence[home]
    lam, mu = np.exp(log_lam), np.exp(log_mu)

    # Low-score correction tau, and its derivatives.
    tau = np.ones_like(lam)
    d_lam, d_mu, d_rho = np.zeros_like(lam), np.zeros_like(lam), np.zeros_like(lam)
    nil_nil = (x == 0) & (y == 0)
    nil_one = (x == 0) & (y == 1)
    one_nil = (x == 1) & (y == 0)
    one_one = (x == 1) & (y == 1)
    tau[nil_nil] = 1 - lam[nil_nil] * mu[nil_nil] * rho
    tau[nil_one] = 1 + lam[nil_one] * rho
    tau[one_nil] = 1 + mu[one_nil] * rho
    tau[one_one] = 1 - rho
    d_lam[nil_nil] = -mu[nil_nil] * rho
    d_mu[nil_nil] = -lam[nil_nil] * rho
    d_rho[nil_nil] = -lam[nil_nil] * mu[nil_nil]
    d_lam[nil_one] = rho
    d_rho[nil_one] = lam[nil_one]
    d_mu[one_nil] = rho
    d_rho[one_nil] = mu[one_nil]
    d_rho[one_one] = -1.0
    tau = np.maximum(tau, 1e-10)

    log_likelihood = np.sum(weight * (np.log(tau) + x * log_lam - lam + y * log_mu - mu))
    penalty = 0.5 * shrinkage * np.sum((attack - prior) ** 2 + (defence - prior) ** 2)

    # Chain rule through log(lam) and log(mu).
    g_lam = weight * (x - lam + lam * d_lam / tau)
    g_mu = weight * (y - mu + mu * d_mu / tau)
    grad_attack = np.bincount(home, g_lam, n) + np.bincount(away, g_mu, n)
    grad_defence = -np.bincount(away, g_lam, n) - np.bincount(home, g_mu, n)
    gradient = np.concatenate(
        [
            grad_attack - shrinkage * (attack - prior),
            grad_defence - shrinkage * (defence - prior),
            [g_lam.sum() + g_mu.sum(), g_lam.sum(), np.sum(weight * d_rho / tau)],
        ]
    )
    return float(penalty - log_likelihood), -gradient


def fit(matches: Sequence[Match], as_of: date, settings: Settings | None = None) -> Model:
    """Fit using only matches played strictly before ``as_of``."""
    cfg = settings or Settings()
    past = [m for m in matches if m.played and 0 < (as_of - m.day).days <= cfg.window_days]
    if not past:
        raise ValueError(f"no played matches before {as_of}")

    names = sorted({m.home for m in past} | {m.away for m in past})
    teams = {name: i for i, name in enumerate(names)}
    n = len(names)
    home = np.array([teams[m.home] for m in past])
    away = np.array([teams[m.away] for m in past])
    x = np.array([m.home_goals for m in past], dtype=np.float64)
    y = np.array([m.away_goals for m in past], dtype=np.float64)
    age = np.array([(as_of - m.day).days for m in past], dtype=np.float64)
    weight = 0.5 ** (age / cfg.half_life_days)

    # A team first seen after the training window opened was promoted into it.
    first_season = min(m.season for m in past)
    established = {m.home for m in past if m.season == first_season}
    prior = np.array([0.0 if t in established else -cfg.newcomer_penalty for t in names])

    start = np.concatenate([prior, prior, [0.1, 0.25, -0.05]])
    bounds = [(-3.0, 3.0)] * (2 * n) + [(-2.0, 2.0), (-1.0, 1.0), (-0.2, 0.2)]
    result = minimize(
        negative_log_likelihood,
        start,
        args=(home, away, x, y, weight, prior, cfg.shrinkage),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
    )
    if not np.isfinite(result.fun):
        raise RuntimeError(f"model did not converge: {result.message}")
    p = result.x
    return Model(
        teams=teams,
        attack=p[:n],
        defence=p[n : 2 * n],
        base=float(p[2 * n]),
        home_advantage=float(p[2 * n + 1]),
        rho=float(p[2 * n + 2]),
        newcomer_penalty=cfg.newcomer_penalty,
    )
