"""Play out the rest of a season many times to get title and relegation odds."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .data import Match
from .dixon_coles import MAX_GOALS, Model


@dataclass(frozen=True, slots=True)
class Row:
    team: str
    points_now: int
    expected_points: float
    title: float
    top_four: float
    relegated: float


def season(
    matches: Sequence[Match], name: str, model: Model, runs: int = 10_000, seed: int = 0
) -> list[Row]:
    fixtures = [m for m in matches if m.season == name]
    if not fixtures:
        raise ValueError(f"no fixtures for {name}")
    teams = sorted({m.home for m in fixtures} | {m.away for m in fixtures})
    index = {t: i for i, t in enumerate(teams)}
    rng = np.random.default_rng(seed)

    points = np.zeros((runs, len(teams)), dtype=np.int64)
    goal_diff = np.zeros_like(points)
    scored = np.zeros_like(points)
    now = np.zeros(len(teams), dtype=np.int64)

    for m in fixtures:
        h, a = index[m.home], index[m.away]
        if m.home_goals is not None and m.away_goals is not None:
            hg = np.full(runs, m.home_goals)
            ag = np.full(runs, m.away_goals)
            now[h] += (3, 1, 0)[m.outcome]
            now[a] += (0, 1, 3)[m.outcome]
        else:
            flat = model.score_matrix(m.home, m.away).ravel()
            draws = rng.choice(len(flat), size=runs, p=flat)
            hg, ag = np.divmod(draws, MAX_GOALS + 1)
        points[:, h] += 3 * (hg > ag) + (hg == ag)
        points[:, a] += 3 * (ag > hg) + (hg == ag)
        goal_diff[:, h] += hg - ag
        goal_diff[:, a] += ag - hg
        scored[:, h] += hg
        scored[:, a] += ag

    # Table order: points, goal difference, goals scored, then a coin toss.
    toss = rng.random(points.shape)
    order = np.lexsort((toss, scored, goal_diff, points), axis=1)[:, ::-1]
    position = np.empty_like(order)
    np.put_along_axis(position, order, np.arange(len(teams))[None, :], axis=1)

    rows = [
        Row(
            team=t,
            points_now=int(now[i]),
            expected_points=float(points[:, i].mean()),
            title=float((position[:, i] == 0).mean()),
            top_four=float((position[:, i] < 4).mean()),
            relegated=float((position[:, i] >= len(teams) - 3).mean()),
        )
        for i, t in enumerate(teams)
    ]
    return sorted(rows, key=lambda r: -r.expected_points)
