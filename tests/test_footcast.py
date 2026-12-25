from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest
from scipy.optimize import check_grad

from footcast import backtest, data, dixon_coles, metrics, simulate
from footcast.cli import main
from footcast.data import Match


@pytest.fixture(scope="module")
def matches() -> list[Match]:
    return data.load()


@pytest.fixture(scope="module")
def model(matches: list[Match]) -> dixon_coles.Model:
    return dixon_coles.fit(matches, date(2024, 8, 1))


# ---------- data ----------


def test_every_season_is_a_full_double_round_robin(matches: list[Match]) -> None:
    for season in {m.season for m in matches}:
        pairs = [(m.home, m.away) for m in matches if m.season == season]
        assert len(pairs) == len(set(pairs)) == 380
        assert len({h for h, _ in pairs}) == 20


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Manchester United FC", "Man United"),
        ("AFC Bournemouth", "Bournemouth"),
        ("Sunderland AFC", "Sunderland"),
        ("Brighton & Hove Albion FC", "Brighton"),
    ],
)
def test_club_names_are_unified(raw: str, clean: str) -> None:
    assert data.clean_name(raw) == clean


def test_unplayed_match_has_no_outcome() -> None:
    with pytest.raises(ValueError, match="not been played"):
        _ = Match("2026-27", date(2027, 1, 1), "A", "B").outcome


# ---------- goal model ----------


def test_gradient_matches_numerical_gradient() -> None:
    rng = np.random.default_rng(1)
    n, games = 5, 200
    home = rng.integers(0, n, games)
    away = (home + rng.integers(1, n, games)) % n
    args = (
        home,
        away,
        rng.poisson(1.5, games).astype(float),
        rng.poisson(1.2, games).astype(float),
        rng.random(games),
        np.full(n, -0.1),
        3.0,
    )
    params = np.concatenate([rng.normal(0, 0.2, 2 * n), [0.1, 0.25, -0.06]])
    error = check_grad(
        lambda p: dixon_coles.negative_log_likelihood(p, *args)[0],
        lambda p: dixon_coles.negative_log_likelihood(p, *args)[1],
        params,
    )
    assert error < 1e-3


def test_recovers_known_ratings_from_simulated_matches() -> None:
    rng = np.random.default_rng(7)
    attack = {"A": 0.4, "B": 0.1, "C": -0.1, "D": -0.4}
    games = []
    for i in range(4000):
        h, a = rng.choice(list(attack), 2, replace=False)
        lam = np.exp(0.1 + 0.3 + attack[h])
        mu = np.exp(0.1 + attack[a])
        games.append(
            Match(
                "s",
                date(2020, 1, 1) + timedelta(days=i % 300),
                str(h),
                str(a),
                int(rng.poisson(lam)),
                int(rng.poisson(mu)),
            )
        )
    cfg = dixon_coles.Settings(half_life_days=1e9, shrinkage=0.01)
    fitted = dixon_coles.fit(games, date(2021, 1, 1), cfg)
    assert fitted.home_advantage == pytest.approx(0.3, abs=0.05)
    assert fitted.rho == pytest.approx(0.0, abs=0.05)
    gap = fitted.attack[fitted.teams["A"]] - fitted.attack[fitted.teams["D"]]
    assert gap == pytest.approx(0.8, abs=0.08)


def test_probabilities_are_valid(model: dixon_coles.Model) -> None:
    matrix = model.score_matrix("Arsenal", "Chelsea")
    assert matrix.min() >= 0
    assert matrix.sum() == pytest.approx(1)
    assert model.predict("Arsenal", "Chelsea").sum() == pytest.approx(1)


def test_playing_at_home_helps(model: dixon_coles.Model) -> None:
    assert model.predict("Everton", "Fulham")[0] > model.predict("Fulham", "Everton")[2]


def test_unknown_team_is_rated_below_average(model: dixon_coles.Model) -> None:
    assert model.predict("Newly Promoted", "Liverpool")[0] < 0.25


# ---------- no peeking ----------


def test_future_results_cannot_change_a_forecast(matches: list[Match]) -> None:
    """Scramble everything after a date. Forecasts up to that date must not move."""
    cutoff = date(2020, 1, 1)
    scrambled = [
        m if m.day < cutoff or not m.played else Match(m.season, m.day, m.home, m.away, 9, 0)
        for m in matches
    ]
    real = backtest.run(matches, ["2019-20"])
    fake = backtest.run(scrambled, ["2019-20"])
    before = [i for i, m in enumerate(real.matches) if m.day <= cutoff]
    assert len(before) > 150
    for name in real.probs:
        np.testing.assert_array_equal(real.probs[name][before], fake.probs[name][before])


# ---------- metrics ----------


def test_rps_prefers_a_near_miss() -> None:
    said_home = np.array([[1.0, 0.0, 0.0]])
    draw, away = np.array([1]), np.array([2])
    assert metrics.rps(said_home, draw)[0] == pytest.approx(0.5)
    assert metrics.rps(said_home, away)[0] == pytest.approx(1.0)


def test_perfect_forecast_scores_zero() -> None:
    probs, outcomes = np.eye(3), np.arange(3)
    assert metrics.log_loss(probs, outcomes).sum() == pytest.approx(0)
    assert metrics.rps(probs, outcomes).sum() == 0
    assert metrics.calibration_error(probs, outcomes) == 0


def test_model_beats_base_rates_on_unseen_seasons(matches: list[Match]) -> None:
    result = backtest.run(matches, ["2022-23", "2023-24"])
    loss = {k: metrics.log_loss(p, result.outcomes) for k, p in result.probs.items()}
    _, _, high = metrics.paired_bootstrap(loss["dixon-coles"], loss["base rates"])
    assert high < 0


# ---------- season simulation ----------


def test_finished_season_gives_the_real_table(
    matches: list[Match], model: dixon_coles.Model
) -> None:
    rows = simulate.season(matches, "2023-24", model, runs=50)
    champion = max(rows, key=lambda r: r.title)
    assert (champion.team, champion.title, champion.points_now) == ("Man City", 1.0, 91)
    assert {r.team for r in rows if r.relegated == 1} == {"Luton", "Burnley", "Sheffield United"}


def test_odds_add_up(matches: list[Match], model: dixon_coles.Model) -> None:
    rows = simulate.season(matches, "2026-27", model, runs=500)
    assert sum(r.title for r in rows) == pytest.approx(1)
    assert sum(r.top_four for r in rows) == pytest.approx(4)
    assert sum(r.relegated for r in rows) == pytest.approx(3)


def test_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["predict", "Arsenal", "Everton"]) == 0
    assert "expected goals" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["predict", "Arsenal", "Real Madrid"])
