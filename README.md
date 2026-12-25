# football-forecast

[![CI](https://github.com/cruttam7/football-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/cruttam7/football-forecast/actions/workflows/ci.yml)

Forecasts Premier League matches, then checks itself against 2,633 real games it had not seen.

![Calibration chart: the model's forecasts sit close to the line of a perfect forecast](docs/calibration.png)

When the model says 25%, it happens about 25% of the time. That is what a useful forecast looks like, and it is
harder than picking winners.

- A Dixon-Coles goal model written from the paper, with its own exact gradient
- An Elo rating system as a rival, because a model needs something to beat
- 16 seasons of results, bundled, so it runs offline
- Season simulator for title, top-four and relegation odds

## Try it

Needs Python 3.11 or newer.

```bash
git clone https://github.com/cruttam7/football-forecast && cd football-forecast
pip install -e .

footcast predict Arsenal "Man City"
footcast simulate            # play the rest of the season 10,000 times
footcast backtest            # repeat the results below
```

```text
Arsenal v Man City
  expected goals  1.42 - 1.15
  Arsenal 44%   draw 24%   Man City 32%
  likeliest scores
    1-0  11.8%
    1-1  11.5%
    0-1  9.8%
    2-1  8.9%
    2-0  7.7%
```

The bundled results run to 20 September 2026, so forecasts start from there. To update, clone
[openfootball/football.json](https://github.com/openfootball/football.json) and run `footcast import path/to/football.json`.

## Results

Seasons 2019-20 to 2025-26. Every forecast used only matches played before that day.

| Model | Log loss | RPS | Picked the result | Calibration error |
| --- | ---: | ---: | ---: | ---: |
| always the average | 1.0671 | 0.2347 | 43.9% | 0.013 |
| elo | 0.9805 | 0.2039 | 53.6% | 0.015 |
| dixon-coles | 0.9793 | 0.2037 | 53.2% | 0.006 |
| blend | 0.9764 | 0.2028 | 53.8% | 0.006 |

Lower is better, except for "picked the result". RPS is the ranked probability score, the usual measure for football.

**What this shows**

- The goal model clearly beats always guessing the average (log loss lower by 0.088, 95% interval 0.072 to 0.103).
- **It does not clearly beat Elo.** The gap is 0.001 and the interval crosses zero, so I can't claim a winner.
  What the goal model adds is scorelines, which Elo cannot give.
- Averaging the two has the best score, but that lead over the goal model isn't certain either.
- About 53% of results picked sounds low. Football is like that: about one game in four is a draw.

## How it stays honest

- **No peeking.** A test replaces every result from 2020 onwards with a fake 9-0 and checks that forecasts up to
  then do not move at all.
- **Settings chosen on old seasons.** `footcast tune` uses 2013-14 to 2018-19 only. The results table starts after that.
- **Uncertainty on every comparison,** by resampling matches 5,000 times.
- **The maths is tested.** The gradient is compared with a numerical one, and the model must recover known
  team strengths from made-up matches.

## How the model works

Each team has an attack and a defence rating. Expected goals come from the two teams' ratings plus a home
advantage, and goals follow a Poisson distribution. Three things improve on that:

1. **Low scores.** Plain Poisson gets 0-0, 1-0, 0-1 and 1-1 slightly wrong. Dixon and Coles' correction fixes them.
2. **Recent form.** A match counts half as much after a year.
3. **Promoted teams.** They start below average, and ratings are held back until there are enough matches.

| File | Job |
| --- | --- |
| [`dixon_coles.py`](footcast/dixon_coles.py) | Goal model, loss and gradient |
| [`elo.py`](footcast/elo.py) | Elo ratings turned into three probabilities |
| [`backtest.py`](footcast/backtest.py) | Day-by-day testing |
| [`metrics.py`](footcast/metrics.py) | Scores, calibration, confidence intervals |
| [`simulate.py`](footcast/simulate.py) | Season simulator |

## Limits

- It knows results only: nothing about injuries, transfers, line-ups or a new manager.
- The simulator treats today's ratings as exact, so its odds are more confident than they should be, most of all early in a season.
- The source has no scores for 27 games of 2025-26, so those are left out.
- It has not been compared with bookmakers' odds, and it is not betting advice.

## Development

```bash
pip install -e ".[dev]"
pytest && ruff check . && mypy
```

## Sources

- Results: [openfootball/football.json](https://github.com/openfootball/football.json), public domain (CC0)
- Method: M. Dixon and S. Coles, "Modelling Association Football Scores and Inefficiencies in the Football Betting Market", 1997

## About

A project by [Uttam Dhakal](https://github.com/cruttam7). The code was written with Claude, an AI assistant.

[MIT licence](LICENSE)
