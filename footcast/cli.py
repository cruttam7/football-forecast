from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import timedelta
from itertools import product
from pathlib import Path

import numpy as np

from . import backtest, data, dixon_coles, metrics, simulate

TUNE = ["2013-14", "2014-15", "2015-16", "2016-17", "2017-18", "2018-19"]
TEST = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="footcast", description="Football match forecasting")
    parser.add_argument("--data", type=Path, default=data.DEFAULT_CSV)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("predict", help="forecast one match")
    p.add_argument("home")
    p.add_argument("away")

    p = commands.add_parser("backtest", help="score the models on past seasons")
    p.add_argument("--seasons", nargs="+", default=TEST)
    p.add_argument("--chart", type=Path, help="also save a calibration chart (needs matplotlib)")

    commands.add_parser("tune", help="grid search on the tuning seasons only")

    p = commands.add_parser("simulate", help="title and relegation odds")
    p.add_argument("--season", help="default: the latest in the data")
    p.add_argument("--runs", type=int, default=10_000)

    p = commands.add_parser("import", help="rebuild the CSV from an openfootball checkout")
    p.add_argument("root", type=Path)

    args = parser.parse_args(argv)
    if args.command == "import":
        rows = data.read_openfootball(args.root)
        if not rows:
            parser.error(f"no season files found under {args.root}")
        data.write_csv(rows, args.data)
        print(f"wrote {len(rows)} matches to {args.data}")
        return 0

    matches = data.load(args.data)
    if args.command == "predict":
        known = {m.home for m in matches}
        for team in (args.home, args.away):
            if team not in known:
                parser.error(f"unknown team {team!r}. Known: {', '.join(sorted(known))}")
        _predict(matches, args.home, args.away)
    elif args.command == "backtest":
        _backtest(matches, args.seasons, args.chart)
    elif args.command == "tune":
        _tune(matches)
    else:
        season = args.season or max(m.season for m in matches)
        _simulate(matches, season, args.runs)
    return 0


def _latest_model(matches: Sequence[data.Match]) -> dixon_coles.Model:
    last = max(m.day for m in matches if m.played)
    return dixon_coles.fit(matches, last + timedelta(days=1))


def _predict(matches: Sequence[data.Match], home: str, away: str) -> None:
    model = _latest_model(matches)
    lam, mu = model.expected_goals(home, away)
    win, draw, loss = model.predict(home, away)
    print(f"{home} v {away}")
    print(f"  expected goals  {lam:.2f} - {mu:.2f}")
    print(f"  {home} {win:.0%}   draw {draw:.0%}   {away} {loss:.0%}")
    scores = model.score_matrix(home, away)
    top = np.argsort(scores.ravel())[::-1][:5]
    print("  likeliest scores")
    for k in top:
        h, a = divmod(int(k), scores.shape[1])
        print(f"    {h}-{a}  {scores[h, a]:.1%}")


def _backtest(matches: Sequence[data.Match], seasons: Sequence[str], chart: Path | None) -> None:
    result = backtest.run(matches, seasons)
    print(f"{len(result.matches)} matches, {seasons[0]} to {seasons[-1]}\n")
    print(f"{'model':<12} {'log loss':>9} {'RPS':>7} {'accuracy':>9} {'calib. error':>13}")
    for s in backtest.summarise(result):
        print(
            f"{s.name:<12} {s.log_loss:>9.4f} {s.rps:>7.4f}"
            f" {s.accuracy:>9.1%} {s.calibration_error:>13.3f}"
        )
    losses = {k: metrics.log_loss(p, result.outcomes) for k, p in result.probs.items()}
    print("\nlog loss difference (95% interval; below zero = first is better)")
    for a, b in (("dixon-coles", "base rates"), ("dixon-coles", "elo"), ("blend", "dixon-coles")):
        mean, low, high = metrics.paired_bootstrap(losses[a], losses[b])
        print(f"  {a} vs {b}: {mean:+.4f}  [{low:+.4f}, {high:+.4f}]")
    if chart:
        from .chart import calibration_chart

        calibration_chart(result, chart)
        print(f"\nsaved {chart}")


def _tune(matches: Sequence[data.Match]) -> None:
    results = []
    for half_life, shrinkage, newcomer in product(
        (240, 365, 540), (2.0, 4.0, 8.0), (0.0, 0.15, 0.25)
    ):
        cfg = dixon_coles.Settings(half_life, shrinkage, newcomer)
        run = backtest.run(matches, TUNE, cfg)
        loss = float(metrics.log_loss(run.probs["dixon-coles"], run.outcomes).mean())
        results.append((loss, cfg))
        print(
            f"{loss:.5f}  half-life {half_life}  shrinkage {shrinkage}  newcomer {newcomer}",
            flush=True,
        )
    print("\nbest:", min(results, key=lambda r: r[0])[1])


def _simulate(matches: Sequence[data.Match], season: str, runs: int) -> None:
    rows = simulate.season(matches, season, _latest_model(matches), runs)
    print(f"{season}, {runs:,} simulated seasons\n")
    print(f"{'':<16} {'now':>4} {'final':>6} {'title':>7} {'top 4':>7} {'down':>7}")
    for r in rows:
        print(
            f"{r.team:<16} {r.points_now:>4} {r.expected_points:>6.1f}"
            f" {r.title:>7.1%} {r.top_four:>7.1%} {r.relegated:>7.1%}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
