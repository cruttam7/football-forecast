"""Loading match results.

The bundled CSV is built from openfootball's public-domain (CC0) JSON files by
``footcast import``. One row per match; unplayed fixtures have empty goals.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parent.parent / "data" / "premier_league.csv"

# The same club is spelled differently from season to season in the source.
_SUFFIXES = (" FC", " AFC")
_ALIASES = {
    "Brighton & Hove Albion": "Brighton",
    "Tottenham Hotspur": "Tottenham",
    "Wolverhampton Wanderers": "Wolves",
    "West Ham United": "West Ham",
    "West Bromwich Albion": "West Brom",
    "Newcastle United": "Newcastle",
    "Leicester City": "Leicester",
    "Norwich City": "Norwich",
    "Queens Park Rangers": "QPR",
    "Huddersfield Town": "Huddersfield",
    "Birmingham City": "Birmingham",
    "Blackburn Rovers": "Blackburn",
    "Bolton Wanderers": "Bolton",
    "Wigan Athletic": "Wigan",
    "Swansea City": "Swansea",
    "Stoke City": "Stoke",
    "Hull City": "Hull",
    "Cardiff City": "Cardiff",
    "Leeds United": "Leeds",
    "Luton Town": "Luton",
    "Ipswich Town": "Ipswich",
    "Coventry City": "Coventry",
    "Manchester United": "Man United",
    "Manchester City": "Man City",
}


@dataclass(frozen=True, slots=True)
class Match:
    season: str
    day: date
    home: str
    away: str
    home_goals: int | None = None
    away_goals: int | None = None

    @property
    def played(self) -> bool:
        return self.home_goals is not None and self.away_goals is not None

    @property
    def outcome(self) -> int:
        """0 = home win, 1 = draw, 2 = away win."""
        if self.home_goals is None or self.away_goals is None:
            raise ValueError(f"{self.home} v {self.away} has not been played")
        if self.home_goals > self.away_goals:
            return 0
        return 1 if self.home_goals == self.away_goals else 2


def clean_name(raw: str) -> str:
    name = raw.strip()
    if name.startswith("AFC "):
        name = name[4:]
    for suffix in _SUFFIXES:
        name = name.removesuffix(suffix)
    return _ALIASES.get(name, name)


def read_openfootball(root: Path, league: str = "en.1") -> list[Match]:
    """Read every ``<season>/<league>.json`` file under an openfootball checkout."""
    matches: list[Match] = []
    for path in sorted(root.glob(f"20*/{league}.json")):
        for row in json.loads(path.read_text(encoding="utf-8"))["matches"]:
            score = row.get("score")
            full_time = score.get("ft") if isinstance(score, dict) else None
            home_goals, away_goals = full_time or (None, None)
            matches.append(
                Match(
                    season=path.parent.name,
                    day=date.fromisoformat(row["date"]),
                    home=clean_name(row["team1"]),
                    away=clean_name(row["team2"]),
                    home_goals=home_goals,
                    away_goals=away_goals,
                )
            )
    return sorted(matches, key=lambda m: (m.day, m.home))


def write_csv(matches: Iterable[Match], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["season", "date", "home", "away", "home_goals", "away_goals"])
        for m in matches:
            goals = ["" if g is None else g for g in (m.home_goals, m.away_goals)]
            writer.writerow([m.season, m.day.isoformat(), m.home, m.away, *goals])


def load(path: Path = DEFAULT_CSV) -> list[Match]:
    def goals(text: str) -> int | None:
        return int(text) if text else None

    with path.open(newline="", encoding="utf-8") as handle:
        return [
            Match(
                season=row["season"],
                day=date.fromisoformat(row["date"]),
                home=row["home"],
                away=row["away"],
                home_goals=goals(row["home_goals"]),
                away_goals=goals(row["away_goals"]),
            )
            for row in csv.DictReader(handle)
        ]
