"""Match data: every Premier League match so far, per team, and the league table."""
import csv
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
MATCHES_PER_SEASON = 38
RELEGATED = 3  # the bottom 3 go down

# Other names people use -> the name in the data
TEAM_NAMES = {
    "manchester united": "Man United", "man utd": "Man United", "man u": "Man United",
    "manchester city": "Man City", "spurs": "Tottenham", "tottenham hotspur": "Tottenham",
    "nottingham forest": "Nott'm Forest", "forest": "Nott'm Forest",
    "newcastle united": "Newcastle", "leeds united": "Leeds", "villa": "Aston Villa",
    "palace": "Crystal Palace", "brighton and hove albion": "Brighton",
    "brighton & hove albion": "Brighton", "afc bournemouth": "Bournemouth",
    "hull city": "Hull", "ipswich town": "Ipswich", "coventry city": "Coventry",
    "sunderland afc": "Sunderland",
}

METRICS = {
    "xg_for": "Expected goals (xG) created: how good the team's chances were, whatever the score",
    "xg_against": "Expected goals (xG) conceded: how good the opponents' chances were",
    "goals_for": "Goals scored",
    "goals_against": "Goals conceded",
    "points": "Points won: 3 for a win, 1 for a draw",
    "shots_for": "Shots taken",
    "shots_against": "Shots faced",
    "xg_per_shot_for": "How good the team's average shot was (xG per shot)",
    "xg_per_shot_against": "How good the opponents' average shot was (xG per shot)",
}


@dataclass(frozen=True)
class Match:
    date: str  # ISO date. A team plays at most once a day, so it also identifies the match
    opponent: str
    venue: str  # "home" or "away"
    values: dict  # metric name -> value
    minutes: dict  # player -> minutes played
    red_cards: int  # players the team had sent off
    opponent_red_cards: int


def plain(name: str) -> str:
    """A name without accents or case, so "Sesko" finds "Šeško"."""
    name = unicodedata.normalize("NFKD", name)
    return "".join(c for c in name if not unicodedata.combining(c)).casefold().strip()


def find_player(squad: list[str], name: str) -> str | None:
    """The squad's name for a player, from a full name too: the data has "Zirkzee" and
    "B.Fernandes", people type "Joshua Zirkzee" and "Bruno Fernandes". None if nobody fits, or
    more than one does."""
    for p in squad:
        if plain(p) == plain(name):
            return p

    def words(text: str) -> list[str]:
        return [w for w in re.split(r"[\s.\-'’]+", plain(text)) if w]

    typed = words(name)
    fits = [p for p in squad if all(
        w in typed or (len(w) == 1 and any(t.startswith(w) for t in typed)) for w in words(p))]
    return fits[0] if len(fits) == 1 else None


def load_minutes() -> list[dict]:
    return json.loads((DATA / "minutes.json").read_text(encoding="utf-8"))["minutes"]


def load_rows() -> list[dict]:
    with open(DATA / "matches.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["Date"] = datetime.strptime(row["Date"], "%d/%m/%Y").date().isoformat()
    return sorted(rows, key=lambda r: r["Date"])


class League:
    def __init__(self, rows: list[dict] | None = None, minutes: list[dict] | None = None):
        rows = load_rows() if rows is None else rows
        lineups = defaultdict(dict)  # (team, home, away) -> {player: minutes}
        for m in load_minutes() if minutes is None else minutes:
            lineups[m["team"], m["home"], m["away"]][m["player"]] = m["minutes"]
        self.latest = rows[-1]["Date"]  # the most recent match in the data
        positions = DATA / "positions.json"  # team -> player -> goalkeeper, defender, ...
        self.positions = json.loads(positions.read_text(encoding="utf-8")) if positions.exists() else {}
        self.teams: dict[str, list[Match]] = defaultdict(list)
        for r in rows:
            for us, them, team, opponent, venue in (
                    ("H", "A", r["HomeTeam"], r["AwayTeam"], "home"),
                    ("A", "H", r["AwayTeam"], r["HomeTeam"], "away")):
                scored, conceded = float(r[f"FT{us}G"]), float(r[f"FT{them}G"])
                xg_for, xg_against = float(r[f"{us}xG"]), float(r[f"{them}xG"])
                shots_for, shots_against = int(r[f"{us}S"]), int(r[f"{them}S"])
                self.teams[team].append(Match(r["Date"], opponent, venue, {
                    "xg_for": xg_for, "xg_against": xg_against,
                    "goals_for": scored, "goals_against": conceded,
                    "points": 3 * (scored > conceded) + (scored == conceded),
                    "shots_for": shots_for, "shots_against": shots_against,
                    "xg_per_shot_for": xg_for / shots_for if shots_for else 0.0,
                    "xg_per_shot_against": xg_against / shots_against if shots_against else 0.0},
                    lineups[team, r["HomeTeam"], r["AwayTeam"]],
                    int(r[f"{us}R"]), int(r[f"{them}R"])))

    def table(self, before: str | None = None) -> list[dict]:
        """The league table from every match so far, or only matches before a date.
        Ties are split by goal difference, then goals scored."""
        rows = []
        for team, matches in self.teams.items():
            ms = [m for m in matches if before is None or m.date < before]
            gf = sum(m.values["goals_for"] for m in ms)
            ga = sum(m.values["goals_against"] for m in ms)
            rows.append({"team": team, "played": len(ms),
                         "won": sum(m.values["points"] == 3 for m in ms),
                         "drawn": sum(m.values["points"] == 1 for m in ms),
                         "lost": sum(m.values["points"] == 0 for m in ms),
                         "goals_for": int(gf), "goals_against": int(ga),
                         "goal_difference": int(gf - ga),
                         "points": int(sum(m.values["points"] for m in ms)),
                         "matches_left": MATCHES_PER_SEASON - len(ms)})
        rows.sort(key=lambda r: (-r["points"], -r["goal_difference"], -r["goals_for"], r["team"]))
        return [{"position": i, **r} for i, r in enumerate(rows, 1)]

    def find_team(self, name: str) -> str | None:
        """The team's name in the data, from any common way of writing it."""
        wanted = plain(name).removesuffix(" fc")
        for team in self.teams:
            if plain(team) == wanted:
                return team
        return TEAM_NAMES.get(wanted)
