"""Download this season's data once and save a small local snapshot.

    python scripts/fetch_data.py

Results, shots, cards and xG come from football-data.co.uk. Player minutes and
positions come from the Fantasy Premier League feed, one request per gameweek.
"""
import csv
import io
import json
import ssl
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
MATCHES_URL = "https://www.football-data.co.uk/mmz4281/2627/E0.csv"
FPL = "https://fantasy.premierleague.com/api"
COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HxG", "AxG",
           "HS", "AS", "HST", "AST", "HR", "AR"]
# FPL name -> football-data.co.uk name, where they differ
NAMES = {"Coventry City": "Coventry", "Hull City": "Hull", "Ipswich Town": "Ipswich",
         "Man Utd": "Man United", "Spurs": "Tottenham"}


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:  # python.org builds on macOS have no certificates of their own
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = None
    with urllib.request.urlopen(request, timeout=60, context=context) as response:
        return response.read()


def save_positions(base: dict, teams: dict) -> int:
    """Each player's position (goalkeeper, defender, midfielder, forward), by team."""
    kinds = {k["id"]: k["singular_name"].lower() for k in base["element_types"]}
    positions = {}
    for p in base["elements"]:
        positions.setdefault(teams[p["team"]], {})[p["web_name"]] = kinds[p["element_type"]]
    (DATA / "positions.json").write_text(json.dumps(positions, ensure_ascii=False, indent=0),
                                         encoding="utf-8")
    return sum(map(len, positions.values()))


def main() -> None:
    DATA.mkdir(exist_ok=True)
    rows = [r for r in csv.DictReader(io.StringIO(get(MATCHES_URL).decode("utf-8-sig")))
            if r["HomeTeam"]]
    with open(DATA / "matches.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    played = {(r["HomeTeam"], r["AwayTeam"]) for r in rows}

    base = json.loads(get(f"{FPL}/bootstrap-static/"))
    teams = {t["id"]: NAMES.get(t["name"], t["name"]) for t in base["teams"]}
    fixtures = {f["id"]: f for f in json.loads(get(f"{FPL}/fixtures/")) if f["finished"]}
    people = {p["id"]: p for p in base["elements"]}
    save_positions(base, teams)

    minutes = []
    for week in sorted({f["event"] for f in fixtures.values() if f["event"]}):
        for player in json.loads(get(f"{FPL}/event/{week}/live/"))["elements"]:
            person = people.get(player["id"])
            for entry in player["explain"]:
                fixture = fixtures.get(entry["fixture"])
                if not person or not fixture:
                    continue
                # A player who changed clubs is listed under the new one: skip old games.
                if person["team"] not in (fixture["team_h"], fixture["team_a"]):
                    continue
                played_for = next((s["value"] for s in entry["stats"]
                                   if s["identifier"] == "minutes"), 0)
                home, away = teams[fixture["team_h"]], teams[fixture["team_a"]]
                if played_for and (home, away) in played:
                    minutes.append({"player": person["web_name"], "team": teams[person["team"]],
                                    "home": home, "away": away, "minutes": played_for})
        time.sleep(0.5)

    (DATA / "minutes.json").write_text(
        json.dumps({"fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "minutes": minutes}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} matches, {len(minutes)} player appearances")


if __name__ == "__main__":
    main()
