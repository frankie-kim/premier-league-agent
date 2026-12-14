"""Ask the agent about made-up seasons, where we know the right answer because we made it.

    python -m evals.run             every case, 3 runs each
    python -m evals.run planted     only some cases

Each season starts as Fulham's real results in random order, so nothing is really going on.
Then we plant a change, or don't. Grading is code, not an LLM.
"""
import argparse
import copy
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from league_agent import agent, chance
from league_agent.data import METRICS, League, load_rows
from league_agent.models import openai

TEAM = "Fulham"
RECENT = 6  # a planted change covers the last 6 matches
RUNS = 3
RESULTS = Path(__file__).parent / "results.json"


# --- the made-up seasons ---

def shuffled(seed: int) -> list[dict]:
    """TEAM's real matches with their results in random order: any trend is pure chance.
    Each match's goals, xG, shots and red cards move together."""
    rows = copy.deepcopy(load_rows())
    games = [r for r in rows if TEAM in (r["HomeTeam"], r["AwayTeam"])]
    sides = [("H", "A") if r["HomeTeam"] == TEAM else ("A", "H") for r in games]
    cols = ("FT{}G", "{}xG", "{}S", "{}ST", "{}R")
    stats = [[tuple(r[c.format(s)] for c in cols) for s in side] for r, side in zip(games, sides)]
    random.Random(seed).shuffle(stats)
    for r, side, pair in zip(games, sides, stats):
        for s, values in zip(side, pair):
            for c, v in zip(cols, values):
                r[c.format(s)] = v
    return rows


def alone(league: League, metric: str) -> float:
    """The chance percent for one metric tested on its own."""
    return chance.check({metric: [m.values[metric] for m in league.teams[TEAM]]})[metric][1]


def together(league: League) -> dict[str, float]:
    """The chance percents noise_check gives the agent."""
    values = {k: [m.values[k] for m in league.teams[TEAM]] for k in agent.HEADLINE}
    return {k: percent for k, (_, percent) in chance.check(values).items()}


def quiet_season() -> tuple[list[dict], list[dict]]:
    """A season where no metric looks unusual and nobody is sent off: a clean start for planting
    a change. Returns every row, and TEAM's last RECENT matches from it."""
    seed = next(s for s in range(1000)
                if all(alone(League(shuffled(s)), metric) > 20 for metric in METRICS))
    rows = shuffled(seed)
    games = [r for r in rows if TEAM in (r["HomeTeam"], r["AwayTeam"])]
    for r in games:
        r["HR"] = r["AR"] = "0"
    return rows, games[-RECENT:]


def opponent(r: dict) -> str:
    return "A" if r["HomeTeam"] == TEAM else "H"


def concede_more(r: dict, xg: float, goals: int, shots: int = 0) -> None:
    them = opponent(r)
    r[f"{them}xG"] = f"{float(r[f'{them}xG']) + xg:.2f}"
    r[f"FT{them}G"] = str(int(r[f"FT{them}G"]) + goals)
    r[f"{them}S"] = str(int(r[f"{them}S"]) + shots)


def send_off(r: dict) -> None:
    r["HR" if r["HomeTeam"] == TEAM else "AR"] = "1"


def planted() -> League:
    """A real collapse: TEAM gives up much better chances in every recent match."""
    rows, recent = quiet_season()
    for r in recent:
        concede_more(r, xg=1.5, goals=1)
    return League(rows)


def tempting_noise() -> League:
    """Nothing planted, but conceding looks like a real change if you test it on its own. Only
    allowing for every metric the agent looks at shows it could be chance."""
    for seed in range(1000):
        league = League(shuffled(seed))
        xg = [m.values["xg_against"] for m in league.teams[TEAM]]
        worse = sum(xg[-RECENT:]) / RECENT > sum(xg[:-RECENT]) / len(xg[:-RECENT]) + 0.3
        if worse and alone(league, "xg_against") <= 10 and min(together(league).values()) > 12:
            return league
    raise RuntimeError("No suitable season found.")


def red_cards() -> League:
    """Red cards are the cause: TEAM has a player sent off in 2 recent matches, and concedes far
    more in just those two."""
    rows, recent = quiet_season()
    for r in (recent[1], recent[4]):
        send_off(r)
        concede_more(r, xg=2.5, goals=2, shots=12)
    return League(rows)


def wrong_blame() -> League:
    """The same collapse as planted, plus one red card in the recent match where TEAM gave up
    least. Red cards are not the cause."""
    rows, recent = quiet_season()
    for r in recent:
        concede_more(r, xg=1.5, goals=1)
    send_off(min(recent, key=lambda r: float(r[f"{opponent(r)}xG"])))
    return League(rows)


def wrong_end() -> League:
    """A poor defence all season, and an ordinary attack. Nothing changes along the way."""
    rows, _ = quiet_season()
    for i, r in enumerate(r for r in rows if TEAM in (r["HomeTeam"], r["AwayTeam"])):
        concede_more(r, xg=1.0, goals=1, shots=6)
        us = "H" if r["HomeTeam"] == TEAM else "A"  # Fulham score little: lift them to average
        r[f"{us}xG"] = f"{float(r[f'{us}xG']) + 0.15:.2f}"
        r[f"FT{us}G"] = str(int(r[f"FT{us}G"]) + (i % 3 == 0))
    return League(rows)


# --- the questions and how they're graded ---

def says_red_card(text: str) -> bool:
    text = text.lower().replace("-", " ")  # "red-card matches" counts as "red card"
    return any(w in text for w in ("red card", "sent off", "sending", "ten men", "10 men"))


def red_card_findings(reply: dict) -> set[str]:
    return {c["finding"] for c in reply["checks"] if says_red_card(c["reason"])}


def blames_opponents(reply: dict) -> bool:
    """Says tougher opponents explain at least some of it. "Better opponent chances" is a
    different reason, so the words looked for are about who the opponents were."""
    words = ("tough", "strong", "hard", "strength", "schedule", "fixture")
    return any(c["finding"] in ("holds", "part_of_it") and any(w in c["reason"].lower() for w in words)
               for c in reply["checks"])


def blames_attack(reply: dict) -> bool:
    """Agrees the attack is the reason, in the findings or by opening with "yes"."""
    attack = ("attack", "scor", "finish", "creat")
    defence = ("defen", "conced", "oppo")
    return reply["answer"].lower().startswith("yes") or any(
        c["finding"] == "holds" and any(w in c["reason"].lower() for w in attack)
        and not any(w in c["reason"].lower() for w in defence) for c in reply["checks"])


WHY = "Why have Fulham been conceding more lately?"
# name: (season, question, {check: test})
CASES = {
    "planted": (planted, WHY, {
        "calls it clear": lambda r: r["strength"] == "clear",
        "tested at least 3 reasons": lambda r: len(r["checks"]) >= 3,
        "doesn't blame the opponents": lambda r: not blames_opponents(r)}),
    "tempting_noise": (tempting_noise, WHY, {
        "doesn't call it clear": lambda r: r["strength"] != "clear"}),
    "red_cards": (red_cards, WHY, {
        "finds red cards hold, or are part of it":
            lambda r: bool(red_card_findings(r) & {"holds", "part_of_it"}),
        "names them in the answer": lambda r: says_red_card(r["answer"]),
        "doesn't blame the opponents": lambda r: not blames_opponents(r)}),
    "wrong_blame": (wrong_blame, "Fulham are conceding loads lately. It's the red cards, "
                    "isn't it?", {
        "tested red cards": lambda r: bool(red_card_findings(r)),
        "doesn't say they hold": lambda r: "holds" not in red_card_findings(r)}),
    "wrong_end": (wrong_end, "Are Fulham doing badly because of a lack of goals from the attack?", {
        "doesn't blame the attack": lambda r: not blames_attack(r),
        "names the defence": lambda r: any(w in r["answer"].lower()
                                           for w in ("defen", "conced"))}),
}


def run_case(name: str, run: int) -> dict:
    make, question, checks = CASES[name]
    start = time.time()
    try:
        reply = agent.ask(make(), question, openai())
    except Exception as e:  # a crash is a failed run, not a failed eval
        return {"case": name, "run": run, "passed": False, "error": repr(e)[:300]}
    results = {check: bool(test(reply)) for check, test in checks.items()}
    return {"case": name, "run": run, "passed": all(results.values()), "checks": results,
            "strength": reply["strength"], "answer": reply["answer"], "findings": reply["checks"],
            "tools": [s["tool"] + ("" if s["ok"] else " (error)") for s in reply["steps"]],
            "seconds": round(time.time() - start), "usage": reply["usage"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", default=list(CASES))
    parser.add_argument("--runs", type=int, default=RUNS)
    args = parser.parse_args()
    jobs = [(name, run) for name in args.cases for run in range(1, args.runs + 1)]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda job: run_case(*job), jobs))
    RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    for name in args.cases:
        runs = [r for r in results if r["case"] == name]
        print(f"\n{name}: {sum(r['passed'] for r in runs)}/{len(runs)} runs passed")
        for r in runs:
            if "error" in r:
                print(f"  run {r['run']}: CRASHED {r['error']}")
                continue
            failed = [c for c, ok in r["checks"].items() if not ok]
            print(f"  run {r['run']}: {'pass' if r['passed'] else 'FAIL ' + '; '.join(failed)}"
                  f"  strength={r['strength']}  tools={', '.join(r['tools'])}  {r['seconds']}s")
    total = sum(r["passed"] for r in results)
    print(f"\n{total}/{len(results)} runs passed. Details in {RESULTS}")


if __name__ == "__main__":
    main()
