"""Tests. None of them need a real model: a scripted one stands in."""
import json
import random

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from league_agent import agent, chance
from league_agent.data import League, find_player
from league_agent.models import ModelError

LEAGUE = League()
UTD = "Man United"


def finish(answer: str, strength: str = "not_applicable", checks=()) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart("finish", {
        "strength": strength, "answer": answer, "checks": list(checks), "team": None,
        "metric": None})])


def scripted(*replies):
    """A model that sends each reply in turn: a list of (tool, args) calls, or a final answer."""
    replies = iter(replies)

    def call(messages, info):
        reply = next(replies)
        if isinstance(reply, str):
            return finish(reply)
        return ModelResponse(parts=[ToolCallPart(tool, args) for tool, args in reply])
    return FunctionModel(call)


def run(*calls):
    """Run the agent with these tool calls, and return what each one gave back."""
    return agent.ask(LEAGUE, "Why?", scripted(list(calls), "Done."))["steps"]


# --- data and the luck test ---

def test_points_follow_the_score():
    for m in LEAGUE.teams[UTD]:
        gf, ga = m.values["goals_for"], m.values["goals_against"]
        assert m.values["points"] == (3 if gf > ga else 1 if gf == ga else 0)


def test_every_match_has_a_lineup():
    assert all(len(m.minutes) >= 11 for ms in LEAGUE.teams.values() for m in ms)


def alone(values, split=None):
    return chance.check({"x": values}, split)["x"]


def test_noise_check_tells_a_real_change_from_noise():
    assert alone([1.0] * 7 + [3.0] * 7) == (7, alone([1.0] * 7 + [3.0] * 7, 7)[1])
    assert alone([1.0] * 7 + [3.0] * 7)[1] < 1  # a clean step: almost never by chance
    assert alone([1.0, 2.0] * 7, 7)[1] == 100   # no trend at all


def test_noise_check_allows_for_choosing_the_metric():
    """The same change is weaker evidence when it's the best of several metrics."""
    ms = LEAGUE.teams[UTD]
    values = {k: [m.values[k] for m in ms] for k in agent.HEADLINE}
    assert chance.check(values)["xg_against"][1] > alone(values["xg_against"])[1] + 5


def test_noise_check_false_alarms_stay_near_the_line(monkeypatch):
    """On seasons in random order, nothing changed. Any metric at or below 10% is a false alarm,
    so about 10% of seasons should have one. Testing the metrics separately gave far more."""
    monkeypatch.setattr(chance, "SHUFFLES", 200)
    rng, teams, seasons = random.Random(1), list(LEAGUE.teams.values()), 200
    alarms = 0
    for i in range(seasons):
        ms = rng.sample(teams[i % 20], len(teams[i % 20]))
        found = chance.check({k: [m.values[k] for m in ms] for k in agent.HEADLINE})
        alarms += min(percent for _, percent in found.values()) <= chance.LUCK_UNLIKELY
    assert alarms / seasons < 0.17  # 10%, plus room for 200 seasons being a small sample


# --- the tools, through the agent with a scripted model ---

def test_agent_uses_a_tool_then_answers():
    model = scripted([("compare_periods", {"team": UTD,
                                           "split_date": "2026-10-01"})],
                     "They concede better chances lately.")
    reply = agent.ask(LEAGUE, "Why are we conceding more?", model)
    assert reply["answer"] == "They concede better chances lately."
    assert reply["strength"] == "not_applicable"
    [step] = reply["steps"]
    assert step["ok"] and step["result"]["metrics"]["xg_against"] == {"before": 1.35,
                                                                      "from_split": 2.33}


def test_noise_check_finds_the_date_or_tests_one():
    found, given = run(("noise_check", {"team": UTD}),
                       ("noise_check", {"team": UTD, "split_date": "2026-10-31"}))
    best, named = found["result"]["xg_against"], given["result"]["xg_against"]
    assert set(found["result"]) == set(agent.HEADLINE)
    assert best["split_date"] == "2026-10-25" and best["from_split"]["average"] == 2.57
    assert best["reading"] == "could be ordinary ups and downs"
    assert named["split_date"] == "2026-10-31"
    assert named["chance_percent"] > best["chance_percent"]  # a worse date is only more cautious


def test_league_table():
    table = LEAGUE.table()
    assert [r["position"] for r in table] == list(range(1, 21))
    assert all(a["points"] >= b["points"] for a, b in zip(table, table[1:]))
    assert sum(r["won"] for r in table) == sum(r["lost"] for r in table)
    utd = next(r for r in table if r["team"] == UTD)
    assert (utd["position"], utd["points"], utd["matches_left"]) == (19, 11, 24)
    early = next(r for r in LEAGUE.table("2026-10-25") if r["team"] == UTD)
    assert early["played"] == 7
    [step] = run(("league_table", {}))
    assert step["result"]["relegated"] == "positions 18 to 20"


def test_league_table_compares_a_team_with_the_league():
    """United's attack is ordinary and the defence is the second worst: the answer to "why are
    we so bad?", which comparing before and after can't give."""
    now, early, plain_table = run(("league_table", {"team": "Man Utd"}),
                                  ("league_table", {"team": UTD, "before_date": "2026-09-13"}),
                                  ("league_table", {}))
    r = now["result"]["compared_with_league"]
    assert r["goals_for"] == {"per_match": 1.29, "league_average": 1.38, "rank": 11}
    assert r["goals_against"] == {"per_match": 2.14, "league_average": 1.38, "rank": 19}
    assert (r["xg_for"]["rank"], r["xg_against"]["rank"]) == (5, 19)
    assert early["result"]["compared_with_league"]["goals_for"]["per_match"] == 2.33
    assert "compared_with_league" not in plain_table["result"]


def test_lineup_changes_and_with_without_player():
    lineup, player = run(("lineup_changes", {"team": UTD, "split_date": "2026-10-31"}),
                         ("with_without_player", {"team": UTD, "player": "SESKO",
                                                  "metric": "xg_for"}))
    assert lineup["result"]["matches_from_split"] == 6
    assert player["ok"], player["result"]  # found despite case and accents
    assert player["result"]["player"] == "Šeško"
    assert player["result"]["played"]["matches"] + player["result"]["missed"]["matches"] == 14


def test_full_player_names_are_understood():
    squad = sorted({p for m in LEAGUE.teams[UTD] for p in m.minutes})
    assert [find_player(squad, n) for n in ["Joshua Zirkzee", "Bruno Fernandes", "Amad Diallo",
                                            "Benjamin Sesko", "Shaw", "Pele"]] \
        == ["Zirkzee", "B.Fernandes", "Amad", "Šeško", "Shaw", None]
    assert find_player(["James", "Justin"], "James Justin") is None  # two fit: the model picks
    [step] = run(("with_without_player", {"team": UTD, "player": "Joshua Zirkzee",
                                          "metric": "points"}))
    assert step["ok"] and step["result"]["player"] == "Zirkzee"


def test_common_team_names_are_understood():
    assert [LEAGUE.find_team(n) for n in ["Manchester United", "spurs", "Man Utd",
                                          "Chelsea FC", "Nottingham Forest", "Real Madrid"]] \
        == [UTD, "Tottenham", UTD, "Chelsea", "Nott'm Forest", None]
    [step] = run(("get_matches", {"team": "Manchester United"}))
    assert step["ok"]


def test_a_repeated_mistake_ends_with_a_plain_message():
    """A model that makes the same mistake every time gets a few tries, then the app gets a
    message it can show, not a traceback."""
    wrong = [("get_matches", {"team": "Real Madrid"})]
    with pytest.raises(ModelError, match="kept making the same mistake"):
        agent.ask(LEAGUE, "Why?", scripted(wrong, wrong, wrong, wrong, "Done."))


def test_mistakes_go_back_to_the_model():
    """Wrong names, formats and splits each come back as an error the model can read and fix,
    not a crash."""
    steps = run(("get_matches", {"team": "Real Madrid"}),
                ("compare_periods", {"team": UTD, "split_date": "Nov 1"}),
                ("compare_periods", {"team": UTD,
                                     "split_date": "2020-01-01"}),
                ("noise_check", {"team": UTD, "split_date": "2026-12-05"}),
                ("with_without_player", {"team": UTD, "player": "Pele", "metric": "xg_for"}))
    assert [s["ok"] for s in steps] == [False] * 5
    assert "No Premier League team called 'Real Madrid'" in steps[0]["result"]
    assert "split_date" in steps[1]["result"]
    assert "both sides" in steps[2]["result"]
    assert "at least 3 matches" in steps[3]["result"]
    assert "No player called 'Pele'" in steps[4]["result"]


# --- conversation ---

def test_follow_ups_continue_the_conversation():
    first = agent.ask(LEAGUE, "How are we doing?", scripted("Fine."))
    seen = []

    def call(messages, info):
        seen.append(json.dumps([getattr(p, "content", None) or getattr(p, "args", None)
                                for m in messages for p in m.parts], default=str))
        return finish("Still fine.")
    agent.ask(LEAGUE, "Are you sure?", FunctionModel(call), first["messages"])
    assert "How are we doing?" in seen[0] and "Fine." in seen[0]


def test_the_agent_knows_the_dates():
    seen = []

    def call(messages, info):
        seen.append(info.instructions)
        return finish("ok")
    agent.ask(LEAGUE, "Hi", FunctionModel(call))
    assert f"latest match in the data was on {LEAGUE.latest}" in seen[0]


def test_steps_are_shown_as_they_happen():
    """The UI gets each step live. They must match the saved steps, errors included. Live steps
    come in the order they finish (a bad argument fails at once), so order isn't compared."""
    live = []
    model = scripted([("noise_check", {"team": UTD, "split_date": "2026-10-25"}),
                      ("get_matches", {"team": "Real Madrid"}),
                      ("compare_periods", {"team": UTD,
                                           "split_date": "Nov 1"})],
                     "Done.")
    reply = agent.ask(LEAGUE, "Why?", model, on_step=live.append)
    key = lambda s: json.dumps(s, sort_keys=True, default=str)
    assert sorted(map(key, live)) == sorted(map(key, reply["steps"]))
    assert [s["ok"] for s in reply["steps"]] == [True, False, False]


def test_the_reasons_it_tested_come_back_with_the_answer():
    check = {"reason": "Red cards", "finding": "ruled_out", "evidence": "Still up without them"}
    model = FunctionModel(lambda messages, info: finish("Much better.", "clear", [check]))
    reply = agent.ask(LEAGUE, "Why are we better?", model)
    assert (reply["strength"], reply["checks"]) == ("clear", [check])


def test_compare_periods_explains_united():
    """The context for United's slump: red cards both ways, opponents a little stronger, and
    without the red-card matches most of the rise is still there, from better chances (xG per
    shot) rather than more shots."""
    [step] = run(("compare_periods", {"team": UTD, "split_date": "2026-10-25"}))
    r = step["result"]
    assert r["before"]["matches_with_opponent_red_card"] == 2
    assert r["from_split"]["matches_with_our_red_card"] == 2
    assert r["before"]["opponents_average_position"] == 10.3
    assert r["from_split"]["opponents_average_position"] == 8.7
    # Higher in the table, but they usually create about the same: opponents don't explain it
    assert r["before"]["opponents_usual_xg_created"] == 1.38
    assert r["from_split"]["opponents_usual_xg_created"] == 1.43
    assert r["metrics"]["xg_against"] == {"before": 1.4, "from_split": 2.57}
    fair = r["without_red_card_matches"]
    assert (fair["matches_before"], fair["matches_from_split"]) == (5, 5)
    assert fair["metrics"]["xg_against"] == {"before": 1.41, "from_split": 2.12}
    assert fair["metrics"]["shots_against"] == {"before": 11.8, "from_split": 11.2}
    assert fair["metrics"]["xg_per_shot_against"]["from_split"] > fair["metrics"]["xg_per_shot_against"]["before"]


def test_no_red_cards_means_no_eleven_v_eleven_figures():
    team = next(t for t, ms in LEAGUE.teams.items()
                if not any(m.red_cards or m.opponent_red_cards for m in ms))
    [step] = run(("compare_periods", {"team": team, "split_date": "2026-10-25"}))
    assert "without_red_card_matches" not in step["result"]


def test_player_tools_give_positions_and_overlap():
    """Line-up changes are grouped by position from the data, not the model's memory: United's
    back line was reshuffled. Shaw missed 4 of his 6 matches after the change started, so code
    says his absence can't be told apart from it."""
    lineup, shaw, no_date = run(
        ("lineup_changes", {"team": UTD, "split_date": "2026-10-25"}),
        ("with_without_player", {"team": UTD, "player": "Shaw", "metric": "xg_against",
                                 "split_date": "2026-10-25"}),
        ("with_without_player", {"team": UTD, "player": "Shaw", "metric": "xg_against"}))
    defenders = lineup["result"]["minutes_a_match"]["defender"]
    assert [r["player"] for r in defenders["playing_less"]] == ["Shaw", "Martinez", "Maguire"]
    assert [r["player"] for r in defenders["playing_more"]] == ["Yoro", "De Ligt"]
    assert "unknown" not in lineup["result"]["minutes_a_match"]
    assert shaw["result"]["missed_from_split_date"] == "4 of 6"
    assert "can't be told apart" in shaw["result"]["overlap"]
    assert "overlap" not in no_date["result"]


def test_nicknames_keep_player_positions():
    """"Spurs" and "Tottenham" are the same team, so positions must be found for both."""
    full, short = run(("lineup_changes", {"team": "Tottenham", "split_date": "2026-10-25"}),
                      ("lineup_changes", {"team": "Spurs", "split_date": "2026-10-25"}))
    assert full["result"] == short["result"]
    assert "unknown" not in short["result"]["minutes_a_match"]
