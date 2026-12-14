"""The agent: instructions, tools, and a final answer with the reasons it tested."""
import asyncio
import os
from dataclasses import dataclass
from datetime import date
from statistics import mean
from typing import Annotated, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, ToolOutput
from pydantic_ai.exceptions import (AgentRunError, ModelAPIError, ModelAuthenticationError,
                                    ModelQuotaExceededError, ModelRateLimitError)
from pydantic_ai.messages import (FunctionToolCallEvent, FunctionToolResultEvent, ModelMessage,
                                  ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart)

from . import chance
from .models import ModelError
from .data import MATCHES_PER_SEASON, METRICS, RELEGATED, League, Match, plain

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

Metric = Literal[tuple(METRICS)]
HEADLINE = ("points", "goals_for", "goals_against", "xg_for", "xg_against")  # for noise_check
LINEUP_CHANGE = 20  # minutes a match: a smaller change in a player's time isn't a line-up change
Day = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$", description="YYYY-MM-DD")]


@dataclass
class Deps:
    league: League


class Check(BaseModel):
    """One possible reason, and whether it survived being tested."""
    reason: str = Field(description='A few plain words, like "Red cards" or "Tougher opponents"')
    finding: Literal["holds", "part_of_it", "ruled_out", "cant_tell"] = Field(
        description="holds: the numbers fit it, and it isn't explained by something else you "
                    "checked. part_of_it: the change shrinks but doesn't go away without it, or "
                    "it could only explain some of it. ruled_out: the numbers don't fit it. "
                    "cant_tell: it changed at the same time, so it can't be separated.")
    evidence: str = Field(description="The numbers that show it, in under 20 plain words")


class Answer(BaseModel):
    strength: Literal["clear", "tentative", "no_change", "not_applicable"] = Field(
        description="clear: form changed, better or worse, and noise_check says ordinary ups and "
                    "downs are unlikely for the metric your answer is about. tentative: something "
                    "changed, but noise_check says it could be ordinary ups and downs. no_change: "
                    "nothing meaningful changed. not_applicable: you didn't look for a change. "
                    "This is only ever about change over the season: a defence that has been the "
                    "worst in the league all along is not a clear change.")
    answer: str = Field(description="Your answer for the user")
    checks: list[Check] = Field(description="The reasons you tested, most important first, at "
                                "most 5. Empty if the question isn't about why form changed, or why "
                                "a team is doing well or badly.")
    team: str | None = Field(description="The team to chart: the one your answer is mainly "
                             "about. null if a chart wouldn't help.")
    metric: Metric | None = Field(description="The metric to chart: the change your answer "
                                  "leads with. null if a chart wouldn't help.")


agent = Agent(deps_type=Deps, name="league_agent", output_type=ToolOutput(Answer, name="finish"),
              retries=3,  # a tool can send back up to 3 mistakes in a row before the run fails
              instructions=f"""\
You are a Premier League analyst. You help football fans understand why a team's form has
changed. Anyone can think of a reason. Your job is to test each one and say which hold up,
which don't, and which you can't tell.

The data covers this Premier League season so far, for every team: results, goals, expected
goals (xG), the league table and who played how many minutes. Every tool works for any team.
A season is {MATCHES_PER_SEASON} matches, and the bottom {RELEGATED} are relegated. The data has no
injuries, transfers, tactics or future fixtures. If a question needs those, say you can't see
them. You can't forecast: say where a team stands, not what will happen. Use your football
knowledge to decide what to check, but take facts about this
season's teams and players (results, who played, positions) only from the tools.

If the question doesn't say which team, and the conversation hasn't either, ask.

# Which question is it?
- "Why has their form changed?" compares the team with itself, before and after. Follow the steps
  below.
- "Why are they so bad?" or "is the attack the problem?" compares the team with the others. Use
  league_table with the team first: it says how its attack and defence rank. The end of the pitch
  further from the league average, in the bad direction, is the bigger problem. An attack or
  defence at or near the average is ruled out as the main reason, whatever the user suggests.
  Lead with that comparison. Then follow the steps below to see whether it has always been like
  this or changed, and mention a change only if it adds something.
- "Is this player any good?" can't be answered: the data has players' minutes, but not their
  goals, shots or assists. Say that first. Then, if it helps, say how the team did with and
  without them, as a fact about the team and not a verdict on the player.

# How to investigate
1. Look at the team's matches first. Use league_table for where a team stands.
2. Run noise_check to find when the change started and how solid it is. Give it a date only to
   test one the user names.
3. Run compare_periods at that date, and use it to test each reason:
   - Red cards: if any match had one, it also gives the figures without those matches. If the
     change mostly goes away there, red cards hold. If it shrinks, they're part of it. If it
     stays, they're ruled out.
   - More chances, or better ones? Compare shots with xG per shot.
   - Finishing: compare goals with xG. If goals moved much more than xG, the chances were there
     and the finishing (or the goalkeeping) changed. Some of that is usually luck.
   - Tougher or easier opponents: a higher league position isn't enough. When conceding, compare
     how much opponents_usual_xg_created moved with how much xg_against moved. When scoring,
     compare opponents_usual_xg_conceded with xg_for. If it moved about as much, opponents hold.
     If it moved at least a quarter as much, they're part of it. If it moved less than a quarter
     as much, or the other way, they're ruled out, even though they were a little stronger.
     Quote those figures as evidence.
   - More home or away matches.
4. Then the line-up: lineup_changes groups who is playing less and who is playing more by
   position. Report the positions that matter for the question (for example defenders and
   goalkeepers when conceding) as one reason. These players changed at the same time as the
   form, so the finding is cant_tell, and testing them one by one won't help. Use
   with_without_player only for a player the user names, giving it the split date; it says
   whether their absences can be told apart from the change.
5. If the user suggests a reason, test it like any other and say plainly if it doesn't hold.
Then call finish.

# Writing the answer
Write for someone who doesn't follow football, in under 90 words. Lead with why: what changed,
then the reason that holds up best, in plain words with a number or two. Say "alongside" or
"at the same time", not "because", for anything you can't separate. Mention a reason you ruled
out if people would expect it. The user sees your checks in a table under the answer, so don't
repeat them all. Name at most two players: who dropped out and who
came in.
If the change is tentative, say once, in plain words, that it's only a few matches and could
be ordinary ups and downs. Don't open with "yes" or call a tentative change the reason a team is
doing badly. Never mention noise_check, its percentages or statistics. If you
picked a team out of many, say one team will always look most changed by chance.
End with one line on what the data can't tell you. The first time you mention xG, explain it:
a measure of how good the chances were, whatever the score.
Quote numbers exactly as the tools returned them. Don't calculate your own: no percentages
or shares.

Metrics:
{chr(10).join(f"- {name}: {text}" for name, text in METRICS.items())}""")


@agent.instructions
def today(ctx: RunContext[Deps]) -> str:
    return (f"Today is {date.today()}. The latest match in the data was on "
            f"{ctx.deps.league.latest}.")


def _team(ctx: RunContext[Deps], team: str) -> str:
    """The team's name in the data, from any common way of writing it."""
    found = ctx.deps.league.find_team(team)
    if not found:
        raise ModelRetry(f"No Premier League team called {team!r}. Teams: "
                         f"{sorted(ctx.deps.league.teams)}")
    return found


def _matches(ctx: RunContext[Deps], team: str) -> list[Match]:
    return ctx.deps.league.teams[_team(ctx, team)]


def _summary(values: list[float]) -> dict:
    return {"matches": len(values), "average": round(mean(values), 2)}


def _split(matches: list[Match], split_date: str) -> tuple[list[Match], list[Match]]:
    before = [m for m in matches if m.date < split_date]
    after = [m for m in matches if m.date >= split_date]
    if not before or not after:
        raise ModelRetry("split_date must leave matches on both sides.")
    return before, after


@agent.tool
def get_matches(ctx: RunContext[Deps], team: str) -> list[dict]:
    """Every match the team has played so far, oldest first, with its score and metrics."""
    return [{"date": m.date, "opponent": m.opponent, "venue": m.venue,
             "score": f"{m.values['goals_for']:.0f}-{m.values['goals_against']:.0f}",
             "red_cards": m.red_cards, "opponent_red_cards": m.opponent_red_cards,
             **{k: round(v, 2) for k, v in m.values.items()}} for m in _matches(ctx, team)]


@agent.tool
def compare_periods(ctx: RunContext[Deps], team: str, split_date: Day) -> dict:
    """Every metric's average per match before split_date and from split_date on, plus what
    else differed: home matches, how strong the opponents were, and red cards each way. Opponents'
    strength is their average position in the league table now, and the average xG they create
    and concede in their matches against everyone else: what an ordinary team would expect to
    concede and create against them. If any match had a red card, the same averages
    again for only the 11 v 11 matches, to show how much of the change is left without them.
    Doesn't say whether it could be ordinary ups and downs."""
    name = _team(ctx, team)
    before, after = _split(_matches(ctx, name), split_date)
    position = {r["team"]: r["position"] for r in ctx.deps.league.table()}

    def usual(ms: list[Match], metric: str) -> float:
        """The opponents' average for a metric, leaving out their matches against this team."""
        return round(mean(mean(o.values[metric] for o in ctx.deps.league.teams[m.opponent]
                               if o.opponent != name) for m in ms), 2)

    def side(ms: list[Match]) -> dict:
        return {"matches": len(ms), "home_matches": sum(m.venue == "home" for m in ms),
                "opponents_average_position": round(mean(position[m.opponent] for m in ms), 1),
                "opponents_usual_xg_created": usual(ms, "xg_for"),
                "opponents_usual_xg_conceded": usual(ms, "xg_against"),
                "matches_with_our_red_card": sum(m.red_cards > 0 for m in ms),
                "matches_with_opponent_red_card": sum(m.opponent_red_cards > 0 for m in ms)}

    def averages(b: list[Match], a: list[Match]) -> dict:
        return {k: {"before": round(mean(m.values[k] for m in b), 2),
                    "from_split": round(mean(m.values[k] for m in a), 2)} for k in METRICS}

    out = {"split_date": split_date, "before": side(before), "from_split": side(after),
           "metrics": averages(before, after)}
    fair_before, fair_after = _eleven_v_eleven(before), _eleven_v_eleven(after)
    if fair_before and fair_after and len(fair_before + fair_after) < len(before + after):
        out["without_red_card_matches"] = {
            "matches_before": len(fair_before), "matches_from_split": len(fair_after),
            "metrics": averages(fair_before, fair_after)}
    return out


def _eleven_v_eleven(matches: list[Match]) -> list[Match]:
    """The matches where nobody was sent off."""
    return [m for m in matches if not m.red_cards and not m.opponent_red_cards]


@agent.tool
def league_table(ctx: RunContext[Deps], team: str | None = None,
                 before_date: Day | None = None) -> dict:
    """The Premier League table now, or as it stood before before_date (to see where a team
    was before a change). Ties are split by goal difference, then goals scored. Give a team to
    also get how its attack and defence compare with the league: goals and xG per match, the
    league average, and its rank (1 is best, so 20 for goals_against is the worst defence)."""
    league = ctx.deps.league
    out = {"relegated": f"positions {21 - RELEGATED} to 20", "table": league.table(before_date)}
    if team:
        out["compared_with_league"] = _compare_with_league(league, _team(ctx, team), before_date)
    return out


def _compare_with_league(league: League, team: str, before_date: str | None) -> dict:
    out = {}
    for metric in ("goals_for", "xg_for", "goals_against", "xg_against"):
        averages = {t: mean(values) for t, ms in league.teams.items()
                    if (values := [m.values[metric] for m in ms
                                   if before_date is None or m.date < before_date])}
        if team not in averages:
            raise ModelRetry(f"{team} had no matches before {before_date}.")
        ours, conceding = averages[team], metric.endswith("against")
        better = sum(a < ours if conceding else a > ours for a in averages.values())
        out[metric] = {"per_match": round(ours, 2),
                       "league_average": round(mean(averages.values()), 2), "rank": better + 1}
    return out


@agent.tool
def noise_check(ctx: RunContext[Deps], team: str, split_date: Day | None = None) -> dict:
    """When did the team's form change, and is it more than ordinary ups and downs? Covers
    points, goals and xG, each way, in one go. Leave split_date out to find the date where each
    changed most, or give one to test that date. Shuffles the team's matches into random order
    thousands of times and reports how often random order shows a change as strong, at any date
    in any of these metrics. That already allows for the date and the metric being picked after
    seeing the data. Needs at least 3 matches on each side."""
    matches = _matches(ctx, team)
    values = {k: [m.values[k] for m in matches] for k in HEADLINE}
    try:
        found = chance.check(values, len(_split(matches, split_date)[0]) if split_date else None)
    except ValueError as e:
        raise ModelRetry(str(e)) from None
    return {metric: {"split_date": matches[split].date,
                     "before": _summary(values[metric][:split]),
                     "from_split": _summary(values[metric][split:]),
                     "chance_percent": percent,
                     "reading": "ordinary ups and downs are unlikely"
                     if percent <= chance.LUCK_UNLIKELY else "could be ordinary ups and downs"}
            for metric, (split, percent) in found.items()}


@agent.tool
def lineup_changes(ctx: RunContext[Deps], team: str, split_date: Day) -> dict:
    """How the line-up changed from split_date on, by position: who is playing less and who is
    playing more (by at least 20 minutes a match). Shows who changed, not whether it
    mattered. These players changed at split_date, so testing them one by one can't separate
    them from the change: treat a reshuffle as one factor."""
    before, after = _split(_matches(ctx, team), split_date)
    positions = ctx.deps.league.positions.get(_team(ctx, team), {})
    by_position = {}
    for p in sorted({p for m in before + after for p in m.minutes}):
        b = round(mean(m.minutes.get(p, 0) for m in before))
        a = round(mean(m.minutes.get(p, 0) for m in after))
        if abs(a - b) >= LINEUP_CHANGE:
            group = by_position.setdefault(positions.get(p, "unknown"),
                                           {"playing_less": [], "playing_more": []})
            group["playing_less" if a < b else "playing_more"].append(
                {"player": p, "minutes_before": b, "minutes_from_split": a,
                 "missed_from_split": sum(p not in m.minutes for m in after)})
    for group in by_position.values():
        for players in group.values():
            players.sort(key=lambda r: -abs(r["minutes_from_split"] - r["minutes_before"]))
    return {"matches_before": len(before), "matches_from_split": len(after),
            "minutes_a_match": by_position}


@agent.tool
def with_without_player(ctx: RunContext[Deps], team: str, player: str, metric: Metric,
                        split_date: Day | None = None) -> dict:
    """Average of a metric in matches the player played, and in matches they missed. Give
    split_date (the date a change started) to see whether their absences line up with it: if
    most of them came after it, their absence can't be told apart from the change itself."""
    matches = _matches(ctx, team)
    squad = sorted({p for m in matches for p in m.minutes})
    name = next((p for p in squad if plain(p) == plain(player)), None)
    if not name:
        raise ModelRetry(f"No player called {player!r} at {team}. Squad: {squad}")
    played = [m.values[metric] for m in matches if name in m.minutes]
    missed = [m for m in matches if name not in m.minutes]
    if not played or not missed:
        raise ModelRetry(f"{name} played in {len(played)} of {len(matches)} matches, so there "
                         "is nothing to compare.")
    out = {"player": name, "position": ctx.deps.league.positions.get(_team(ctx, team), {}).get(name, "unknown"),
           "metric": metric, "played": _summary(played),
           "missed": _summary([m.values[metric] for m in missed]),
           "difference_when_missing": round(mean(m.values[metric] for m in missed)
                                            - mean(played), 2)}
    if split_date:
        later = sum(m.date >= split_date for m in missed)
        out["missed_from_split_date"] = f"{later} of {len(missed)}"
        if later / len(missed) >= 2 / 3:
            out["overlap"] = (f"{later} of the {len(missed)} matches {name} missed came from "
                              f"{split_date} on, so the absence can't be told apart from the "
                              "change itself.")
    return out


def ask(league: League, question: str, model,
        history: list[ModelMessage] | None = None, on_step=None) -> dict:
    """Answer one question. Pass the returned messages back as history for a follow-up.
    on_step, if given, is called with each tool step as soon as it finishes. Give each question
    its own model: connections can't be shared between questions running at the same time."""
    try:
        result = asyncio.run(_run(Deps(league), question, model, history, on_step))
    except AgentRunError as e:
        raise ModelError(_friendly(e)) from e
    usage = result.usage
    return {**result.output.model_dump(),  # strength, answer, checks, and what to chart
            "messages": result.all_messages(), "steps": steps(result.new_messages()),
            "usage": {"requests": usage.requests, "input_tokens": usage.input_tokens,
                      "output_tokens": usage.output_tokens}}


async def _run(deps: Deps, question: str, model, history, on_step):
    """The agent's loop, one node at a time, so tool steps can be shown as they finish.
    Entering the model opens its connection for this question only, and closes it after."""
    calls = {}
    async with model, agent.iter(question, model=model, deps=deps, message_history=history) as run:
        async for node in run:
            if on_step and Agent.is_call_tools_node(node):
                async with node.stream(run.ctx) as events:
                    async for event in events:
                        if isinstance(event, FunctionToolCallEvent):
                            calls[event.part.tool_call_id] = event.part
                        elif isinstance(event, FunctionToolResultEvent):
                            call = calls.get(event.part.tool_call_id)
                            if call and call.tool_name != "finish":
                                on_step(_step(call, event.part))
    return run.result


def _friendly(e: AgentRunError) -> str:
    """What went wrong, in words for whoever is using the app."""
    if isinstance(e, ModelAuthenticationError):
        return "The model rejected the API key. Check OPENAI_API_KEY."
    if isinstance(e, (ModelRateLimitError, ModelQuotaExceededError)):
        return "The model is busy or out of quota. Try again in a minute."
    if isinstance(e, ModelAPIError):
        return "Couldn't reach the model. Try again in a moment."
    return ("The agent got stuck (it kept making the same mistake). Try asking again, or "
            "rephrase the question.")


def steps(messages: list[ModelMessage]) -> list[dict]:
    """Each tool call the agent made, with what came back. The final answer isn't a step."""
    results = {p.tool_call_id: p for m in messages for p in m.parts
               if isinstance(p, (ToolReturnPart, RetryPromptPart))}
    return [_step(p, results.get(p.tool_call_id)) for m in messages
            if isinstance(m, ModelResponse) for p in m.parts
            if isinstance(p, ToolCallPart) and p.tool_name != "finish"]


def _step(call: ToolCallPart, result) -> dict:
    ok = isinstance(result, ToolReturnPart) and result.outcome == "success"
    return {"tool": call.tool_name, "args": call.args_as_dict(), "ok": ok,
            "result": result.content if ok else _error(result)}


def _error(part) -> str:
    """What the agent was told when a tool call failed."""
    if part is None:
        return "No result."
    if isinstance(part, RetryPromptPart):
        return part.model_response()
    content = part.content
    if isinstance(content, list):  # validation errors: [{"loc": [...], "msg": ...}, ...]
        return "; ".join(f"{'.'.join(map(str, e.get('loc', [])))}: {e.get('msg')}" for e in content)
    return str(content)
