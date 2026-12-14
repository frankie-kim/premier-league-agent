"""Ask why any Premier League team's form has changed.

    streamlit run app.py
"""
import logging

import altair as alt
import pandas as pd
import streamlit as st

from league_agent import agent
from league_agent.data import RELEGATED, League
from league_agent.models import ModelError, openai

FINDINGS = {  # no-break spaces, so the column doesn't wrap
    "holds": "✅\u00a0Holds\u00a0up", "part_of_it": "🟡\u00a0Part\u00a0of\u00a0it",
    "ruled_out": "❌\u00a0Ruled\u00a0out", "cant_tell": "⚪\u00a0Can't\u00a0tell"}
STEPS = {"get_matches": "Looked at every match",
         "league_table": "Checked the league table",
         "compare_periods": "Compared before and after",
         "noise_check": "Checked it against ordinary ups and downs",
         "lineup_changes": "Checked who played less and more",
         "with_without_player": "Compared with and without a player"}
LABELS = {  # metric: (what it measures, short axis label)
    "xg_for": ("quality of chances created (xG)", "xG created"),
    "xg_against": ("quality of chances conceded (xG)", "xG conceded"),
    "goals_for": ("goals scored", "Goals scored"),
    "goals_against": ("goals conceded", "Goals conceded"),
    "points": ("points won", "Points"),
    "shots_for": ("shots taken", "Shots taken"),
    "shots_against": ("shots faced", "Shots faced"),
    "xg_per_shot_for": ("quality of each shot taken (xG per shot)", "xG per shot"),
    "xg_per_shot_against": ("quality of each shot faced (xG per shot)", "xG per shot faced")}
RED_CARDS = {"No red card": "#4b5563", "Player sent off": "#dc2626",
             "Opponent sent off": "#f59e0b"}
EXAMPLES = ["Why have Man United been conceding so much lately?",
            "How likely is it that Man United get relegated?",
            "Why have Brighton stopped scoring?"]

st.set_page_config("Premier League Agent", "⚽")


@st.cache_resource
def load_league() -> League:
    return League()


def show(step: dict) -> None:
    """One tool call, in plain words."""
    args = ", ".join(str(v) for v in step["args"].values() if v is not None)
    line = STEPS.get(step["tool"], step["tool"]) + (f" ({args})" if args else "")
    st.markdown(f"{'✅' if step['ok'] else '🚫'} {line}")
    if not step["ok"]:
        st.caption(f"Error sent back to the agent: {step['result']}")


def chart(league: League, team: str, metric: str, split_date: str, clear: bool) -> alt.Chart:
    """The metric match by match, with the date the agent compared at and the average either
    side. Drawn from the same data the agent's tools read, so it can't disagree with the answer.
    When the agent says the change is tentative, the chart says so too."""
    rows = pd.DataFrame([{"date": m.date, "value": round(m.values[metric], 2),
                          "match": f"{m.venue} v {m.opponent}, "
                                   f"{m.values['goals_for']:.0f}-{m.values['goals_against']:.0f}",
                          "red_card": "Player sent off" if m.red_cards
                          else "Opponent sent off" if m.opponent_red_cards else "No red card"}
                         for m in league.teams[team]])
    rows["date"] = pd.to_datetime(rows["date"])
    split = pd.Timestamp(split_date)
    rows["after"] = rows["date"] >= split
    means = rows.groupby("after").agg(start=("date", "min"), end=("date", "max"),
                                      value=("value", "mean")).reset_index()
    means["label"] = means["value"].map(lambda v: f"average {v:.2f}")
    before, after = means["value"]
    what, axis = LABELS[metric]
    moved = f"{what} {'rose' if after > before else 'fell'} from {before:.2f} to {after:.2f} a match"
    title = alt.TitleParams(
        f"{team}: {moved}" if clear else f"{team}: {moved}, but it's only a few matches",
        subtitle=f"Each dot is one match. The change starts on {split:%d %b}." if clear else
        f"Each dot is one match. The line marks the biggest shift, on {split:%d %b}. "
        "It could be ordinary ups and downs.", anchor="start")

    x = alt.X("date:T", title=None, axis=alt.Axis(format="%d %b"))
    y = alt.Y("value:Q", title=axis)
    cards = [c for c in RED_CARDS if c in set(rows["red_card"])]
    colour = alt.Color("red_card:N", title=None,
                       scale=alt.Scale(domain=cards, range=[RED_CARDS[c] for c in cards]),
                       legend=alt.Legend(orient="bottom") if len(cards) > 1 else None)
    line = alt.Chart(rows).mark_line(color="#9ca3af").encode(x=x, y=y)
    points = alt.Chart(rows).mark_circle(size=70).encode(
        x=x, y=y, color=colour, tooltip=["match", alt.Tooltip("value:Q", title=axis)])
    average = alt.Chart(means).mark_rule(strokeDash=[5, 4], color="#2563eb").encode(
        x="start:T", x2="end:T", y="value:Q")
    average_label = alt.Chart(means).mark_text(align="left", dy=-8, color="#2563eb").encode(
        x="start:T", y="value:Q", text="label:N")
    marker = pd.DataFrame({"date": [split], "label": ["change starts" if clear else "biggest shift"]})
    start = alt.Chart(marker).mark_rule(color="#2563eb").encode(x="date:T")
    start_label = alt.Chart(marker).mark_text(align="left", dx=4, baseline="top", y=0,
                                              color="#2563eb").encode(x="date:T", text="label:N")
    return (line + points + average + average_label + start + start_label).properties(
        height=260, title=title)


def table_excerpt(league: League, team: str):
    """The team's row in the table, with two rows either side."""
    table = league.table()
    i = next(r["position"] for r in table if r["team"] == team) - 1
    lo = max(0, min(i - 2, len(table) - 5))
    rows = pd.DataFrame(table[lo:lo + 5]).set_index("position")
    rows = rows[["team", "played", "won", "drawn", "lost", "goal_difference", "points"]]
    rows.columns = ["Team", "P", "W", "D", "L", "GD", "Pts"]

    def style(row):
        colour = "background-color: #fde8e8;" if row.name > len(table) - RELEGATED else ""
        weight = "font-weight: bold;" if row["Team"] == team else ""
        return [colour + weight] * len(row)
    return rows.style.apply(style, axis=1)


def split_date(item: dict, team: str, league: League) -> str | None:
    """The date the agent compared before and after, or the one noise_check found."""
    steps = [s for s in item["steps"]
             if s["ok"] and league.find_team(s["args"].get("team") or "") == team]
    compared = [s["result"]["split_date"] for s in steps if s["tool"] == "compare_periods"]
    noise = [s["result"][item["metric"]]["split_date"] for s in steps
             if s["tool"] == "noise_check" and item["metric"] in s["result"]]
    return (compared or noise or [None])[-1]


def evidence(item: dict, league: League) -> None:
    """The reasons the agent tested, and pictures built from its own tool results."""
    if item["checks"]:
        st.markdown("**What I tested**")
        st.table(pd.DataFrame([{"Possible reason": c["reason"], "Finding": FINDINGS[c["finding"]],
                                "Evidence": c["evidence"]} for c in item["checks"]])
                 .set_index("Possible reason"))
    team = league.find_team(item["team"] or "")
    if team and item["metric"] and (date := split_date(item, team, league)):
        st.altair_chart(chart(league, team, item["metric"], date, item["strength"] == "clear"),
                        width="stretch")
    if not team:  # e.g. only the table was checked: use the team the answer names
        team = next((t for t in league.teams if t in item["text"]), None)
    if team and any(s["tool"] == "league_table" and s["ok"] for s in item["steps"]):
        st.dataframe(table_excerpt(league, team), width="stretch")
        st.caption(f"Shaded: the bottom {RELEGATED}, relegated at the end of the season. "
                   f"Matches up to {league.latest}.")


def reset() -> None:
    st.session_state.update(chat=[], history=None)


if "chat" not in st.session_state:
    reset()
s = st.session_state
league = load_league()

with st.sidebar:
    st.title("⚽ Premier League Agent")
    st.caption("Ask why any Premier League team's form has changed. The agent tests each possible "
               "reason against the data, and tells you which ones hold up.")
    st.button("New conversation", on_click=reset, width="stretch")

question = st.chat_input("Ask about any team, for example: why have Arsenal been winning so much?")
st.subheader("Ask about any Premier League team")
if not s.chat:
    st.caption("Try one of these:")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            question = example

for item in s.chat:
    with st.chat_message(item["role"]):
        st.markdown(item["text"])
        if steps := item.get("steps"):
            evidence(item, league)
            with st.expander(f"How I got there ({len(steps)} step{'s' * (len(steps) != 1)})"):
                for step in steps:
                    show(step)
                    if step["ok"]:
                        st.json(step["result"], expanded=False)

if question:
    s.chat.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.status("Looking at the data...", expanded=True) as status:
        try:
            reply = agent.ask(league, question, openai(), s.history, on_step=show)
        except Exception as e:  # never show a traceback in the demo; log it instead
            if not isinstance(e, ModelError):
                logging.exception("Unexpected error")
            status.update(label="Something went wrong", state="error")
            st.error(str(e) if isinstance(e, ModelError)
                     else "Something unexpected went wrong. Try asking again.")
            st.stop()
    s.history = reply["messages"]
    s.chat.append({"role": "assistant", "text": reply["answer"],
                   **{k: reply[k] for k in ("strength", "checks", "team", "metric", "steps")}})
    st.rerun()
