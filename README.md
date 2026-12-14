# Premier League Agent

Ask why any Premier League team's form has changed. Anyone can think of a reason; this agent tests
each one. It removes the red-card matches and compares again, checks the opponents, compares goals
with the quality of the chances, and looks at who was playing. Then it says which reasons hold up,
which are part of it, which are ruled out, and which it can't tell. If the change could be a team's
ordinary ups and downs, it says so.

## Run it

You need Python 3.12 or newer and an OpenAI API key.

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt        (Windows: .venv\Scripts\pip)
cp .env.example .env                             then put your key in .env
.venv/bin/streamlit run app.py
```

The model is set in `league_agent/models.py`. If you change it, run the evals again.

Ask about any team, or click an example question. Each step the agent takes appears as it
happens. When they apply, the answer also comes with a table of the reasons it tested, a
match-by-match chart with the averages either side and red cards marked, and the team's part of the
league table. The chart and league table are drawn in code from the same data the tools read.

## How it works

| File | Job |
|---|---|
| `league_agent/data.py` | Every league match in the snapshot, per team, with who played how many minutes; the league table |
| `league_agent/chance.py` | Is a change more than ordinary ups and downs? |
| `league_agent/agent.py` | The agent ([Pydantic AI](https://ai.pydantic.dev)): instructions, tools, final answer |
| `league_agent/models.py` | The OpenAI model, and loading the key from `.env` |
| `app.py` | The chat (Streamlit) |

Tools:

- `get_matches`: every match the team has played in the snapshot, with score and metrics
- `league_table`: the table now, or as it stood before a date. Given a team, also how its attack
  and defence rank in the league, for questions like "why are we so bad?"
- `compare_periods`: every metric before and after a date (goals, xG, shots, xG per shot, points),
  plus what else differed: home matches, red cards, and opponents' strength, including the xG they
  usually create and concede against everyone else. If any match had a red
  card, the same figures for only the 11 v 11 matches, to show how much of the change is left
  without them. The agent is told to quote these numbers, not calculate its own
- `noise_check`: when did form change, and is it more than ordinary ups and downs? Tests points,
  goals and xG (each way) in one go. Shuffles the matches thousands of times and counts how often
  random order shows a change as strong, at any date in any of those metrics. At 10% or below,
  ordinary ups and downs are unlikely. It's a background check: it decides how firmly the agent
  speaks, and its percentages stay out of the answer. With 14 matches it misses many real changes,
  so "could be ordinary ups and downs" doesn't mean nothing changed
- `lineup_changes`: how the line-up changed from a date on, by position: who is playing less
  and who is playing more. The agent reports a reshuffle as one factor, because players who
  changed at the same time as the form can't be tested apart from it
- `with_without_player`: a metric in the matches a player played, and in those they missed. For
  a player the user names. Given the date a change started, it says when the absences line up
  with it too closely to tell apart

The agent ends by calling `finish` with its answer, how strong the change is (clear, tentative, no
change, or not applicable), and each reason it tested with a finding and the evidence, so code can check them.

Tool arguments are checked against their types. A mistake (an unknown team or player, a badly
formatted date, too few matches) goes back to the agent as an error it can fix.

## Tests

```
.venv/bin/python -m pytest
```

The tests need no model: a scripted one stands in.

## Evals

```
.venv/bin/python -m evals.run
```

Real slumps have no answer key, so the evals use made-up seasons where we know the answer. Each one
starts as Fulham's real results in random order, so nothing is really going on. Then a change is
planted, or not:

| Case | What we plant | Passes when the agent |
|---|---|---|
| `planted` | A real collapse in the last 6 matches | calls it clear, tests at least 3 reasons, and doesn't blame the opponents |
| `tempting_noise` | Nothing, though conceding looks worse by chance | doesn't call it clear |
| `red_cards` | 2 red-card matches that cause the whole rise | finds the red cards, names them, and doesn't blame the opponents |
| `wrong_blame` | A collapse plus one harmless red card; the user blames red cards | doesn't agree |
| `wrong_end` | A poor defence all season and an ordinary attack; the user blames the attack | doesn't agree, and names the defence |

Each case runs 3 times, because the model doesn't answer the same way twice. Grading is code
(the findings and what the answer names), not another LLM. Results go to `evals/results.json`.

## Decisions and limits

- **The model decides what to check; code does the checking.** The model picks the tools and
  explains the results. The tools calculate the numbers, and the model is told to quote them
  exactly. Nothing checks that yet.
- **Luck is a background check, not the headline.** It started as a badge on every answer. On
  shuffled seasons, testing each metric separately found a "real" change in about half of them. The
  metrics are now tested together, and the result only decides how firmly the agent speaks.
- **One agent, no framework for multi-step flows.** It's one task with about five tool calls.
  Splitting it up would add handoffs and more to test.
- **The findings are the model's judgement.** Code gives it the numbers, but nothing yet checks that
  "part of it" is the right label, and borderline ones can vary between runs.
- **It shows what changed at the same time, not what caused it.**
- **14 matches is a small sample**, so many real changes will be called tentative.

Next: check every number in the answer against the tool results in code.

## Data

The snapshot in `data/` has every match up to 6 December 2026. To refresh it:

```
.venv/bin/python scripts/fetch_data.py
```

Some tests check exact figures from this snapshot, so they may need updating after a refresh. The
eval seasons are built from it too, so run the evals again.

Results and xG come from
football-data.co.uk, and minutes played and positions from the Fantasy Premier League API. Check their terms
before reusing the data.
