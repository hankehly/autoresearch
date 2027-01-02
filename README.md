# Autoresearch: a fake town's electricity use

The smallest working version of an agent research loop, with guards against overfitting.

A task is one thing to predict, and it is a folder. The made-up town is the first task,
`tasks/town`. Every command is told which task it works on, with `--task tasks/town`: there is
no default (`docs/adr/0004-a-task-is-a-folder-in-one-repo.md`). A task's folder may also sit
outside this repo. The second task, `tasks/tepco`, is each day's peak electricity demand in
the Tokyo area, from published files. It is set up and its baseline is scored, and no
batch has been run on it yet (`tasks/tepco/README.md`).

    tasks/      one folder per task
      town/     the made-up town:
        task.toml  the task's settings: the target column (load), its unit (MWh), the
                   lengths of the holdout, validation and practice periods (6, 12 and 12
                   months) and the reveal lag (1 day). A folder is a task when it has one
        agent/  what this task's agent is shown: program.md (the town's brief: what is
                predicted, and with what data), model.py (the champion), ledger.tsv (the
                agent's copy of the ledger)
        state/  what the loop writes as the research runs:
                as_of.txt   the as-of date: one month, the last one the research may use. Only
                            `loop.py` reads it, and only `loop.py advance` and `loop.py reset`
                            write it
                ledger.tsv  the full ledger, validation MAEs included; the agent never sees it
                period_lengths.json  the period lengths the ledger was started under. The
                            loop refuses other lengths until `loop.py reset`
                history/    every model the agent wrote, plus Claude Code's whole response for
                            the turn (the reply and the cost, or the errors if the run failed)
        data/   not in git; `uv run tasks/town/scripts/make_data.py --task tasks/town` builds it:
                store/   the data store: one folder per month, month=2023-01/part.parquet
                         (date, temp_forecast, load). Each sandbox is shown some of these
                         folders, read-only, and those are the only months it can see
                future/  a pretend future, 2023-01 to 2042-12, that only ingest.py reads
        scripts/  the town's own programs, outside the main loop. They may import the
                  framework; the framework imports nothing from a task:
                  make_data.py   rebuilds the fake town (seeded, so you get the same data)
                  ingest.py      lets time pass: moves months from the pretend future into the store
                  answer_key.py  the recipe that made the data, as a model: about the best possible MAE
                  loop_sim.py    simulates whole batches of 300 ideas, in one batch or over 12
                                 batches with advances, and checks every keep against the truth
                  bundle_sim.py  tests whether small changes add up when submitted together
                  research_sim.py  simulates today's challenger loop, the same with a reset, and the loop before #60
                                 over thousands of turns, and checks every decision against the truth
                  compare_settings.py  applies issue #71's or #74's decision rule to research_sim.py's batches
                  detect_sim.py  measures how small a drop in MAE the judge reliably detects, and
                                 checks detect.py's estimate of it
                  linked_sim.py  compares ways of judging when one week's result is linked to the next's
      tepco/    each day's peak electricity demand in the Tokyo area:
        task.toml  its settings: the target column (peak), its unit (GW), periods of
                   6, 24 and 12 months and a reveal lag of 2 days
        README.md  how its store is built, what each column holds, where the data
                   comes from, and its first results
        agent/  what this task's agent is shown:
                  program.md  the task's brief
                  model.py    the champion: the baseline, the average of the last 7
                              peaks a model knows, until an idea is kept
        state/  as_of.txt, the as-of date. The record starts empty: the loop writes
                the ledgers and history/ with the first turn
        data/   not in git; `uv run tasks/tepco/scripts/fetch.py --task tasks/tepco` builds it:
                store/      the data store, month=2021-04/part.parquet onward (date, peak,
                            seven weather forecasts, holiday, and the day
                            before's temperatures, humidity and holiday)
                reference/  TEPCO's own forecast of each day's peak, kept outside the
                            store so that no sandbox is shown it
                downloads/  the files as they were downloaded, so none is asked for twice
        scripts/
                  fetch.py   downloads TEPCO's hourly values, Open-Meteo's earlier
                             forecasts and the list of public holidays, and adds every
                             whole month the store lacks
                  check.py   the by-hand check: checks the store, measures the champion's
                             MAE on the practice period, and prints the MAE of TEPCO's
                             own forecast on the same days
    agent/      what every task's agent is shown: practice.py (measures a change on the practice
                period, and shows a crash) and rules.md (the loop's rules: the agent's files,
                how it is judged, the steps of a turn). Each turn the loop puts the rules
                into the task's brief, where its `{rules}` line is, and fills in the dates,
                and writes the settings practice.py needs beside it, as settings.json
    judge/      the frozen judge. It works out the four periods from the as-of date, which
                it is told with every question (`--as-of 2025-12`). Of a task it reads the
                settings and the data store, and nothing else
    detect.py   by hand, before a batch: estimates from the practice period how small a drop in
                MAE a task's judge can reliably detect. It writes nothing and uses no try
    settings.py the task's settings file, task.toml: it reads it, and stops with one line
                if a setting is missing, misspelt or of the wrong kind
    store.py    the data store's functions: where a task's store is, list months, read
                months, write a month. The loop, the judge and a task's scripts reach the data
                only through them
    loop.py     each turn: fresh workspace -> fresh agent makes one change -> the loop
                measures it against the challenger on the practice period -> new challenger
                or dropped -> ledgers. And by hand, confirm: the judge compares the challenger
                with the champion on the validation period -> kept or thrown away -> ledgers
    ledger.py   the two ledgers' formats, the ten verdicts and what each one means, and the
                questions the loop asks of the ledger: the champion, the challenger, the newest
                turn, the next confirmation's number, the try count
    docker/     the two sandboxes and the proxy (Docker images), see "Isolation" below:
                model-sandbox  where judge.py runs model.py: no internet, and nothing from your
                               Mac but model.py and the months before the ones being scored
                agent-sandbox  where the agent works: it sees only the turn's workspace and
                               the months up to the end of the practice period
                agent-proxy    the agent sandbox's only way out: it lets through Claude's API alone
    tests/      the tests (pytest). `uv run pytest` runs them all, in about 3.5 minutes:
                conftest.py        what the test files share: the Docker images, and for each test
                                   file a temporary task folder with its own data store and
                                   as-of date, so tasks/town is never touched
                test_task.py       proves every command stops if it is told no task or a
                                   broken settings file, that the two files of the brief make
                                   the brief we last read, and that the framework
                                   imports nothing from a task (about 10 seconds)
                test_settings.py   proves the settings reach every place: the town under
                                   another target name gets the town's MAE, the judge and
                                   practice.py agree under other lengths, the loop refuses
                                   a ledger's changed lengths, and under a reveal lag of 2
                                   a model is handed no day sooner than two days before
                                   the one it predicts, and finds none in its files
                                   (about 1.5 minutes)
                test_periods.py    proves the judge counts the periods back from the as-of date
                                   it is told, for the town's lengths and others, from dates
                                   typed into the test (under a second; it passes with Docker
                                   stopped)
                test_margin.py     proves the judge's verdict, a t-test on 6 blocks of weeks,
                                   against scipy and numbers worked out by hand, from errors
                                   made up in the test (about a second; it passes with Docker stopped)
                test_detect.py     proves the estimate of the smallest drop in MAE the judge
                                   detects, from errors made up in the test (about 3 seconds;
                                   it passes with Docker stopped)
                test_sandboxes.py  proves the isolation holds (about 30 seconds)
                test_ledger.py     proves the ledger's rules from rows typed into the test: what
                                   each verdict means, and that old tries count for less after
                                   an advance (under a second; it passes with Docker stopped)
                test_loop.py       proves each kind of turn is logged as promised (about 1 minute)
                test_confirm.py    proves confirm keeps or throws away the challenger, spends
                                   exactly one try even when cut short, refuses without
                                   writing anything, and is the only command that asks about
                                   the validation period (about 30 seconds)
                test_as_of.py      proves the periods follow the as-of date, that an advance
                                   moves them, and that no date is written into the code (about 1 minute)
                test_store.py      proves the store holds the same days as ever, and that only
                                   ingest.py adds months (about 30 seconds)
                test_size.py       measures a model's MAE on a 20-year, 303-column store (about 30 seconds)
                test_pins.py       proves the Mac and both sandboxes install the same
                                   versions of their packages (under a second)
                test_tepco.py      proves the TEPCO task's fetch script reads TEPCO's two
                                   file layouts and builds its store a whole month at a
                                   time, from made-up files with no network, and that its
                                   check refuses a store with a day missing (about 2 seconds)
    .github/    GitHub runs the tests and the code checks on every pull request and every push to main
    docs/       the diagrams below; the notes CLAUDE.md points to (how-it-works.md,
                findings.md, open-threads.md, working-notes.md, research.md); and adr/:
                why the periods stay fixed between advances, why old tries count for less
                after one, why practice.py holds a copy of the judge's rules, and why a
                task is a folder in this one repo

## One turn of the loop

![One turn: the agent's files are copied to a throwaway workspace with the challenger as model.py, the agent changes model.py and replies, the loop measures the candidate against the challenger on the practice period, a candidate whose win share over the practice bootstrap resamples is at least challenge_pct (90%) becomes the new challenger and otherwise the challenger stays, every outcome is written to the full ledger, and the next turn's agent reads a copy without the validation columns. No turn reads the validation or holdout period or changes the champion](docs/research-loop.drawio.png)

The diagram is a `.drawio.png`: it displays as an image and also opens for editing in draw.io.
A turn explores (`docs/adr/0005`): it builds a challenger on the practice period only. No
turn goes to the judge on the validation period, and no turn changes the champion.

## Confirming the challenger

When the challenger has collected enough ideas, the researcher runs
`uv run loop.py confirm --task tasks/town` by hand. No agent starts. The judge compares the
challenger with the champion on the validation period, at the confidence level the try count
sets (see "The keep rule"). Each confirmation spends exactly one try.

| What the judge finds | Verdict | The champion | The challenger |
|---|---|---|---|
| The challenger's MAE change plus its margin of error is below zero | `KEPT` | Becomes the challenger | Stays as it is |
| It falls short | `thrown away` | Unchanged | Stays as it is, so exploring carries on from it |
| A model fails in the judge's run | `crashed` | Unchanged | Stays as it is |

`confirm` writes two rows that share a number in the `confirmation` column: a `started` row,
written to disk before the judge is asked, and the outcome row after it. The `started` row is
the try, so a confirmation that crashes or is cut short with Ctrl-C still costs one, and it is
never taken back.

`confirm` writes nothing, and spends no try, when:

| Case | What it says |
|---|---|
| The task has no ledger | There is nothing to confirm |
| A model file is not the model the ledger names | The `cp` that puts it back |
| The challenger's contents are the champion's | `The challenger is the champion (turn N): nothing to confirm.` |
| The same challenger and champion were already started under this as-of date, even if that confirmation crashed | Explore for a new challenger, or advance the as-of date |
| Docker is not running, or the model sandbox's image is missing | The setup is not ready |

## Who sees which months

No period is written into the code as dates. One file in the task's folder, `state/as_of.txt`,
holds one month: the as-of date, the last month the research may use. The judge counts the
four periods back from it (`uv run judge/judge.py periods --as-of 2025-12 --task tasks/town`
prints them):

    period      rule                                    as-of date 2025-12   as-of date 2026-06
    holdout     the 6 months ending at the as-of date   2025-07 to 2025-12   2026-01 to 2026-06
    validation  the 24 months before that               2023-07 to 2025-06   2024-01 to 2025-12
    practice    the 12 months before that               2022-07 to 2023-06   2023-01 to 2023-12
    training    every earlier month in the store        2022-01 to 2022-06   2022-01 to 2022-12

The agent has the training and practice periods. It never sees the validation period, where
the judge decides what is kept, and the holdout MAE is measured once, at the end. The
three lengths are the task's settings, in its `task.toml`: the table shows the town's. They
stay fixed for a ledger: to change them, `loop.py reset` and start again.

A task also says when a day's answer is known, with its reveal lag, in days. When a model
predicts a day, the newest day in its history is that many days before.

| Reveal lag | Predicting 2026-12-09, the model's history ends | Fits |
|---|---|---|
| 1, the town's | 2026-12-08 | A prediction made once the day before is over |
| 2, the TEPCO task's | 2026-12-07 | A prediction finished during the day before, whose own answer does not exist yet |

The judge and `practice.py` both follow it, and a day held back is not in the model sandbox
at all: not in a message, and not in a file. A judge that reveals a day too
soon flatters every idea built on recent answers: the town's 7-day average has an MAE of 5.78
MWh on the validation period under a lag of 1, and of 6.02 under a lag of 2.

The judge never reads `state/as_of.txt`. `loop.py` reads it and tells the judge the date with
every question, and so does a person who runs the judge by hand: every command but `bar`
needs `--as-of`, and every command needs `--task`. So the judge can be asked about any as-of
date the task's store reaches.

Every MAE is measured walking forward a month at a time: the model is trained on everything before
the month, then predicts each day of it. So with the as-of date 2025-12, 2024-07 is
predicted from 18 months of history and 2025-06 from 29.

Real data keeps arriving, so the town has a pretend clock:
`uv run tasks/town/scripts/ingest.py --through 2026-06 --task tasks/town` moves the months up to 2026-06
from the town's `data/future/` into its store, whole months only, and never changes a month
already there. In a real project the job that builds the data does this.

Months that arrive move nothing by themselves. The periods stay where they are, and no
sandbox is shown a month after the as-of date, until a person runs
`uv run loop.py advance --task tasks/town` between batches. That moves the as-of date to the store's newest month, so all four periods
move forward by the same number of months. With `--to MONTH` it moves to that month instead,
one the store holds, and leaves the later months for later advances. It first measures the champion on the new practice
period, then writes the new date and adds one `advanced` row to the ledgers.
It changes no model and measures nothing on the validation or holdout period.

Only judging an idea measures the validation period (`docs/adr/0005`). `docs/how-it-works.md`
has the table of what each command measures.

The periods must not move while ideas are being judged: the keep rule counts tries against
one validation period and compares each idea with a champion measured on it
(`docs/adr/0001-periods-frozen-at-an-as-of-date.md`). MAEs from before and after an
advance come from different months, so every ledger row records its as-of date.

![The same rule at five moments: months that arrive move no period, and advances of 6, 1 and 5 months move all four periods forward while the training period grows](docs/periods.drawio.png)

## Run it

Needs Docker Desktop (running), Claude Code and [uv](https://docs.astral.sh/uv/).

    uv sync                           # once: Python 3.12 and the locked packages, into .venv
    uv run tasks/town/scripts/make_data.py --task tasks/town   # once: build the town's data/ (the same days every time; it is not in git)
    uv run loop.py build              # build the Docker images (explore, confirm, advance and holdout also do this first)
    uv run pytest                     # run every test (about 3.5 minutes; no login token, and tasks/town is not touched)
    uv run pytest -k proxy            # or only the tests with "proxy" in their names
    uv run pre-commit install         # once: before each commit, stop it if it holds a secret (see Code checks)
    claude setup-token                # once: a login token the agent sandbox can use
    export CLAUDE_CODE_OAUTH_TOKEN=<the token it prints>
    uv run loop.py explore 5 --task tasks/town # five agent turns that build up the challenger
    uv run loop.py confirm --task tasks/town   # by hand: judge the challenger against the champion (one try)
    uv run loop.py holdout --task tasks/town   # measure the holdout MAE once, at the end
    uv run tasks/town/scripts/ingest.py --through 2026-06 --task tasks/town   # later: new months arrive in the store
    uv run loop.py advance --task tasks/town   # by hand, between batches: move the as-of date to the store's newest month
    uv run loop.py advance --to 2026-03 --task tasks/town   # or only as far as a month the store holds
    uv run loop.py reset --task tasks/town     # start over from the baseline, at the as-of date the research started under
    uv run tasks/town/scripts/loop_sim.py           # simulated batches of 300 ideas, no agent needed (about 5 minutes)
    uv run tasks/town/scripts/loop_sim.py advance   # the same 300 ideas over 12 batches with advances (about 16 minutes)
    uv run tasks/town/scripts/bundle_sim.py         # whether ten small changes add up when submitted together (about 30 seconds)
    uv run tasks/town/scripts/research_sim.py run --out scratch/FOLDER --turns 100 --seeds 2 --towns 10   # the research simulator's smoke test (about 10 seconds)
    uv run tasks/town/scripts/detect_sim.py --out scratch/FOLDER --towns 20 --series 100   # how small a drop in MAE the judge detects, at a tiny size (about 5 seconds)
    uv run tasks/town/scripts/linked_sim.py --out scratch/FOLDER --series 2000   # which ways of judging are safe when weeks are linked, at a tiny size (about 8 seconds)
    uv run detect.py CHAMPION.py OTHER.py --task tasks/tepco   # the same, estimated for a real task from its practice period (about 10 seconds)
    uv run tasks/tepco/scripts/fetch.py --task tasks/tepco   # build the TEPCO task's store from published files, or add the months that have ended since (about 60 downloads the first time)
    uv run tasks/tepco/scripts/check.py --task tasks/tepco   # check the TEPCO task by hand: its store, and its champion's practice MAE beside TEPCO's own forecast's (about 10 seconds)

Every command that works on a task stops with one line if `--task` is left out, or names a
folder that is not there. `build` and the simulations work on no task: the simulations
are the town's own, in its `scripts/` folder, and make their own towns.

The town is for development: it starts with no ledger, and no run of it is kept in git. What
a run on it teaches goes into `docs/findings.md`. `uv run loop.py reset --task tasks/town`
clears a run's ledgers and history. The agent is Claude Sonnet via `claude -p`; change the
model in loop.py.

## Code checks

The tests run the code. These checks only read it, so they take seconds. GitHub runs them on
every pull request, next to the tests; the rule lists are in `pyproject.toml`.

| Check | Command | What it stops |
|---|---|---|
| Ruff lint | `uv run ruff check` (add `--fix` to repair what it can) | Likely mistakes, such as an unused import; a function with no return type or no docstring |
| Ruff format | `uv run ruff format` | Any layout but the formatter's, 100 characters wide |
| Pyright | `uv run pyright` | A value used as the wrong type, such as one that may be None |
| zizmor and actionlint | In `.github/workflows/ci.yml` | Unsafe settings and mistakes in the workflow file |
| hadolint | In `.github/workflows/ci.yml` | Common Dockerfile mistakes |
| gitleaks | By itself, before each commit | A commit that holds a secret, such as the login token in `.env` |

Ruff and pyright skip each task's `agent/model.py` and `state/history/`. The agent writes those
files, and its ideas are judged on their MAEs alone.

Gitleaks is the one check that runs on your Mac only, because a secret must be stopped before
it leaves. Git doesn't share hooks between checkouts, so `uv run pre-commit install` switches
it on once in each fresh checkout.

## The example run (MAE in MWh per day; lower is better)

The town's first run, from before exploration and confirmation were split (issue #60). Its
ledger and history were reset on 2026-12-13 and are in git at commit `addd403`:
`git show addd403:tasks/town/state/ledger.tsv`. Each turn below was judged on the
validation period by itself, so each was a try.

                                                  practice year      validation year
    turn  idea                                    MAE    won     MAE    won    needed  verdict              holdout
    0     average of the last 7 days              5.66   -       5.78   -      -       start                5.82
    1     weekday + heating/cooling regression    3.04   100%    2.92   100%   95%     KEPT                 2.75
    2     model log(load) instead of load         3.03   66%     2.94   10%    97.5%   thrown away
    3     add yesterday's temperatures            2.88   99.9%   2.89   68%    98.3%   thrown away
    4     move thresholds to 18 / 22 C            3.01   66%     2.98   9%     98.8%   thrown away
    5     correct with yesterday's error          3.04   19%     2.91   62%    99%     thrown away
    6     add yearly sine/cosine terms            3.09   10%     2.92   29%    99.2%   thrown away
    7     fit by least absolute deviations        -      -       -      -      -       dropped on practice
    8     add squared heating/cooling degrees     3.21   2%      -      -      -       dropped on practice
          answer key (not part of the run)                       2.83                                       2.77

This run was judged by the rule before issue #86: a win share on a validation period of 12
months (`docs/adr/0006`). Every row was measured under the as-of date 2025-12: the practice period is 2023-07 to
2024-06, the validation period 2024-07 to 2025-06 and the holdout period 2025-07 to 2025-12.
"Won" is the win share: the share of 10,000 bootstrap resamples of the year's weeks in which
the idea had a lower MAE than the champion of the time. The practice columns were measured
afterwards, for turns 0-6.
The answer key is the recipe that made the data, which a real project doesn't have. The
loop never runs it; `tasks/town/scripts/loop_sim.py` prints its MAEs, and
`uv run judge/judge.py score val tasks/town/scripts/answer_key.py --as-of 2025-12 --task tasks/town` gave the same while
the validation period was 12 months.

Checked afterwards on 50 parallel towns: turns 2, 4 and 5 were truly no better, so the
judge was right. Turn 3 was truly better by 0.04 MWh, but one scored year was too small
to prove it, so both the old and the new rule threw it out. One scored year cannot confirm
a small drop in MAE.
On the practice year, turn 3 is the only one of turns 2-6 with a win share above 90%. That
90% became a gate: until issue #60, an idea was judged only at 90% or more. Today it is the
win share a candidate needs to replace the challenger: `challenge_pct` in the task's
`task.toml`, which the loop enforces with its own practice measurement and writes on top of
the agent's ledger. A win share of 90% means an MAE change below zero by about 0.8 times its
margin of error at a 95% confidence level, whatever the units, so the setting carries over
to other problems. (Turns 2-6 were judged before this rule existed.)
Turns 6 and 7 came later, inside the sandboxes (see "Isolation"). Turn 7 found its idea
worse on the practice year (3.19 against 3.04, by its own scorer) and dropped it, so it
didn't count as a try. It also copied the champion back, so that idea's code is lost.
Turn 8 was the first with practice.py and the structured reply: the loop measured its idea's
practice win share at 2%, the same numbers the agent reported, and it wasn't submitted.

## Two ledgers

Every turn adds a row to the task's full ledger, and every confirmation two, `state/ledger.tsv` in its folder, which stays on
the host. The agent's copy, `agent/ledger.tsv` in the same folder, is rewritten from it after
every row without the validation columns
(`ledger.py` holds both formats, and one table of the verdicts and what each one means):

    full ledger    turn, as_of, idea, practice_against, practice, practice_wins,
                   val_mae, bar_pct, verdict, lesson, reply_check, margin,
                   event, against, confirmation
    agent's copy   turn, event, as_of, idea, against, practice_against, practice,
                   practice_wins, verdict, lesson

The agent sees practice numbers, which come from months it already has, and the judge's
verdict. If it also saw validation MAEs, it could use them to pick and combine the ideas
that came close to being kept, which is tuning on the judge's period one row at a time
(finding 6 in `docs/findings.md`).

`as_of` is the as-of date the row was measured under. No row is measured again, so MAEs
from rows with different as-of dates come from different months and can't be compared
directly. The line on top of the agent's copy always gives the challenger's newest practice
MAE: after an advance, the one in the `advanced` row. The second line gives the win share a
candidate needs to replace it, the task's `challenge_pct`.

The loop measures the practice numbers itself, with the model in the model sandbox, so
they don't depend on what the agent reports. The agent finishes each turn with a structured
reply (its idea, a lesson and the numbers `practice.py` printed), which
the loop checks against a JSON schema. `reply_check` records whether the agent's practice
numbers match the loop's: `ok`, `practice mismatch`, `not run` (the agent reported none), or
`-` when the loop had nothing to compare them with.

`margin` is the margin of error of a confirmation's MAE change (see "The keep rule"). It is
measured on the validation period, so it is not in the agent's copy.

`event` says what the row records: `start` for the baseline's row, `explore` for a turn's,
`confirm` for a confirmation's, `advance` for an advance's (`docs/adr/0005`). `against` names
the turn of the model the row's model was measured against: on a turn's row, the
challenger's it started from, whose practice MAE is in `practice_against`; on a
confirmation's, the champion's, with the challenger's turn in `turn`. Following `against`
back through exploration rows rebuilds a challenger's lineage to the baseline.
`confirmation` is a confirmation's number, 1, 2, 3 and so on, shared by its two rows and
never reused, and `-` on every other row.

    verdict              when                                                        a try?
    started              a confirmation's first row, before the judge is asked       yes
    KEPT                 a confirmation's outcome: reached the confidence level      no
    thrown away          a confirmation's outcome: didn't reach it                   no
    new challenger       practice win share at or above challenge_pct                no
    dropped on practice  practice win share under challenge_pct                      no
    no change            model.py is identical to the challenger                     no
    crashed              a model failed in the loop's practice run or the judge's    no
    invalid reply        no valid structured reply; practice is still measured       no
    start                the baseline row                                            no
    advanced             the as-of date moved; the challenger was measured again     no

Only a try raises the confidence level, and the only try is a confirmation's `started` row.
It is written before the judge is asked, so a confirmation that crashes or is cut short still
counts once. Its outcome row is not a second try. So three confirmations, kept or not, count
3, and no exploration turn counts at all. An `advanced` row is not a turn, so it has no turn number. A confirmation's rows
reuse the challenger's turn number. The agent's copy shows a confirmation's rows with their
verdict and no validation number, and it shows no try count and no confidence level, so the
judge's numbers can't steer the agent (finding 10).

## What loop_sim.py found (10 batches of 300 ideas each, MWh)

"False positives" are kept changes that did not make the true error smaller. "Ledger" is
the MAE change on the scored year; "truth" is the change in the true MAE (100 parallel
towns). Below zero is better.

                                      starting from turn 2's model          starting from the best model
                                      false positives   ledger   truth      false positives   ledger   truth
    old loop                          9.3               -0.45    -0.22      12.2              -0.21    +0.03
    hide answers only                 0.7               -0.30    -0.23      2.0               -0.07    +0.01
    multiple-testing correction only  0.6               -0.22    -0.17      0                 0        0
    both (this loop)                  0                 -0.24    -0.20      0                 0        0

## What `loop_sim.py advance` found (30 runs of 300 ideas each, MWh)

After an advance, some of the months an old try was judged on have left the validation
period. What should that try still count? The simulation spends the same 300 ideas in one
batch, and in 12 batches of 25 with a one-month advance between them, under three rules:
keep the count, reset it at each advance, or let old tries fade (this loop's rule, see
"The keep rule"). "False positives" is how many each run kept. From turn 2's model, a false
positive is a kept change that did not make the true error smaller. The best model is
taken to be as good as this kind of model gets, so there every kept change counts as one.
Every run is judged on a town of its own.

                                           starting from turn 2's model          starting from the best model
                                           false positives   ledger   truth      false positives   ledger   truth
    one batch of 300, no advance           0.07              -0.15    -0.13      0.10              0        0
    12 batches, keep the count             0.10              -0.22    -0.18      0.03              0        0
    12 batches, reset the count            0.60              -0.25    -0.21      0.60              -0.01    0
    12 batches, tries fade (this loop)     0.10              -0.22    -0.18      0.03              0        0
    with retries, keep the count           0.07              -0.22    -0.18      0.07              0        0
    with retries, reset the count          0.43              -0.25    -0.22      0.53              -0.01    0
    with retries, tries fade (this loop)   0.10              -0.21    -0.18      0.07              0        0

"With retries": after each advance, 3 turns in 10 try again, as it was, an idea that was
thrown away under an older as-of date. The brief allows this, and a retry counts as a try.

- Letting old tries fade kept about one false positive in ten runs, far under one per 300
  ideas, and about as many as never forgetting a try: one more, over the 120 runs each
  rule had. It was an idea with a win share of 99.94%, enough as number 74 (confidence level
  99.93%) and not as number 103 (confidence level 99.95%).
- Resetting the count kept one false positive in about every two runs.
- A retry can be a false positive, like any other try, and is about as likely to be one as
  a new idea. Over 200 runs of the two fading rows (`SEEDS = 200`), the rule kept 14 false
  positives with retries and 15 without from turn 2's model, and 27 and 21 from the best
  model: 0.03 more per run there, a gap no bigger than its margin of error at a 95%
  confidence level, 0.03. Retries were 27% of the turns and 10 of the 41 false positives.
- In the first year, fading and keeping the count are nearly the same rule, because new
  tries arrive faster than old ones fade: after the 300 ideas the confidence level stood
  at 99.95% against 99.98%. They part later. At a steady pace the fading count levels off
  (here near 100 tries) while a kept count grows for good, and when the research pauses the
  confidence level under the fading count comes back down.
- The same 300 ideas lowered the true MAE more over 12 batches than in one (a true MAE
  change of -0.18 against -0.13).
  In one batch every idea meets the same validation months, and in 9 of the 30 single
  batches nothing was kept at all. With advances that happened once. (Truth is measured on
  the months of each run's last as-of date, so on later months for the 12 batches. That
  moves it little: the ideas kept on the first batch, the same in both, measure -0.087 on
  the earlier months and -0.089 on the later ones.)

## The keep rule

The judge cuts the validation period into 6 blocks of neighbouring weeks and works out the MAE
change in each. The town's 24 months are 104 weeks, so a block is 17 or 18 weeks. It keeps the
challenger only if the 6 blocks together show a lower MAE that chance is unlikely to explain: a
one-sided t-test.
The confidence level rises with the try count, a multiple-testing correction: it is
1 - 5% / (try count + 1). So it is 95% for the 1st idea, 99.5% for the 10th and 99.95% for the
100th. Added up over a batch of 300 ideas, that keeps the expected number of false positives
below one.
The blocks are long because weeks can be linked: on real data a model that is better this week
tends to be better next week too. Until issue #86 the judge resampled single weeks, and with
weeks linked as on TEPCO it would have kept a model that was no better 25% of the time on the
1st try (`docs/adr/0006`, finding 14).

For each confirmation the loop prints how close the challenger came:

    MAE change -0.068 ± 0.141 MWh at a 99.69% confidence level: thrown away

The first number is the MAE change: the idea's MAE on the validation period minus the
champion's. MAE is something to reduce, so below zero means the idea is better. The second
is its margin of error: how much of the MAE change could be chance, at the confidence level
this idea is judged against. It is the ± of an opinion poll, which says how far the result
could move if other people had been asked. This one says how far the MAE change could move
if other weeks had been scored. An idea is kept exactly when its MAE change plus its margin
of error is still below zero.

The margin is read off how much the 6 blocks differ from one another. Example: they change the
MAE by -0.3, -0.1, -0.2, -0.4, -0.2 and 0.0 MWh. The average is -0.2. Their standard deviation is
0.141, and divided by the square root of 6 that gives a standard error of 0.058. As the 1st idea
the margin is 2.015 x 0.058 = 0.116, so the idea is kept: -0.2 + 0.116 is below zero. As the 10th
it is 4.032 x 0.058 = 0.233, and the same idea is thrown away. The margin goes into the full
ledger. If good ideas keep losing to margins far bigger than their drop in MAE, the validation
period is too short for the task (`docs/how-it-works.md`).

A try counts 1 until the next advance. An advance replaces some of the validation months
the try was judged on, and from then on the try counts for the share of them that is left
(`docs/adr/0002-old-tries-fade-after-an-advance.md`). In plain words: an old try is worth
less the more the validation period has moved on since. With 8 tries in the ledger:

    months advanced since the 8 tries   each try counts   try count   confidence level for the next idea
    0                                   24/24             8.00        99.44%
    1                                   23/24             7.67        99.42%
    12                                  12/24             4.00        99.00%
    24 or more                          0                 0.00        95.00%

It is like a reference letter that mentions 24 projects. Each month one project is
swapped for a new one, so the letter says a little less about the current work, and after
two years it says nothing. `confirm` prints the try count, its own try included, when it
writes the `started` row.

## Three guards against overfitting

1. The agent never has the answers for the period it's graded on, so it can't tune on it.
2. The multiple-testing correction raises the confidence level with the try count, so a
   long batch can't win by sheer volume. A try
   counts for less only once an advance has replaced months it was judged on.
3. The holdout MAE is measured once. If you change things because of what it says, it becomes
   another validation set, so then you need fresh months to check on.

## Isolation

![The agent sandbox, the host and the model sandbox side by side, with the only things that pass between them: the agent's files and the agent's months of data in, model.py out, model.py with the earlier months and the messages in, one guess per day out](docs/sandboxes.drawio.png)

Isolation, not instructions, keeps the agent's code away from the answers:

- **The host** (your Mac) runs only code a human wrote, `loop.py` and `judge.py`, and holds
  the whole data store, the holdout included.
- **The agent sandbox** is a container that sees only the turn's workspace and, read-only at
  `/data`, the month folders up to the end of the practice period. Its network has one way
  out, the proxy, which lets through Claude's API and refuses everything else. The agent's
  web tools are off, and only a plain `model.py` comes back from the sandbox.
- **The model sandbox** is where the judge runs `model.py`: a container with no internet, no
  writable files, and nothing from your Mac except `model.py` itself and the month folders
  before the first scored month, all read-only. The judge sends it messages, one line of
  JSON at a time, and reveals each day's load only after the model has guessed it. If the
  task's reveal lag is above 1, a day is revealed later still, and the sandbox starts with
  fewer months, so that no day held back is in its files.

The months a sandbox can see are exactly the month folders mounted into it. A month that
isn't mounted isn't there to be read, whatever the code inside tries.

The networks behind this: a container can reach only what's on the networks it's plugged
into. The agent sandbox is plugged into one internal network, whose only other member is the
proxy. The proxy is also plugged into Docker's default network, which leads to the internet.
`HTTPS_PROXY` tells Claude Code to send its requests to the proxy; anything that ignores it
finds no route out.

![The agent sandbox sits on an internal network with the proxy; the proxy is also on Docker's bridge network and lets through only api.anthropic.com; the model sandbox has no network and talks to the judge through stdin and stdout](docs/networks.drawio.png)

Before the sandboxes, the judge ran `model.py` in its own process, so a 6-line model could
read today's answer from the judge's variables. It was kept, and the holdout agreed with it.
`uv run pytest tests/test_sandboxes.py` now runs five such cheats and checks that each one crashes.

The proxy stays up after a run. Its log lists every request the agent sent through it, until
the next run or test run starts a fresh proxy. Attempts to go around the proxy simply fail,
and leave no trace there.

    docker exec autoresearch-agent-proxy cat /var/log/squid/access.log

What the sandboxes don't fix: Docker is a strong fence for an over-eager agent, not a
guarantee against hostile code. And each verdict still tells the agent one thing about the
judge's period: whether that idea reached the confidence level.
