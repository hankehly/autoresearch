# How it works

The loop, the confirmation, the two ledgers, the data store, the sandboxes, the periods, the
settings, the keep rule, the margin of error, the try count and the simulations. `CLAUDE.md` has the short version. The findings
cited by number are in `docs/findings.md`.

- A task is a folder, and every command is told which one: `--task tasks/town` (reasons in
  `docs/adr/0004`). A folder is a task when it has `task.toml`, its settings (below). There
  is no default task: a command given none, a folder that is not there, or one with no
  `task.toml` stops with one line (`settings.folder()`). The folder may sit outside the repo.

  | In the task's folder | What it is | Who reads it |
  |---|---|---|
  | `task.toml` | The task's settings: the target column's name, the unit, the three period lengths, the reveal lag and `challenge_pct` | The loop, the judge and the task's scripts, through `settings.py` |
  | `agent/program.md` | The task's brief: what is predicted, and with what data | The loop, each turn |
  | `agent/model.py` | The champion: changed only by a confirmation that keeps the challenger | The loop |
  | `agent/challenger.py` | The challenger: the model each exploration turn starts from (`docs/adr/0005`) | The loop, which copies it into each turn's workspace as `model.py` |
  | `agent/ledger.tsv` | The agent's copy of the ledger | The loop, each turn |
  | `state/` | The as-of date, the full ledger, the period lengths it was started under, the history | The loop only |
  | `data/store/` | The data store, not in git | The loop, the judge and the task's scripts, through `store.py` |
  | `scripts/` | The task's own programs. The town's: the data maker, the ingest script, the answer key and the simulations | A person or a test, which runs them from the repo root. The framework imports none of them |

  The top-level `agent/` holds what is the same for every task: `practice.py` and
  `rules.md`. In `loop.py`, `Task` names each of these paths, and every function that works
  on a task is handed one. The judge is told the task's folder and looks up two things in it,
  the settings and the data store. The models it scores are handed to it as paths, and it
  never reads `state/`.
  A task's scripts may import the framework: the town's put the repo root on Python's path,
  three folders up from their own file. The other way round is not allowed: no Python file
  outside `tasks/` and `tests/` imports from a task's folder, and `tests/test_task.py` fails
  if one does. The tests are not searched: they run the town's scripts as programs, and
  `tests/test_tepco.py` imports the TEPCO task's `fetch.py` and `check.py`, to read made-up
  files and check made-up stores with them.
- `loop.py explore N --task tasks/town` (issue #60, `docs/adr/0005`): N exploration turns.
  They build up the challenger, `agent/challenger.py`, using the practice period alone. No
  turn is a try, no turn asks the judge about the validation period, and no turn changes the
  champion. Each turn puts the agent's five files in a temp folder (`practice.py` with
  `settings.json`, the task's brief and ledger, and the challenger as `model.py`), where a
  fresh `claude -p` agent reads `program.md` and `ledger.tsv`, copies `model.py` to
  `challenger.py`, changes `model.py` and scores the two with
  `practice.py challenger.py model.py`, which also shows a crash. It finishes with a
  structured reply (idea, lesson, practice numbers, and no `submit`), which the loop checks
  against `REPLY_SCHEMA` in `loop.py`. Only `model.py` comes back: the candidate, saved to
  the history as `turn_N.py`. The loop measures it against the challenger on the practice
  period itself (`judge.py practice`, in the model sandbox):

  | The loop measured | Verdict | The challenger |
  |---|---|---|
  | A win share of at least the task's `challenge_pct` (90% for the town and TEPCO) | `new challenger` | Replaced by the candidate |
  | A lower win share | `dropped on practice` | Unchanged |
  | A model that crashed, an unchanged model, or a reply the schema refuses | `crashed`, `no change`, `invalid reply` | Unchanged |

  `challenge_pct` stays the same however many turns run. The row's `against` is the
  challenger's turn, so following `against` back through exploration rows rebuilds a
  challenger's lineage to the champion (`lineage()` in `ledger.py`). The next turn is the
  ledger's highest turn number plus one, so a second `explore` carries on from the
  challenger the first left. A task with no ledger is started first (`start`). Only a
  confirmation changes the champion.
- `loop.py confirm --task tasks/town` (issue #62, `docs/adr/0005`), by hand: the judge
  compares the challenger with the champion on the validation period. No agent starts.
  `confirm()` in `loop.py` takes these steps, in order:

  | Step | What happens | If it fails |
  |---|---|---|
  | 1. Refuse | No ledger; a model file out of step (`need_in_step()`); the challenger's contents are the champion's; or a `started` row under the current as-of date for a challenger and champion with these contents (`need_new_pair()`), whatever became of it. On a ledger that names no challenger but the champion, a missing `challenger.py` is this refusal: it is not made from the champion, as other commands make it | Stop with one line. Nothing is written |
  | 2. Ask `ready` | The judge's new question, which scores nothing: Docker answers and the model sandbox's image is there. The judge has already checked that the store has the target and reaches the as-of date | Stop with one line. Nothing is written, no try spent |
  | 3. Write `started` | `event` `confirm`, `turn` the challenger's, `against` the champion's, `confirmation` the next number (`next_confirmation()` in `ledger.py`), flushed to disk (`os.fsync`) before step 4 | - |
  | 4. Compare | `judge.py compare` on the two history files, as number "the try count, this `started` row included" | An error is the verdict `crashed`. Ctrl-C stops here, with the `started` row kept |
  | 5. Write the outcome | A second row with the same `turn`, `against` and `confirmation`: `KEPT`, `thrown away` or `crashed`, with the validation MAE, confidence level and margin. On `KEPT` the challenger is copied over the champion | Cut short, the champion and both ledgers are put back as they were after step 3 |
  | 6. Print | `MAE change -0.500 ± 0.100 MWh at a 95.0% confidence level: KEPT` (the keep rule, below) | - |

  The challenger stays as it is whatever the verdict, so exploring carries on from it. A
  pair is the two models' contents, not their turn numbers: a challenger rebuilt with an
  earlier one's code is refused if that one was already started against the same
  champion. After an advance the validation months differ, and the same pair may be
  confirmed again. The `started` row is never removed: so a confirmation that crashes or
  is cut short still costs its try (it closes issue #2).
- The model files and the ledger stay in step (issue #61, `docs/adr/0005`): the ledger is
  the record. `explore`, `confirm`, `advance` and `holdout` first check both model files against the
  history files of the turns the ledger names (`need_in_step()` in `loop.py`):

  | File | Must hold | The turn of |
  |---|---|---|
  | `agent/model.py` | `state/history/turn_N.py` | The newest `start` or `KEPT` row: the baseline, or a kept confirmation |
  | `agent/challenger.py` | `state/history/turn_N.py` | The newest `start`, `KEPT` or `new challenger` row |

  A file edited by hand, or missing, stops the command with one line, and nothing is
  written. To recover, copy the history file the line names back over the model file, as
  the line says (`cp .../state/history/turn_12.py .../agent/challenger.py`), and run the
  command again. To keep a change made by hand, let the agent make it in a turn instead:
  only a ledger row may change a model file. `start` always writes `challenger.py`, so a
  missing one was lost, whatever turn the ledger names. Neither check writes anything.
  `reset` is never refused: it puts the baseline into both files whatever they hold.
  A model file is always replaced whole: written to a temporary file beside it, then
  swapped in (`replace_whole()` in `ledger.py`). And a command cut short (an error, a
  timeout, Ctrl-C) puts back every file it wrote (`put_back()` in `loop.py`): a turn its
  two history files, the challenger and both ledgers; `start` its turn 0, the challenger,
  the period lengths and both ledgers; `advance` the as-of date and both ledgers; `confirm` the
  champion and both ledgers as they were after its `started` row, which stays; `reset`
  the as-of date, both model files, both ledgers and the period lengths, and it moves
  `state/history/` aside in the same step, deleting it only once the reset is done, so no
  history is ever left beside no ledger. So a turn cut short just after it wrote a
  `new challenger` row leaves neither the row nor the new challenger file.
- The brief is two files, and both are templates: they name no date. The task's own,
  `agent/program.md` in its folder, has a line that reads `{rules}`. The loop's rules,
  `agent/rules.md`, are the same for every task and go where that line is. Each turn
  `brief()` in `loop.py` joins the two, fills in the other `{names}` (the agent's months,
  the practice period, and from the settings the period lengths, the unit, the weeks the
  judge's bootstrap resamples draw from and the newest day a model knows when it predicts)
  and writes the result into the workspace as `program.md`. It uses Python's `str.format`,
  so a brace meant to reach the agent as text must be doubled (`{{`), and a misspelt name
  stops the turn. So does a task's brief with no `{rules}` line. `tests/test_task.py` holds
  the SHA-256 of the town's brief as we last read it, so neither file can change a
  character unnoticed: a change that is meant puts the new number there. The brief asks the
  agent to beat the challenger on practice. Every turn, before it picks an idea, the agent must find
  the groups of practice days where the challenger's error is largest, and its lesson names
  the group it targeted, or the worst group if the idea was for all days alike. An exact
  repeat of an idea in the ledger is ruled out, and a variation is allowed.
  The brief also tells the agent to try another kind of model, alone or joined with the
  challenger's, if most of the last 10 ideas changed the same kind and at most 1 of the 10
  became the challenger: in TEPCO's turns 61 to 80 scikit-learn and LightGBM were allowed and
  no turn used either. `rules.md` names no task's own columns: those belong in the task's
  brief. The brief never names the try count or the confidence level, so the judge's numbers
  can't steer the agent (finding 10), and it tells the agent that a challenger thrown away
  at a confirmation proves no single idea wrong.
- Two ledgers (`ledger.py`). That file holds both formats, the ten verdicts with what
  each one means (one table, `VERDICTS`), and the questions the loop asks of the ledger: the
  champion (the newest `start` or `KEPT` row), the challenger (the newest `start`, `KEPT` or
  `new challenger` row), a challenger's lineage, the highest turn number, the next
  confirmation's number, the confirmations started under an as-of date, the try count. It
  never starts the judge and never reads the task's `state/as_of.txt`: `loop.py` hands it
  the as-of date, the validation period's length and `challenge_pct`. `add()` stops on a
  verdict that is not in the table.
  The task's `state/ledger.tsv` is the full record, validation MAEs
  included, and the try count behind the confidence level comes from its verdicts and its
  `as_of` column. Its `agent/ledger.tsv` is the agent's
  copy, rewritten from it after every turn: practice numbers, verdict and lesson, and no
  number from the validation period. Verdicts: `started` is a confirmation's first row and
  its one try. `KEPT`, `thrown away` and `crashed` are a confirmation's outcome, and not
  tries: its `started` row counted. `new challenger`,
  `dropped on practice`, `no change`, `crashed` and `invalid reply` are exploration's and
  don't. `reply_check` in the full ledger says whether the
  agent's practice numbers matched the loop's. `margin` is the margin of error of a
  confirmation's MAE change (below). It is measured on the validation period, so the agent's copy
  has no such column. After it come `event` (`start`, `explore`, `confirm` or `advance`:
  what the row records), `against` (on a turn's row, the challenger's turn it started
  from, whose practice MAE is in `practice_against`; on a confirmation's row, the
  champion's) and `confirmation` (a confirmation's number, shared by its two rows, 1, 2, 3
  and so on and never reused; `-` on every other row, `docs/adr/0005`). The agent's copy
  shows `event` and `against` but not `confirmation`, and a confirmation's rows with their
  verdict and none of their validation numbers. `add()` appends a row and flushes it to
  disk before it returns, and `read()` stops on a row that has not every column. Every row
  records the as-of date it was measured under (`as_of`); no row is measured again. An `advanced` row is added by
  `loop.py advance`: it has no turn number, is not a try, and holds the challenger's
  practice MAE under the new as-of date, with `-` in `against`, `practice_against` and every
  validation column. The baseline's `start` row
  has `-` in the validation columns too. The agent's copy has two lines on top: the
  challenger's turn with its practice MAE (from its own row, or from the newest `advanced`
  row if that is later; a confirmation's rows hold none), and the win share a candidate needs, `challenge_pct`. It shows no
  try count and no confidence level.
- Data store (`store.py`; each task's `data/`, not in git). One folder per month in the
  layout Spark writes: `tasks/town/data/store/month=2023-01/part.parquet`, columns `date`,
  `temp_forecast` and the target, `load`, as the town's settings name it. The loop, the
  judge and a task's scripts reach the data only through `store.py`'s functions (where a
  task's store is, list months, read months, write a month), so a real store later changes
  that one file. Each function is handed the store's folder. For the town,
  `uv run tasks/town/scripts/make_data.py --task tasks/town` builds `data/future/` (a
  pretend future, 2023-01 to 2042-12) and fills the store through 2025-12, and
  `uv run tasks/town/scripts/ingest.py --through 2026-06 --task tasks/town` moves later
  months from the future into the store: whole months, never changing one already there.
  Nothing reads a month after the as-of date, and no sandbox is shown one.
- The TEPCO task's store (`tasks/tepco`: each day's peak electricity demand in the Tokyo
  area) is built from published files. `uv run tasks/tepco/scripts/fetch.py --task tasks/tepco`
  adds every whole month the store lacks, from 2021-04 to the newest month that has ended,
  and never changes a month already there: it is this task's `make_data.py` and `ingest.py`
  in one. A row holds the day's peak (the target, in GW) and inputs known at the
  prediction time, 10:00 the day before: the temperature, humidity, sun, cloud and rain as
  forecast 48 hours before each hour, and a holiday flag. It also holds the
  temperatures, humidity and flag of the day before, whose own row the reveal lag holds back.
  Humidity, sun, cloud and rain are
  empty before 2022-07-04. TEPCO's own forecast of each peak goes to `data/reference/`,
  beside the store: a sandbox is shown month folders of `data/store/` and nothing else, so
  it can never be an input. `tasks/tepco/README.md` has the columns, the sources and what
  was checked by hand. Its reveal lag is 2 (below).
- The TEPCO task is set up like the town: a brief (`agent/program.md`), a baseline
  (`agent/model.py`, the average of the last 7 peaks a model knows) and an as-of date
  (`state/as_of.txt`). Two batches have been run on it (finding 10).
  `uv run tasks/tepco/scripts/check.py --task tasks/tepco` is its by-hand check after a
  change to the framework. It checks the store, asks the judge for the champion's MAE on
  the practice period, and prints the MAE of TEPCO's forecast on the same days. It never
  measures the validation period: on real data only judging an idea may (`docs/adr/0005`).
  That forecast is the task's reference: the script reads it on the Mac, from
  `data/reference/`, and writes nothing. The first results are in `tasks/tepco/README.md`.
- Isolation (`docker/`). The host runs only code a human wrote (`loop.py`, `judge.py`) and
  holds the whole data store. The agent works in the agent sandbox, a container that sees
  only the turn's temp folder and, read-only at `/data`, the month folders up to the end of
  the practice period; its network's only way out is the proxy (squid), which lets through
  api.anthropic.com alone. The judge runs `model.py` in the model sandbox (no network,
  read-only, nothing but `model.py` and the month folders before the first scored month).
  The runner loads those months when it starts, and the judge talks to it in one-line JSON
  messages (fit, predict, reveal): `predict` carries every column of today except
  the target, and `reveal` hands over a day, its target included, only after the guess, or
  later if the task's reveal lag is above 1 (below). Both sandboxes hold the same versions of
  numpy, pandas, scipy, scikit-learn and LightGBM for the models, and a model may use all the
  processors. The time limits are in the table below. Under a lag above 1 the sandbox also
  starts with fewer months, so that no day held back is in its files. The months a
  sandbox can see are exactly the month folders mounted into it. `tests/test_sandboxes.py`
  proves the isolation holds.

  | What is limited | Limit | Where it is set | When it is reached |
  |---|---|---|---|
  | One command the agent runs, such as `practice.py` | 10 minutes | `agent_sandbox()` in `loop.py` | The command stops, and the agent carries on |
  | The agent's whole turn | 30 minutes | `AGENT` in `loop.py` | The turn ends as `invalid reply`, and the next one starts |
  | One model in the model sandbox, over the whole period it is scored on | 30 minutes | `docker/model-sandbox/Dockerfile` | The model has crashed. In a confirmation the try is spent |

  The first is shorter than the last on purpose: the validation period is twice as long as the practice
  period, so the agent sees in its own practice run that a model is slow. It is a warning and not a
  guard. If the agent leaves such a model in place, the loop still measures it and it can become
  the challenger. So before a confirmation of a slow challenger, time it: a crash costs the try.
- Periods and the as-of date (issue #4; words in `GLOSSARY.md`, reasons in `docs/adr/0001`).
  Every MAE is measured walking forward a month at a time, training on everything before it.
  No period is written down as dates: the task's `state/as_of.txt` holds one month, the
  as-of date, and `periods()` in `judge/judge.py` counts the periods back from it with the
  three lengths in the task's settings. `uv run judge/judge.py periods --as-of 2025-12
  --task tasks/town` prints them; `loop.py` asks the judge the same way.
- The judge is told the as-of date; it never reads `state/as_of.txt`. Every judge command but
  `bar` needs `--as-of`, and `loop.py` is the one reader of the file: `start()`, `turn()`,
  `confirm()`, `advance()` and `holdout()` each read it once (`read_as_of()`) and hand the date to every
  function they call. Inside the judge, `periods()` is a plain function of the date, the
  store's months and the three lengths, and the scoring functions are handed the months to
  score, not a period's name. The table is the town's, whose lengths are 6, 24 and 12 months:

  | Period | Rule | As-of date 2025-12 (a fresh checkout) | As-of date 2026-06 |
  |---|---|---|---|
  | Holdout, scored once at the end | The 6 months ending at the as-of date | 2025-07 to 2025-12 | 2026-01 to 2026-06 |
  | Validation, the agent never has it | The 24 months before that | 2023-07 to 2025-06 | 2024-01 to 2025-12 |
  | Practice, the agent's own | The 12 months before that | 2022-07 to 2023-06 | 2023-01 to 2023-12 |
  | Training | Every earlier month in the store | 2022-01 to 2022-06 | 2022-01 to 2022-12 |

  The judge stops if the store does not reach the as-of date or has no month before the
  practice period. That month is the only minimum on training.
- Settings (`task.toml` in the task's folder, read by `settings.py`; issue #31). Six lines,
  one setting each: `target`, the column the model predicts; `unit`, used in printed text
  only; `holdout_months`, `validation_months` and `practice_months`; and `reveal_lag`
  (below). A missing, misspelt
  or wrongly typed setting stops a command with one line, and so does a target the data
  store has no column for (`store.need()`). The loop reads the file once, when a command
  starts; the judge reads it each time it is asked. No sandbox sees it: each turn the loop writes the four
  values `practice.py` needs (`target`, `unit`, `practice_months`, `reveal_lag`) into the workspace as
  `settings.json`, values only (`docs/adr/0003`). The agent may change that file, but nothing
  recorded depends on it: the loop measures every idea itself.

  The period lengths are fixed for a ledger. `start()` records them in the task's
  `state/period_lengths.json` with the ledger's first row. `explore`, `confirm`, `advance`
  and `holdout` stop with one line naming `reset` if the settings give other lengths, and `reset` deletes
  the record with the ledgers. A ledger started before the loop kept this record gets one
  the first time one of those commands checks it: the lengths its settings give then.
  `validation_months` must be at least 2, so that the judge can cut it into 6 blocks of weeks.

  The judge counts a period in whole weeks (`weeks()` in the judge), the last taking the days
  left over: 52 for any 12 months, 104 for any 24. The practice period's bootstrap resamples draw
  from them, and the validation period's 6 blocks are made of them.
- The reveal lag (`reveal_lag` in `task.toml`, in days; issue #28). When a model predicts a
  day, the newest day in the history it is handed is that many days before. It must be a
  whole number, 1 or more: anything else stops a command with one line.

  | Lag | Predicting Wednesday 2026-12-09, the history ends | Fits |
  |---|---|---|
  | 1, the town's | Tuesday 2026-12-08 | A prediction made once the day before is over and its answer is known |
  | 2, the TEPCO task's | Monday 2026-12-07 | A prediction finished during the day before, whose own answer does not exist yet |

  The lag counts back from the predicted day. It is not how late the data arrives: TEPCO
  posts each day's peak the next morning, and its lag is 2 because the prediction is made
  a day ahead.

  A day is held back as a whole row, every column of it, not only its answer. The model
  still gets every column of the predicted day itself except the target. `fit()` follows the
  same rule: before each month it gets the history the month's first day gets.

  A day held back is not in the model sandbox at all, in a message or in a file, so a
  model cannot find it whatever its code tries. Two pieces of code follow the rule, and the
  runner needs none of its own: it hands a model every day it has.

  | Where | How |
  |---|---|
  | The judge's walk (`daily_misses()`) | It keeps the days not yet known in a short list, and sends the sandbox the oldest of them after each guess. Under a lag of 1 that is the day just guessed, as before |
  | The months the judge mounts | Under a lag of 1, every month before the first scored one. Under a longer lag the newest of those months hold days that are held back when the period's first day is predicted, so they are not mounted: one month for a lag of 2 to 29 days. The judge reads them, sends the sandbox their known days in one `reveal` message before the walk, and keeps the rest waiting |
  | `agent/practice.py` | Its own typed-out copy (`docs/adr/0003`): it hands a model the rows up to the lag. The lag reaches it through `settings.json` |

  An example, under a lag of 2 and a validation period that starts on 2024-07-01: the
  sandbox starts with the months up to 2024-05. The judge sends 2024-06-01 to 2024-06-29
  before the first guess, 2024-06-30 after the guess for 2024-07-01, and 2024-07-01 after
  the guess for 2024-07-02.

  The town under a lag of 2, measured on 2026-12-06 with its as-of date at 2025-12: the
  7-day average has an MAE of 6.024 MWh on the validation period, where its MAE is 5.782
  under its own lag of 1. So a judge that revealed each day one day too soon would flatter
  that model by 0.24 MWh. `tests/test_settings.py`
  checks the rule with models whose guess is an answer they were handed, on a town with a
  lag of 2, and with a model that reads its files and must find no day it was not handed.

  A model must know at least one day when a period's first day is predicted. A lag that
  holds back every day the store has before the period stops the judge, and `practice.py`,
  with one line. It is the same rule as needing a month before the practice period.

  The lag is not recorded with a ledger, as the period lengths are: nothing stops a command
  if it is changed under a ledger that has rows (`docs/open-threads.md`).
- What each command measures. On a task's data, only judging an idea may measure the
  validation period (`docs/adr/0005`), and `confirm` is the one command that does. Each
  command below is handed its judge, as a turn is, and `tests/test_loop.py`,
  `tests/test_as_of.py` and `tests/test_confirm.py` hand `start`, exploration turns,
  `confirm`, `advance` and `holdout` one that writes down every question: only `confirm`
  asks about the validation period, once.

  | Command | Period it measures | What it writes |
  |---|---|---|
  | `explore`, each turn | Practice: the candidate against the challenger | The turn's row, `-` in every validation column. On `new challenger`, the challenger file |
  | `confirm` | Validation: the challenger against the champion | The `started` row and the outcome row, which holds the validation numbers. On `KEPT`, the champion file |
  | `start`, the baseline (run by `explore` or `advance` on a task with no ledger) | Practice | The `start` row, `-` in every validation column, and the challenger file, a copy of the baseline |
  | `advance` | Practice, under the new as-of date: the challenger | The `advanced` row, `-` in every validation column |
  | `holdout` | Holdout | Nothing: it prints the holdout MAE of the baseline and of each kept model |
  | The TEPCO task's `check.py` | Practice | Nothing: it prints the champion's MAE beside TEPCO's forecast's |
- `loop.py advance`, by hand, between batches: measures the challenger on the practice
  period of the store's newest month (one month on or many), then moves the
  as-of date there and adds the `advanced` row. `advance --to MONTH` moves to a month of the
  store's short of the newest instead. The months after it stay unspent: no sandbox is shown
  them, and a later advance can move into them. So a task whose store already holds years
  can start at an early as-of date and spend its months a few at a time, each advance
  replacing some validation months and lowering the confidence level. A month not in the
  store, or not later than the as-of date, is refused before anything is written. It changes
  no model and measures nothing on the validation or holdout period. The tries from before it then count for
  less (the try count, below), so the confidence level falls a little. An advance happens
  whole or not at all. While the challenger is measured nothing has been written, so an
  advance cut short there (the challenger can't be measured, Ctrl-C) leaves nothing
  to undo. While it writes its three files, about a second, a cut puts the as-of date and
  both ledgers back. With nothing newer in the store it stops. `loop.py reset` puts the
  as-of date back to the one in the ledger's `start` row, puts the baseline back into both
  the champion and the challenger, and leaves the store alone.
  `loop.py holdout` prints the holdout MAE of the baseline and of each kept model, and no
  validation MAE.
- Keep rule (`docs/adr/0006`): a one-sided t-test on 6 blocks of the validation period. An idea
  is kept exactly when its MAE change plus its margin of error is below zero, at the confidence
  level 1 - 5% / (try count + 1) (95% for the 1st idea, 99.5% for the 10th, 99.95% for the
  100th), which keeps the expected number of false positives under one for a 300-idea batch.
- Margin of error (issue #32; `margin_of_error()` in `judge/judge.py`; the word is in
  `GLOSSARY.md`). The verdict says kept or thrown away. The margin of error says how close
  the idea came, and whether the validation period is long enough for the task. For each
  confirmation the loop prints one more line (a judged turn printed it before issue #60):

      MAE change -0.068 ± 0.141 MWh at a 99.69% confidence level: thrown away

  | Part of the line | What it is |
  |---|---|
  | `-0.068` | The MAE change: the idea's MAE on the validation period, minus the champion's. Below zero means the idea is better |
  | `0.141` | The margin of error of the MAE change: how much of it could be chance, at this idea's confidence level. It is the gap up to the upper confidence bound |
  | `99.69%` | The confidence level: how sure the judge must be (the keep rule, above) |

  | What the line shows | Verdict |
  |---|---|
  | The MAE change plus its margin of error is below zero | Kept |
  | The MAE change plus its margin of error is zero or above | Thrown away |

  It is the ± of an opinion poll, which says how far the result could move if other people
  had been asked. This one says how far the MAE change could move if other weeks had been
  scored.

  How it is worked out (`block_changes()` and `margin_of_error()`): cut the period's whole weeks
  into 6 blocks, work out the MAE change in each, and see how much the 6 differ. Their standard
  deviation over the square root of 6 is the standard error. The margin is the standard error
  times Student's t value for 5 degrees of freedom at the confidence level.

  | Judged as | Confidence level | t value |
  |---|---|---|
  | The 1st idea | 95% | 2.015 |
  | The 10th | 99.5% | 4.032 |
  | The 20th | 99.75% | 4.773 |

  Example: the 6 blocks change the MAE by -0.3, -0.1, -0.2, -0.4, -0.2 and 0.0 MWh. The MAE change
  is -0.2. The standard deviation is 0.141, so the standard error is 0.058. As the 1st idea the
  margin is 0.116 and the idea is kept: -0.084 is below zero. As the 10th the margin is 0.233 and
  it is thrown away. Think of six referees: it is not enough that their average is good, they
  must also roughly agree. An idea that wins -1.2 in one block and nothing in the other five has
  the same average, and is thrown away even as the 1st.

  The printed numbers are rounded to three decimals, so a close call can print the same number
  twice. The verdict is taken before rounding.

  Until issue #86 the margin was read off 10,000 bootstrap resamples of single weeks. The margins
  in findings 1 to 12 are of that kind, with 12 months of validation.

  The margin grows with the confidence level, so an MAE change that would be kept as the 1st
  idea can be thrown away as the 16th. After a short batch, compare the margins in the full
  ledger with the smallest drop in MAE you want the judge to be able to keep:

  | The full ledger's margins | The validation period |
  |---|---|
  | No bigger than that drop in MAE | Long enough |
  | Bigger than that drop in MAE | Too short. `reset`, and start again with a longer one: a period 4 times as long halves the margin (finding 5) |

  The margin is read off 6 numbers, so it is rough itself: by chance alone it is often a third
  too large or too small. The t value allows for that.

  The margin of error is validation information. It goes to the full ledger's `margin`
  column and to the terminal, and never to the agent's ledger or a turn's workspace. The
  practice comparison (`judge.py practice`, and `agent/practice.py`) gets none.
- Try count (issue #5; `try_count()` in `ledger.py`; reasons in `docs/adr/0002`). The tries
  are the confirmations' `started` rows, one per confirmation (issue #62): its outcome row
  is not a second try, and no exploration turn, start or advance is one. A confirmation is judged as number "the try count, its own `started` row included": the
  1st confirmation of a fresh ledger is number 1, at a 95% confidence level, as the 1st
  judged turn was. A try counts in proportion to how many of the months it was judged on are still in the
  validation period: for each judged row, `(24 - months between its as-of date and the
  current one) / 24`, never below zero, with the task's validation length for the 24. In
  plain words: an old try is worth less the more the validation period has moved on since.
  It is a whole number until an advance follows a try, so without an advance every
  confidence level is what it was before this rule.

  | Months advanced since 8 tries | Each try counts | Try count | Confidence level for the next idea |
  |---|---|---|---|
  | 0 | 24/24 | 8.00 | 99.44% |
  | 1 | 23/24 | 7.67 | 99.42% |
  | 12 | 12/24 | 4.00 | 99.00% |
  | 24 or more | 0 | 0.00 | 95.00% |

  The judge's `bar` and `compare` commands take the idea's number (try count plus one),
  which need not be whole.
- The town's scripts (`tasks/town/scripts/`). `answer_key.py` is the recipe that made the
  data (2.83 MWh on 2024-07 to 2025-06, holdout 2.77). It is
  close to the best possible but not a hard floor: adding yesterday's temperatures beats it
  slightly, because that sharpens the estimate of today's actual temperature. A real project
  has no answer key, so the loop never runs it; measure its MAE with
  `uv run judge/judge.py score val tasks/town/scripts/answer_key.py --as-of 2025-12 --task tasks/town`.
- `tasks/town/scripts/loop_sim.py` (`uv run tasks/town/scripts/loop_sim.py`, about 5 minutes)
  re-implements the judge's walk for speed (it reproduced the judge's
  MAEs exactly, under every as-of date from 2025-12 to 2026-12, when last checked by hand
  on 2026-11-23) and simulates whole batches with a random agent. Its towns are made by `make_data.py`'s own `town()`: generators 7 and
  8 give the real town, pretend future included. True error is measured on 100 parallel
  towns: the same recipe with fresh weather and noise. `uv run tasks/town/scripts/loop_sim.py advance`
  spends the 300 ideas over 12 batches with a one-month advance between them, under three
  rules for the try count (finding 8). Only the walk is a copy there (`errors()`): if you
  change the judge's walk, change it to match, because no test compares the two. The other
  rules are the originals: the simulation calls the judge's own `periods()`, `win_share()` (the
  verdict until issue #86, which the simulation keeps, with 12 months of validation)
  and `bar()`, and `ledger.faded_count()`, the function `ledger.try_count()` itself uses.
- `tasks/town/scripts/bundle_sim.py` tests whether small changes add up (finding 6):
  `uv run tasks/town/scripts/bundle_sim.py`, about 30 seconds.
- `tasks/town/scripts/research_sim.py` simulates the research loop as it is today, with a reset, and as
  it was before #60, over thousands of turns, and checks every decision against the truth
  (issue #70). It is described in the next section.

## The research simulator

`loop_sim.py` asks what the loop before #60 kept. `research_sim.py` asks the same of the
loop with a challenger: how often the practice gate and each confirmation get it right, how
much a run's practice numbers overstate what it truly gained, and what that costs. It
chooses no settings: it runs the settings it is given, and writes what happened. Comparing
strategies, thresholds and practice lengths was #71's work (finding 11), and comparing
schedules and validation lengths was #74's (finding 12).

    uv run tasks/town/scripts/research_sim.py run --out FOLDER [options]   # a batch of runs
    uv run tasks/town/scripts/research_sim.py lags                         # the lags' true effects

`run --help` lists the options. Every one has a default, and `challenge_pct`
defaults to the town's `task.toml`. The period lengths default to 6, 12 and 12 months, the town's
until issue #86.

### What one run does

A run is one strategy, from one baseline, with one seed, under one as-of date
(2025-12). Nothing in it stops advances from being added later: a try is recorded as the
months the as-of date has moved since it, and the try count comes from
`ledger.faded_count()`.

| Strategy | Each turn starts from | The candidate goes on when its practice win share against that model reaches the gate and... | A try is |
|---|---|---|---|
| `accumulation` (today's loop) | The challenger | Gate: `challenge_pct` (90%). ...it becomes the challenger. Every `--confirm-every` turns (50; 0 = never), the challenger is confirmed against the champion | A confirmation that is not refused |
| `accumulation-with-reset` | The challenger | As `accumulation`, except that a challenger thrown away at a confirmation is replaced by a copy of the champion | A confirmation that is not refused |
| `direct` (the loop before #60) | The champion | Gate: 90%, whatever `challenge_pct` is. ...it is judged on validation at once. Kept, it becomes the champion | Each judgement that is not refused |

Each turn the random agent has one idea and tries up to 7 versions of it. The version with the
lowest practice MAE is the candidate. A candidate whose settings are the model the turn
started from is `no change` and passes no gate.

| Refused, using no try, when... | Strategy | Production's rule |
|---|---|---|
| The challenger is the champion | Both accumulations | `need_confirmable()` |
| This challenger was already confirmed against this champion | Both accumulations | `need_new_pair()` |
| This candidate was already judged under this as-of date | `direct` | The old brief's rule 2. The agent obeyed it; the framework never enforced it, so this simulates an agent that obeys |

A confirmation is judged as production's was until issue #86: the judge's `win_share()` on the research town's
validation period against `bar()` of the try count, this try included. Kept, the challenger
becomes the champion; thrown away, the challenger stays, or goes back to the champion in
`accumulation-with-reset`. A refused confirmation never resets it, and a reset takes no try
back. The direct strategy adds none of the new design's safeguards.

### The truth

The research town is the one a run is scored on. The truth comes from a bank of parallel
towns: the same recipe, with fresh weather and noise. Every town is drawn from 2016-01-01,
so its weather on a given day does not depend on the period lengths. The research town's
days are then cut to the run's periods.

The truth is measured on the same months in every run, whatever the run's own lengths: 18
months, counted back from the as-of date. They are the default validation period (12) and
holdout (6). A run with 36 months of validation is judged on 36 months of its research
town, and its models' true MAEs still cover the same 18 months. Otherwise two runs with
different validation lengths would be measured on different months, and could not be
compared.

The parallel towns always start 36 months before those 18 (24 + 12, the default training and
practice lengths), for the same reason. A model may fit on every earlier day its town has, so
if these towns followed the run's lengths, a run with 36 months of practice would measure
each model with two more years to learn from. Its models would then look better for a reason
that has nothing to do with the search. With the same days, a model has the same true MAE
whatever the four lengths. The price: a run with more than 36 months before validation judges
a model with more history than its true MAE is measured with, so its verdicts and the truth
are not quite about the same fitted model.

- **True MAE**: a model's MAE averaged over the parallel towns, on the same months in each:
  the first 12 of the 18 (`val` in the files), the last 6 (`holdout`), and all 18 (`both`).
- Every turn's candidate is measured against the model the turn compared it with, accepted
  or not. The other versions are not measured. Every confirmation is measured the same way.
- **Paired change**: the town-by-town differences in true MAE (new minus old), averaged.
  Its standard error is their standard deviation divided by the square root of the number
  of towns. Pairing on the same towns removes most of the weather they share.

| True verdict | When the paired change on validation and holdout together is... |
|---|---|
| Equivalent | Of two models with the same prediction on every day of the validation and holdout months in every parallel town. This is observed equivalence: two models equivalent here may differ on other days or in another town |
| Truly better | Below -2 standard errors |
| Truly worse | Above +2 standard errors |
| Too close to call | Between the two |

The 2 is a rule of thumb, not a proof. With 100 towns, a change of 0.002 MWh is usually too
close to call. The verdict is read off validation and holdout together; the changes and
standard errors of each alone are reported beside it.

| True verdict | Accepted | Rejected |
|---|---|---|
| Truly better | True positive | False negative |
| Truly worse | False positive | True negative |
| Equivalent | False positive | True negative |
| Too close to call | Reported on its own | Reported on its own |

At the practice gate, accepted means the candidate passed the gate, and the outcomes are
the exploratory false positive and false negative (`GLOSSARY.md`). At a confirmation,
accepted means kept. Equivalent is also counted on its own, beside the four outcomes. A
`no change` turn, whose candidate is the model it started from, is counted at the gate as
equivalent and a true negative.

The **generalization gap** is a candidate's practice MAE change on the research town minus
its true MAE change on validation and holdout together, against the same model. Below zero,
practice overstated the gain. It is recorded for every candidate, and at checkpoints and
confirmations for the challenger against the champion.

### Seeds and banks

| What | Drawn from |
|---|---|
| The research town of seed s | Generator 3000 + s |
| The random agent's turn t, seed s | `numpy.random.default_rng([s, t, 1])` |
| Its made-up inputs on turn t | Ids 7t to 7t + 6 (loop_sim.py's `junk()`), drawn like the weather from the town's first day, 2016-01-01 |
| Parallel town u, development bank (the default) | Generator 1000 + u |
| Parallel town u, first verification bank (`--bank verification`) | Generator 5000 + u |
| Parallel town u, second verification bank (`--bank verification-2`) | Generator 7000 + u |
| The bootstrap resamples | The judge's `re_deals()`, unchanged: seed 0 |

Seeds must lie within 0 to 999 and `--towns` be at most 1000, so no two towns share a
generator.

So two strategies on the same seed see the same research town and the same random agent draws on
the same turn, whatever happened before. Every comparison of one period length meets the
same 10,000 resamples, as in production: a run never draws its own.

The development bank is for building and choosing. A verification bank is for checking a
choice once. **Once verification results have been seen, choosing a policy again needs a
fresh verification bank**, with new seeds: reusing it would fit the choice to it. The
first bank was used on 2026-12-31, for #71 with seeds 20 to 39 (finding 11), and is kept so
that its check can be run again. The second was used on 2027-01-01, for #74 with seeds 120
to 199 (finding 12), and is kept for the same reason. The next choice needs a new one in
`BANKS`.

### The random agent, and how it differs from the agent

The random agent is loop_sim.py's: half its ideas add a made-up input that is pure noise in this
town (an events calendar or a humidity-like series). The other half pick one of the model's
settings, or one of three lags, each as often as any other:

- the settings: the model's form (anchored to last week, or absolute), the heating and
  cooling thresholds, the window, the history, the shrinkage, the weekday and month effects;
- lag 1, 2 or 3: the heating and cooling degrees of the temperature forecast 1, 2 or 3 days
  back. The random agent adds the lag, or takes it away if the model has it. A forecast that far
  back was known when the day was predicted.

It is not the agent. It reads no ledger, writes no lessons, never plans, and never builds
on what it learned. Its search space is these settings and nothing else: it cannot find an
idea outside them, and it changes one setting at a time, with one exception: 6 of the 7
versions of a change of form also redraw the heating and cooling thresholds, since a
threshold that suits one form may not suit the other. It does try one idea in 7
versions and pick the best on practice, as the agent did on turn 3. So it measures the
loop's statistics, not the agent's judgement.

The true effects of the lags, from `research_sim.py lags` on 2026-12-13 (100 towns of the
development bank, default periods: 24 months of training, then 12, 12 and 6). The change is
the true MAE change on validation and holdout together, in MWh:

| Model | Adding | Change | Standard error | Verdict |
|---|---|---|---|---|
| TODAY | lag 1 | -0.0266 | 0.0023 | Truly better |
| TODAY | lag 2 | -0.0040 | 0.0012 | Truly better |
| TODAY | lag 3 | +0.0016 | 0.0007 | Truly worse |
| TODAY with lag 1 | lag 2 | +0.0028 | 0.0006 | Truly worse |
| TODAY with lag 1 | lag 3 | +0.0020 | 0.0006 | Truly worse |
| BEST | lag 1 | -0.0513 | 0.0028 | Truly better |
| BEST | lag 2 | -0.0263 | 0.0020 | Truly better |
| BEST | lag 3 | -0.0180 | 0.0020 | Truly better |
| BEST with lag 1 | lag 2 | +0.0000 | 0.0008 | Too close to call |
| BEST with lag 1 | lag 3 | +0.0003 | 0.0009 | Too close to call |
| BEST with lags 1 and 2 | lag 3 | +0.0020 | 0.0007 | Truly worse |

So yesterday's forecast carries nearly all the gain. The grilling of #70 measured lag 1 at
-0.023 from TODAY and -0.046 from BEST, on loop_sim.py's towns, which have 6 months of
training before practice; the 24 months here fit it better. The raw lagged forecast, as a
straight-line input, was truly worse there, so the random agent does not use that form. The two baselines are:

| `--baselines` | Model | What is left to find |
|---|---|---|
| `weak` | Turn 2's model (loop_sim.py's TODAY) | A lot: improvement-rich |
| `strong` | loop_sim.py's BEST, plus lag 1 | Little: improvement-scarce. Not exhausted, because two settings changed together may still help. Lags 2 and 3 are left out: each is truly better from BEST alone, but too close to call once lag 1 is in |

### Checkpoints and cost

A checkpoint is taken every `--checkpoint-every` turns (50), and after turns 0, 100, 1,000
and 5,000 and the last, where the run has them. It records the champion's and the
challenger's true MAEs with their standard errors, the challenger's paired change against
the champion, the practice change and the generalization gap, and the counts so far.

It is taken after the turn's confirmation. So in `accumulation-with-reset`, a checkpoint on a
turn whose confirmation threw the challenger away shows the champion's true MAE as the
challenger's too, and a generalization gap of 0. So does one on a turn whose confirmation
kept the challenger, in both accumulations. For the challenger that was confirmed, read
that turn's row in `confirmations.csv`: its true change, practice change and gap, all measured
against the champion.

| Cost | What it counts |
|---|---|
| Model evaluations | A model scored on the research town's practice or validation period, each time the strategy asks: a turn's versions and its starting model (8 for 7 versions, 2 for an idea with one version), and 2 for each judgement |
| Months scored | The months those evaluations cover: a practice evaluation counts the practice length, a validation one the validation length. So a 36-month practice evaluation counts three times a 12-month one |
| Actual computations | The model evaluations, after remembering: each model and period is scored once per run |
| Runtime | Seconds, the truth included. The truth is never counted as a model evaluation |

The truth takes most of the time: it fits each new model in 100 towns. Measured on
2026-12-13 (commit 53d0349) on a 10-core Mac, with one seed, 5,000 turns, 100 towns and the four runs side by
side (for the first hour other work shared the machine):

| Strategy | Baseline | Runtime | Of which the truth |
|---|---|---|---|
| accumulation | weak | 23,567 s (6.5 h) | 97% |
| accumulation | strong | 7,577 s (2.1 h) | 95% |
| direct | weak | 1,099 s (18 min) | 95% |
| direct | strong | 1,273 s (21 min) | 95% |

The four make about the same number of actual computations (20,000 to 23,000). Accumulation
is slower because its challenger keeps the junk inputs that passed the practice gate by
chance (80 to 90 in these runs), so each of its fits is larger; the direct strategy starts every turn
from the champion. One seed of all four takes about 9.3 hours of runs, so the long batch of
30 seeds is about 280 hours of runs: more than a day on 10 cores at best.

### What a batch writes

A batch is every strategy × baseline × seed asked for, one process per core. Its
`--out` folder must hold no results yet: the batch stops, writing nothing, if it does. A
model's ID is its settings written out (for example `anchored th=18 tc=18 win=7 hist=99
shrink=1 dow=1 moy=0 lags=1 junk=none`), so the same model always has the same ID, and a
lineage can be followed from `parent` to `candidate`. Nothing is written into a task's
`state/`.

| File | One row per | Columns |
|---|---|---|
| `config.json` | The batch | Every setting, the seeds, the research towns' and the bank's generators, the strategies, the baselines' IDs, the periods, the months the truth is measured on, the parallel towns' first and last days, the git commit and whether the worktree had changes |
| `turns.csv` | Turn | strategy, baseline, seed, turn, idea, versions, parent (the model the turn started from), candidate, practice_win_pct, gate (`new challenger`, `to the judge`, `dropped on practice` or `no change`), challenger and champion (after the turn; challenger is empty in direct), practice_change, true_change and se for val, holdout and both, true_verdict, outcome (the gate's), generalization_gap |
| `confirmations.csv` | Confirmation (direct: judgement) | strategy, baseline, seed, turn, challenger (direct: the candidate), champion, status (`started` or `skipped`), refusal, try_number (the number judged as), bar_pct, win_pct, verdict (`KEPT` or `thrown away`), true_change and se for val, holdout and both, true_verdict, practice_change, generalization_gap, true_outcome. The columns from true_change on are empty when it was skipped |
| `checkpoints.csv` | Checkpoint | strategy, baseline, seed, turn, champion, challenger, their true MAEs and standard errors for val, holdout and both, true_change and se for each, true_verdict, practice_change, generalization_gap, the counts of each outcome at the gate and at confirmations (true_positive, false_negative, false_positive, true_negative, too_close_to_call, equivalent), tries, model_evaluations, months_scored, actual_computations. The last turn's row holds the run's counts |
| `runtime.csv` | Run, and one for the batch | seconds, truth_seconds, model_evaluations, months_scored, actual_computations. The one file that differs between two runs of the same command |

Two runs of the same command write the same four other files, byte for byte.

### Comparing settings

    uv run tasks/town/scripts/compare_settings.py FOLDER [FOLDER ...] [--turn 1000]

`compare_settings.py` applies a study's decision rule to the batches in the folders. It
compares each setting with the study's reference, paired by seed, and writes nothing. A
setting is its strategy, practice gate, practice, training and validation lengths, and
confirmation schedule. It wins only if all three hold:

| Measure | Condition |
|---|---|
| The champion's true MAE from the weak baseline | Lower by more than 2 standard errors across the seeds |
| The champion's true MAE from the strong baseline | Not higher by more than the rule's limit |
| False positives at confirmation, over both baselines' runs | If each were a coin flip between the two settings, the chance of this one getting at least its count is 5% or more. Against 0 it fails at 5, against 3 at 10 |

There are two rules, each fixed before its study's results were read:

| | `--rule 71` (the default) | `--rule 74` |
|---|---|---|
| Reference | Today's loop: accumulation, 12 months of practice | #71's choice: accumulation with reset, 36 months of practice |
| Limit from the strong baseline | 2 standard errors | 0.005 MWh |
| Seeds a verdict needs | 20 | 40 |
| Which winner goes forward | The lowest true MAE from the weak baseline | Of the winners within 1 standard error of that one (of their paired difference), the shortest validation period, then the fewest confirmations |

Both references have a 90% practice gate, 24 months of training, 12 of validation and a
confirmation every 50 turns.

The direct strategy and other training lengths are shown for information and never win. A
setting may be split over folders by seed. Batches that differ in anything else the
comparison rests on, such as the parallel towns or the months the truth is measured on, are
refused, and so are a run that is there twice and seeds that the reference was not run on.

## The smallest detectable improvement

    uv run detect.py CHAMPION.py OTHER.py --task tasks/tepco     # a real task, practice only
    uv run tasks/town/scripts/detect_sim.py --out FOLDER         # the check of it, in the town

An idea is kept when its MAE change plus its margin of error is below zero. So a true drop in
MAE no larger than the margin is kept about half the time at best. The **smallest detectable
improvement** is the true drop kept 80% of the time: the margin, plus room for a validation
period that came out unlucky.

`detect.py` estimates it before any try. It measures two models on the task's practice period
in the model sandbox, takes the standard deviation of their MAE change over the judge's own
bootstrap resamples, scales it to the validation period's length, and multiplies it by what the
judge's t-test needs: 2.9 standard deviations as the 1st try, 5.2 as the 10th and 6.0 as the
20th (`needed()`, from the noncentral t distribution). It never measures the validation or holdout period, writes
nothing and uses no try (`docs/adr/0005`). It also prints the correlation between one week's
average difference and the next one's, and warns above 0.1. The estimate assumes that
correlation is about zero. With weeks linked as on TEPCO the true size is about twice as large.

`detect_sim.py` checks the estimate where the answer is known, in two parts (finding 13):

| Part | What is judged |
|---|---|
| Towns | 12 pairs of models on 1,000 towns of the development bank's generators. The months are 24 of training, 12 of practice and up to 36 of validation, ending at 2025-12 |
| Carry-over | 10,000 made-up series of weekly differences for each correlation from 0 to 0.5, with no true change |

Adding the same amount to every day's difference moves a pair's true change and leaves its
noise as it was. So the measured answer is the drop that 80% of the towns keep, and the
false-positive rate is the share that keep a drop of zero. The folder gets `config.json`,
`pairs.csv`, `checks.csv` and `carry_over.csv`, the same each time the command is run.

Run again on 2027-01-02 for today's judge, all nine cells of the towns passed issue #75's checks:
the median estimate was 0.92 to 0.99 of the measured answer, and at least 92% of single estimates
were within a third of it. The smallest detectable improvement in the town with 24 months, in MWh:

| | 1st try | 10th try | 20th try |
|---|---|---|---|
| The middle pair | 0.095 | 0.171 | 0.199 |
| The lowest and highest pair | 0.046 to 0.171 | 0.084 to 0.315 | 0.098 to 0.372 |

## Judging linked weeks

    uv run tasks/town/scripts/linked_sim.py --out FOLDER                           # choose a method
    uv run tasks/town/scripts/linked_sim.py --out FOLDER --check t-6-blocks 24     # its final check

On TEPCO the weeks are linked, and the judge until issue #86 assumed they were not.
`linked_sim.py` compares that judge with six other methods on made-up weekly differences between two equally good
models (finding 14). Each method turns a series into an upper bound: the measured MAE change
plus a margin of error. The model is kept when that is below zero, so the share kept is the
false-positive rate, and the smallest detectable improvement is read off as in `detect_sim.py`.

| Step | Rule (issue #84) |
|---|---|
| Safe | False positives at most 1.5 times the nominal rate with no link and short links of 0.1 to 0.3, and at most 2 times with the long link, on the 1st, 10th and 20th try |
| Chosen | At the shortest of 12, 24 and 36 months where a method is safe: the safe one with the smallest detectable improvement, and within 2% of it the one listed first |
| Final check | That method and length only, on new series and on `detect_sim.py`'s towns |

The judge uses the method it chose, `t-6-blocks`, since issue #86 (`docs/adr/0006`). The folder gets
`config.json`, `results.csv` and, from the final check, `towns.csv`.
