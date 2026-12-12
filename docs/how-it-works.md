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
  | `scripts/` | The task's own programs. The town's: the data maker, the ingest script, the answer key and the two simulations | A person or a test, which runs them from the repo root. The framework imports none of them |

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
  | 4. Compare | `judge.py compare` on the two history files, as number "the try count, this `started` row included" | An error is the verdict `crashed`. Ctrl-C or a timeout stops here, with the `started` row kept |
  | 5. Write the outcome | A second row with the same `turn`, `against` and `confirmation`: `KEPT`, `thrown away` or `crashed`, with the validation MAE, win share, confidence level and margin. On `KEPT` the challenger is copied over the champion | Cut short, the champion and both ledgers are put back as they were after step 3 |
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
  | `agent/model.py` | `state/history/turn_N.py` | The newest `start` or `KEPT` row: a confirmation's, or an old turn's |
  | `agent/challenger.py` | `state/history/turn_N.py` | The newest `start`, `KEPT` or `new challenger` row |

  A file edited by hand, or missing, stops the command with one line, and nothing is
  written. To recover, copy the history file the line names back over the model file, as
  the line says (`cp .../state/history/turn_12.py .../agent/challenger.py`), and run the
  command again. To keep a change made by hand, let the agent make it in a turn instead:
  only a ledger row may change a model file. A missing `challenger.py` is made from the
  champion only when the ledger names the same turn for both, as on a ledger from before
  the challenger existed, such as the town's: it gets the file on its first command.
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
  the SHA-256 of the town's brief as issue #60 wrote it, so neither file can change a
  character unnoticed: a change that is meant puts the new number there. The brief asks the
  agent to beat the challenger on practice. It never names the try count or the confidence
  level, so the judge's numbers can't steer the agent (finding 10), and it tells the agent
  that a challenger thrown away at a confirmation proves no single idea wrong.
- Two ledgers (`ledger.py`). That file holds both formats, the ten verdicts with what
  each one means (one table, `VERDICTS`), and the questions the loop asks of the ledger: the
  champion (the newest `start` or `KEPT` row), the challenger (the newest `start`, `KEPT` or
  `new challenger` row), a challenger's lineage, the highest turn number, the next
  confirmation's number, the confirmations started under an as-of date, whether a row is a
  try (`is_try()`), the try count. It
  never starts the judge and never reads the task's `state/as_of.txt`: `loop.py` hands it
  the as-of date, the validation period's length and `challenge_pct`. `add()` stops on a
  verdict that is not in the table.
  The task's `state/ledger.tsv` is the full record, validation MAEs
  included, and the try count behind the confidence level comes from its events, its
  verdicts and its `as_of` column. Its `agent/ledger.tsv` is the agent's
  copy, rewritten from it after every turn: practice numbers, verdict and lesson, and no
  number from the validation period. Verdicts: `started` is a confirmation's first row and
  its one try. `KEPT`, `thrown away` and `crashed` are a confirmation's outcome, and not
  tries: its `started` row counted. On an old turn's row (`-` in `event`), `KEPT` and
  `thrown away` were judged and count as tries, as they always did. `new challenger`,
  `dropped on practice`, `no change`, `crashed` and `invalid reply` are exploration's and
  don't. `reply_check` in the full ledger says whether the
  agent's practice numbers matched the loop's. `margin` is the margin of error of a judged
  idea's MAE change (below). It is measured on the validation period, so the agent's copy
  has no such column. After it come `event` (`start`, `explore`, `confirm` or `advance`:
  what the row records), `against` (on a turn's row, the challenger's turn it started
  from, whose practice MAE is in `practice_against`, called `practice_champion` before
  issue #58; the champion's on turns before issue #60; on a confirmation's row, the
  champion's) and `confirmation` (a confirmation's number, shared by its two rows, 1, 2, 3
  and so on and never reused; `-` on every other row, `docs/adr/0005`). The agent's copy
  shows `event` and `against` but not `confirmation`, and a confirmation's rows with their
  verdict and none of their validation numbers. A new column goes last, so a row written before it existed is a
  row with fewer cells, which `read()` gives a `-` in each.
  The first time a row is added to such a ledger, `add()` brings the header line up to date
  and leaves the old rows as they were written, byte for byte. It does that in one atomic
  step: the new header, the old rows and the new row go to a temporary file beside the
  ledger, which then replaces it whole (`replace_whole()`), so a crash or Ctrl-C leaves the
  old file or the new one, never a ledger cut short. The town's ledger gets its new header
  this way on its first `explore`. Every row records the as-of date it was
  measured under (`as_of`); old rows are never measured again. An `advanced` row is added by
  `loop.py advance`: it has no turn number, is not a try, and holds the challenger's
  practice MAE under the new as-of date, with `-` in `against`, `practice_against` and every
  validation column (before issue #60 it held the champion's). The baseline's `start` row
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
  prediction time, 10:00 the day before: the temperatures as forecast 48 hours before each
  hour, and a holiday flag. TEPCO's own forecast of each peak goes to `data/reference/`,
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
  later if the task's reveal lag is above 1 (below). Under such a lag the sandbox also
  starts with fewer months, so that no day held back is in its files. The months a
  sandbox can see are exactly the month folders mounted into it. `tests/test_sandboxes.py`
  proves the isolation holds.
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
  score, not a period's name. The table is the town's, whose lengths are 6, 12 and 12 months:

  | Period | Rule | As-of date 2025-12 (a fresh checkout) | As-of date 2026-06 |
  |---|---|---|---|
  | Holdout, scored once at the end | The 6 months ending at the as-of date | 2025-07 to 2025-12 | 2026-01 to 2026-06 |
  | Validation, the agent never has it | The 12 months before that | 2024-07 to 2025-06 | 2025-01 to 2025-12 |
  | Practice, the agent's own | The 12 months before that | 2023-07 to 2024-06 | 2024-01 to 2024-12 |
  | Training | Every earlier month in the store | 2023-01 to 2023-06 | 2023-01 to 2023-12 |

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
  the record with the ledgers. A ledger started before the loop kept this record, such as
  the town's, gets one the first time one of those commands checks it: the lengths its
  settings give then. For the town those are 6, 12 and 12 months, the only lengths the code
  allowed before settings files.

  The 7-day blocks the judge's bootstrap resamples draw from follow the scored period's
  length (`weeks()` in the judge): as many as it has whole weeks, the last taking the days
  left over. Any 12 months make 52, and their bootstrap resamples are the ones the judge
  drew when every period was 12 months long. 18 months make 78.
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
  advance cut short there (the challenger can't be measured, a timeout, Ctrl-C) leaves nothing
  to undo. While it writes its three files, about a second, a cut puts the as-of date and
  both ledgers back. With nothing newer in the store it stops. `loop.py reset` puts the
  as-of date back to the one in the ledger's `start` row, puts the baseline back into both
  the champion and the challenger, and leaves the store alone.
  `loop.py holdout` prints the holdout MAE of the baseline and of each kept model, and no
  validation MAE.
- Keep rule: draw 10,000 bootstrap resamples of the scored weeks (52 in 12 months). An idea
  must reach a win share of at least 1 - 5% / (try count + 1), its confidence level (95% for
  the 1st idea, 99.5% for the 10th, 99.95% for the 100th), which keeps the expected number
  of false positives under one for a 300-idea batch.
- Margin of error (issue #32; `margin_of_error()` in `judge/judge.py`; the word is in
  `GLOSSARY.md`). The verdict says kept or thrown away. The margin of error says how close
  the idea came, and whether the validation period is long enough for the task. For each
  confirmation the loop prints one more line (a judged turn printed it before issue #60):

      MAE change -0.068 ± 0.141 MWh at a 99.69% confidence level: thrown away

  | Part of the line | What it is |
  |---|---|
  | `-0.068` | The MAE change: the idea's MAE on the validation period, minus the champion's. Below zero means the idea is better |
  | `0.141` | The margin of error of the MAE change: how much of it could be chance, at this idea's confidence level. It is the gap up to the upper confidence bound |
  | `99.69%` | The confidence level: the win share this idea must reach (the keep rule, above) |

  | What the line shows | Verdict |
  |---|---|
  | The MAE change plus its margin of error is below zero | Kept |
  | The MAE change plus its margin of error is zero or above | Thrown away |

  It is the ± of an opinion poll, which says how far the result could move if other people
  had been asked. This one says how far the MAE change could move if other weeks had been
  scored.

  How it is worked out: the judge already draws 10,000 bootstrap resamples of the scored
  weeks to count wins. Each resample has an MAE change of its own. Line the 10,000 MAE
  changes up, smallest first, and take the one that the confidence level's share of them are
  at or below: at a 95% confidence level, the MAE change that 9,500 resamples are at or below
  and 500 lie above. The margin of error is that one minus the measured MAE change.

  Example, the town's turn 33 at a 95% confidence level. Its measured MAE change is -0.068
  MWh. Of the 10,000 bootstrap resamples, 9,500 have an MAE change of +0.019 MWh or less.
  The margin of error is 0.019 - (-0.068) = 0.087 MWh. The MAE change plus its margin is
  +0.019, above zero, so at a 95% confidence level turn 33 is thrown away: in more than 5% of
  the resamples it does not lower the MAE.

  The verdict still comes from comparing the win share with the confidence level. The margin
  is a second reading of the same resamples, so the two never disagree: an MAE change plus
  its margin is below zero exactly when the MAE change that the confidence level's share of
  resamples are at or below is itself below zero, which is when the idea wins that share of
  them.
  `margin_of_error()` finds that resample with the comparison `compare()` makes, a share
  against the confidence level, so both stand on one count.
  The printed numbers are rounded to three decimals, so a call closer than that can print
  the same number twice: turn 19 at a 95% confidence level is `-0.015 ± 0.015` and kept,
  with a win share of 95.36%. The rounding can make the change plus its margin show as zero,
  never put it on the wrong side of zero. One exception is known, found with made-up errors
  in review: an idea whose changes on three days cancel exactly (0.1 and 0.2 better, 0.3
  worse). In a resample that draws only those changes its MAE change is zero, but the
  computer's arithmetic leaves about -0.000000000000000001, which counts as a win. Adding so
  small a number to the measured MAE change changes nothing, so the idea can be kept with an
  MAE change and a margin that add up to exactly zero.

  The town's turns 33, 19 and 3, each against the champion on the validation period under
  as-of date 2025-12 (measured again on 2026-12-05; the same numbers as in issue #32):

  | Idea | MAE change | Win share | Margin at a 90% confidence level | At 95% | At 99.5% | At 99.7% |
  |---|---|---|---|---|---|---|
  | Turn 33 | -0.068 | 89.75% | 0.069 | 0.087 | 0.135 | 0.141 |
  | Turn 19 | -0.015 | 95.36% | 0.011 | 0.015 | 0.023 | 0.024 |
  | Turn 3 | -0.022 | 67.91% | 0.057 | 0.073 | 0.109 | 0.118 |

  The margin grows with the confidence level, so an MAE change that would be kept as the 1st
  idea can be thrown away as the 16th. After a short batch, compare the margins in the full
  ledger with the smallest drop in MAE you want the judge to be able to keep:

  | The full ledger's margins | The validation period |
  |---|---|
  | No bigger than that drop in MAE | Long enough |
  | Bigger than that drop in MAE | Too short. `reset`, and start again with a longer one: a period 4 times as long halves the margin (finding 5) |

  Example: turn 3 is truly better by 0.039 MWh (finding 4), and its margin as the 10th
  idea is 0.109 MWh, 2.8 times as big. To keep a drop in MAE that size the validation period
  would have to be about 2.8 x 2.8 = 8 times as long. That is worked out, not measured.

  The margin is read off one validation period, so it is rough itself. For these three
  ideas the MAE changes of the bootstrap resamples spread by 0.053, 0.009 and 0.045 MWh
  (standard deviations), where 100 made-up towns gave 0.039, 0.011 and 0.028 to 0.034 (issue #25).

  The margin of error is validation information. It goes to the full ledger's `margin`
  column and to the terminal, and never to the agent's ledger or a turn's workspace. The
  practice comparison (`judge.py practice`, and `agent/practice.py`) gets none. Rows judged
  before issue #32, the town's 16 among them, keep an empty margin: no old row is measured
  again.
- Try count (issue #5; `try_count()` in `ledger.py`; reasons in `docs/adr/0002`). The tries
  are the rows `is_try()` picks (issue #62):

  | The row's event | Its verdict | A try |
  |---|---|---|
  | `confirm` | `started` | Yes, once. It fades from its own as-of date |
  | `confirm` | any outcome verdict | No |
  | `explore`, `start` or `advance` | any | No, even `KEPT` or `thrown away`, which `run` wrote with `explore` between issues #58 and #60 |
  | `-` (rows written before the event column) | `KEPT` or `thrown away` | Yes, as before |

  A confirmation is judged as number "the try count, its own `started` row included": the
  1st confirmation of a fresh ledger is number 1, at a 95% confidence level, as the 1st
  judged turn was. A try counts in proportion to how many of the months it was judged on are still in the
  validation period: for each judged row, `(12 - months between its as-of date and the
  current one) / 12`, never below zero, with the task's validation length for the 12. In
  plain words: an old try is worth less the more the validation period has moved on since.
  It is a whole number until an advance follows a try, so without an advance every
  confidence level is what it was before this rule.

  | Months advanced since 8 tries | Each try counts | Try count | Confidence level for the next idea |
  |---|---|---|---|
  | 0 | 12/12 | 8.00 | 99.44% |
  | 1 | 11/12 | 7.33 | 99.40% |
  | 6 | 6/12 | 4.00 | 99.00% |
  | 12 or more | 0 | 0.00 | 95.00% |

  The judge's `bar` and `compare` commands take the idea's number (try count plus one),
  which need not be whole.
- The town's scripts (`tasks/town/scripts/`). `answer_key.py` is the recipe that made the
  data (validation 2.83, holdout 2.77 MWh). It is
  close to the best possible but not a hard floor: adding yesterday's temperatures beats it
  slightly, because that sharpens the estimate of today's actual temperature. A real project
  has no answer key, so the loop never runs it; measure its MAE with
  `uv run judge/judge.py score val tasks/town/scripts/answer_key.py --as-of 2025-12 --task tasks/town`.
- `tasks/town/scripts/loop_sim.py` (`uv run tasks/town/scripts/loop_sim.py`, about 5 minutes)
  re-implements the judge's walk for speed (it reproduced the judge's
  MAEs exactly, under every as-of date from 2025-12 to 2026-12, when last checked by hand
  on 2026-11-23) and simulates whole batches with a random-tweak robot. Its towns are made by `make_data.py`'s own `town()`: generators 7 and
  8 give the real town, pretend future included. True error is measured on 100 parallel
  towns: the same recipe with fresh weather and noise. `uv run tasks/town/scripts/loop_sim.py advance`
  spends the 300 ideas over 12 batches with a one-month advance between them, under three
  rules for the try count (finding 8). Only the walk is a copy there (`errors()`): if you
  change the judge's walk, change it to match, because no test compares the two. The other
  rules are the originals: the simulation calls the judge's own `periods()`, `win_share()`
  and `bar()`, and `ledger.faded_count()`, the function `ledger.try_count()` itself uses.
- `tasks/town/scripts/bundle_sim.py` tests whether small changes add up (finding 6):
  `uv run tasks/town/scripts/bundle_sim.py`, about 30 seconds.
