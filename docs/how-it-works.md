# How it works

The loop, the two ledgers, the data store, the sandboxes, the periods, the settings, the
keep rule, the try count and the simulations. `CLAUDE.md` has the short version. The findings
cited by number are in `docs/findings.md`.

- A task is a folder, and every command is told which one: `--task tasks/town` (reasons in
  `docs/adr/0004`). A folder is a task when it has `task.toml`, its settings (below). There
  is no default task: a command given none, a folder that is not there, or one with no
  `task.toml` stops with one line (`settings.folder()`). The folder may sit outside the repo.

  | In the task's folder | What it is | Who reads it |
  |---|---|---|
  | `task.toml` | The task's settings: the target column's name, the unit and the three period lengths | The loop, the judge and the task's scripts, through `settings.py` |
  | `agent/program.md` | The task's brief: what is predicted, and with what data | The loop, each turn |
  | `agent/model.py` | The champion | The loop, which hands its path to the judge to score |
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
  `tests/test_tepco.py` imports the TEPCO task's `fetch.py` to read made-up files with it.
- `loop.py run N --task tasks/town`: each turn puts the agent's five files in a temp folder
  (`practice.py` with `settings.json`, and the task's brief, champion and ledger), where a
  fresh `claude -p` agent reads `program.md` and `ledger.tsv`, changes only `model.py` and
  scores it against the champion on the practice period with `practice.py`, which also shows
  a crash. It finishes with a structured reply (idea, lesson, practice numbers, submit or
  not), which the loop checks against `REPLY_SCHEMA` in `loop.py`. Only `model.py` comes
  back. The loop measures it on the practice period itself (`judge.py practice`, in the
  model sandbox). If the agent submitted it and the loop measured at least `SUBMIT_PCT`
  (90%) of practice reshuffles won, `judge/judge.py` compares it with the champion on the
  validation period, and it is kept or thrown away.
- The brief is two files, and both are templates: they name no date. The task's own,
  `agent/program.md` in its folder, has a line that reads `{rules}`. The loop's rules,
  `agent/rules.md`, are the same for every task and go where that line is. Each turn
  `brief()` in `loop.py` joins the two, fills in the other `{names}` (the agent's months, the
  practice period, and from the settings the period lengths, the unit and the weeks the judge
  re-deals) and writes the result into the workspace as
  `program.md`. It uses Python's `str.format`, so a brace meant to reach the agent as text
  must be doubled (`{{`), and a misspelt name stops the turn. So does a task's brief with no
  `{rules}` line. `tests/test_task.py` holds the SHA-256 of the town's brief as it was when
  it was one file, so the join can't change a character unnoticed. The one part added since,
  the line on `settings.json`, is taken out before the check.
- Two ledgers (`ledger.py`). That file holds both formats, the eight verdicts with what
  each one means (one table, `VERDICTS`), and the questions the loop asks of the ledger: the
  champion, the newest turn, the try count. It never starts the judge and never reads
  the task's `state/as_of.txt`: `loop.py` hands it the as-of date, the validation period's
  length and the bar. `add()` stops on a verdict that is not in the table.
  The task's `state/ledger.tsv` is the full record, validation scores
  included, and the try count behind the bar comes from its verdicts and its `as_of`
  column. Its `agent/ledger.tsv` is the agent's
  copy, rewritten from it after every turn: practice numbers, verdict and lesson, and no
  number from the validation period. Verdicts: `KEPT` and `thrown away` were judged and count
  as tries; `dropped on practice` (changed, but not submitted or under `SUBMIT_PCT`),
  `no change`, `crashed` and `invalid reply` weren't and don't. `reply_check` in the full ledger says whether the
  agent's practice numbers matched the loop's. Every row records the as-of date it was
  measured under (`as_of`); old rows are never measured again. An `advanced` row is added by
  `loop.py advance`: it has no turn number, is not a try, and holds the champion's practice
  and validation scores under the new as-of date. The top line of the agent's copy uses the
  champion's newest practice score, and the second gives the try count (to two decimals)
  with the bar the next idea must clear.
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
  was checked by hand. The task has no brief, baseline or as-of date yet.
- Isolation (`docker/`). The host runs only code a human wrote (`loop.py`, `judge.py`) and
  holds the whole data store. The agent works in the agent sandbox, a container that sees
  only the turn's temp folder and, read-only at `/data`, the month folders up to the end of
  the practice period; its network's only way out is the proxy (squid), which lets through
  api.anthropic.com alone. The judge runs `model.py` in the model sandbox (no network,
  read-only, nothing but `model.py` and the month folders before the first scored month).
  The runner loads those months when it starts, and the judge talks to it in one-line JSON
  messages (fit, predict, reveal): `predict` carries every column of today except the
  target, and `reveal` hands over each day's target only after the guess. The months a
  sandbox can see are exactly the month folders mounted into it. `tests/test_sandboxes.py`
  proves the isolation holds.
- Periods and the as-of date (issue #4; words in `GLOSSARY.md`, reasons in `docs/adr/0001`).
  Every score walks forward a month at a time, training on everything before it. No period
  is written down as dates: the task's `state/as_of.txt` holds one month, the as-of date, and
  `periods()` in `judge/judge.py` counts the periods back from it with the three lengths in
  the task's settings.
  `uv run judge/judge.py periods --as-of 2025-12 --task tasks/town` prints them; `loop.py`
  asks the judge the same way.
- The judge is told the as-of date; it never reads `state/as_of.txt`. Every judge command but
  `bar` needs `--as-of`, and `loop.py` is the one reader of the file: `start()`, `turn()`,
  `advance()` and `holdout()` each read it once (`read_as_of()`) and hand the date to every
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
- Settings (`task.toml` in the task's folder, read by `settings.py`; issue #31). Five lines,
  one setting each: `target`, the column the model predicts; `unit`, used in printed text
  only; and `holdout_months`, `validation_months` and `practice_months`. A missing, misspelt
  or wrongly typed setting stops a command with one line, and so does a target the data
  store has no column for (`store.need()`). The loop reads the file once, when a command
  starts; the judge reads it each time it is asked. No sandbox sees it: each turn the loop writes the three
  values `practice.py` needs (`target`, `unit`, `practice_months`) into the workspace as
  `settings.json`, values only (`docs/adr/0003`). The agent may change that file, but nothing
  recorded depends on it: the loop measures every idea itself.

  The period lengths are fixed for a ledger. `start()` records them in the task's
  `state/period_lengths.json` with the ledger's first row. `run`, `advance` and `holdout`
  stop with one line naming `reset` if the settings give other lengths, and `reset` deletes
  the record with the ledgers. A ledger started before the loop kept this record, such as
  the town's, gets one the first time one of those commands checks it: the lengths its
  settings give then. For the town those are 6, 12 and 12 months, the only lengths the code
  allowed before settings files.

  The 7-day blocks the judge re-deals follow the scored period's length (`weeks()` in the
  judge): as many as it has whole weeks, the last taking the days left over. Any 12 months
  make 52, and their re-deals are the ones the judge drew when every period was 12 months
  long. 18 months make 78.
- `loop.py advance`, by hand, between batches: measures the champion on the practice and
  validation periods of the store's newest month (one month on or many), then moves the
  as-of date there and adds the `advanced` row. It changes no model and scores nothing on
  the holdout period. The tries from before it then count for less (the try count, below), so
  the bar eases a little. An advance happens whole or not at all. While the champion is
  measured nothing has been written, so an advance cut short there (the champion can't be
  measured, a timeout, Ctrl-C) leaves nothing to undo. While it writes its three files,
  about a second, a cut puts the as-of date and both ledgers back. With
  nothing newer in the store it stops. `loop.py reset` puts the as-of date back to the one
  in the ledger's `start` row and leaves the store alone. `loop.py holdout` prints each
  model's validation score measured now, beside its holdout score.
- Keep rule: reshuffle the scored weeks (52 in 12 months) 10,000 times. An idea must win at
  least 1 - 5% / (try count + 1) of reshuffles (95% for the 1st idea, 99.5% for the 10th,
  99.95% for the 100th), which keeps the expected number of false positives under one for a
  300-idea batch.
- Try count (issue #5; `try_count()` in `ledger.py`; reasons in `docs/adr/0002`). A try counts
  in proportion to how many of the months it was judged on are still in the validation
  period: for each judged row, `(12 - months between its as-of date and the current one) / 12`,
  never below zero, with the task's validation length for the 12. In plain words: an old try is
  worth less the more the validation period has moved on since. It is a whole number until
  an advance follows a try, so without an advance every bar is what it was before this rule.

  | Months advanced since 8 tries | Each try counts | Try count | Bar for the next idea |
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
  has no answer key, so the loop never runs it; score it with
  `uv run judge/judge.py score val tasks/town/scripts/answer_key.py --as-of 2025-12 --task tasks/town`.
- `tasks/town/scripts/loop_sim.py` (`uv run tasks/town/scripts/loop_sim.py`, about 5 minutes)
  re-implements the judge's walk for speed (it reproduced the judge's
  scores exactly, under every as-of date from 2025-12 to 2026-12, when last checked by hand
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
