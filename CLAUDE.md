# Autoresearch

Context for Claude Code. README.md describes the files and commands. The longer notes are
in the files below: read the one a task touches before starting it. Keep this file short:
new detail goes into one of them.

| File | What is in it | Read it when |
|---|---|---|
| `docs/how-it-works.md` | The loop, the two ledgers, the data store, the sandboxes, periods and the as-of date, the settings, `advance`, the keep rule, the margin of error, the try count, the simulations | Changing `loop.py`, `ledger.py`, `judge/`, `store.py`, `settings.py`, `docker/` or a task's `scripts/` |
| `docs/findings.md` | Findings 1 to 15. Other files cite them by number | A question about what was learned, or a design choice that rests on a finding |
| `docs/open-threads.md` | What is undecided or unproven | Before proposing new work |
| `docs/working-notes.md` | Setup, the token, the proxy's log, each test file and what it guards, the code checks in full | Setting up, running the loop, or when a test or a check fails |
| `docs/research.md` | Published work on agent research loops, with sources | Design questions about leakage, overfitting or reward hacking |
| `GLOSSARY.md`, `docs/adr/` | The project's words, and the reasons behind six decisions | Naming something, or revisiting a decision |

## Goal
Hank wants AI agents to run the iterative research and model-building for predictive
problems that use traditional ML, such as next-day electricity load and horse racing. This
folder is the smallest working version: a made-up town's daily electricity use, an agent that
improves the task's `agent/model.py` one idea per turn, and a frozen judge that decides what's kept.
The lessons are meant to carry over to real problems like these.

## The loop in short
- A task is a folder: the town is `tasks/town` (`docs/adr/0004`). Every command but
  `loop.py build` and the simulations needs `--task` and the folder. There is no default task.
  A folder is a task when it has `task.toml`: its target column, unit, period lengths and
  reveal lag (`settings.py`). It also holds its own `agent/` (its brief `program.md`, the champion
  `model.py`, the agent's ledger), `state/`, `data/` and `scripts/` (the town's:
  `make_data.py`, `ingest.py`, `answer_key.py` and the simulations). The top-level
  `agent/` holds what every task shares: `practice.py` and `rules.md`.
- The town is for development: reset it freely and commit none of its runs. What a run
  teaches goes to `docs/findings.md`. Its first run is in git at commit `addd403`.
- `tasks/tepco` is the second task: each day's peak electricity demand in the Tokyo area,
  from published files. It has its settings, brief, baseline, as-of date and data store, and
  two batches have been run on it (finding 10). On 2026-12-10 it was reset to its baseline
  and the as-of date 2025-11. Their record was copied to
  `scratch/2026-12-10-tepco-record-before-reset/` first and is not in git. Starting another
  batch is Hank's decision.
  Its reference, TEPCO's own forecast, is kept beside the store and no sandbox is shown it.
  `tasks/tepco/README.md` has its first results.
- `loop.py explore N --task tasks/town` (`docs/adr/0005`): N turns that build up the
  challenger, the task's `agent/challenger.py`, beside the champion's `agent/model.py`. Each
  turn a fresh agent in the agent sandbox gets the challenger as `model.py`, changes it and
  checks it with `practice.py challenger.py model.py`. The loop then measures the candidate
  against the challenger on the practice period itself. If its win share over practice
  bootstrap resamples reached the task's `challenge_pct` (90%), it becomes the challenger
  (`new challenger`); otherwise it is `dropped on practice`. No turn is a try, none reads
  the validation period, and none changes the champion. `start` makes the challenger a copy
  of the baseline, and `reset` puts the baseline back into both files.
- `loop.py confirm --task tasks/town`, by hand: no agent. The judge compares the challenger
  with the champion on the validation period; if kept, the challenger is copied over the
  champion. It writes two rows sharing a `confirmation` number: `started`, on disk before
  the judge is asked, then `KEPT`, `thrown away` or `crashed`. The `started` row is the one
  try, so a crash or Ctrl-C still costs it, and it is never removed. It refuses, writing
  nothing, with no ledger, a model file out of step, a challenger equal to the champion, the
  same pair already started under this as-of date, or a setup that is not ready (the judge's
  `ready`: Docker and the model sandbox's image). It is the only command that changes the
  champion.
- On a task's data, only judging an idea may measure the validation period (`docs/adr/0005`):
  `confirm` alone does. `start`, `explore`, `advance` and the TEPCO check measure practice
  only, and so does `detect.py`, `holdout` the holdout only. `advance` measures the challenger. `docs/how-it-works.md` has the table of
  what each command measures.
- Two ledgers (`ledger.py`), both in the task's folder: `state/ledger.tsv` is the full record.
  `agent/ledger.tsv` is the agent's copy, with no number from the validation period.
  The loop reads no older format, not even in `reset`: every ledger written before
  confirmations was reset on 2026-12-13.
- The ledger is the record, so both model files must match the history files of the turns
  it names. A file edited by hand or lost stops `explore`, `confirm`, `advance` and `holdout` with the
  `cp` that puts it back (issue #61). A command cut short puts back the files it wrote.
- The task's `state/as_of.txt` holds the as-of date, and only `loop.py` reads it. The judge is told the date
  and counts the periods back from it with the task's lengths (the town's: holdout 6 months,
  validation 24, practice 12), and training every earlier month. A ledger's lengths are
  fixed: the loop refuses others until `reset`. `loop.py advance` moves the date, by hand,
  between batches.
- Reveal lag: a task's setting, in days. When a model predicts a day, the newest day in its
  history is that many days before: the town's is 1, the TEPCO task's 2. The judge's walk
  and `practice.py` each follow it, and a day held back is never in the model sandbox.
- A task's data is reached only through `store.py`, whose functions are handed the store's folder. No sandbox is shown a month after the as-of
  date.
- Keep rule (`docs/adr/0006`): a one-sided t-test. The judge cuts the validation period into 6
  blocks of neighbouring weeks and works out the MAE change in each. An idea is kept exactly when
  its MAE change plus its margin of error is below zero, at the confidence level
  1 - 5% / (try count + 1): 95% for the 1st idea, 99.5% for the 10th. This is a multiple-testing
  correction. A confirmation has no win share: only the practice period is resampled.
- MAE change: the idea's MAE minus the champion's, so below zero is better. Margin of error:
  how much of a judged idea's MAE change could be chance at its confidence level, read off how
  much the 6 blocks differ. The loop prints both, and the margin goes to the full ledger, never
  to the agent.
- `detect.py CHAMPION.py OTHER.py --task TASK`, before a batch: estimates from the practice
  period how small a drop in MAE the task's judge keeps 80% of the time. On TEPCO's practice
  period the weeks are linked, so the true sizes there are about twice its estimates (finding 14).
- Before TEPCO's next batch, move its as-of date to 2026-11
  (`uv run loop.py advance --to 2026-11 --task tasks/tepco`, Hank's decision). Under 2025-11 its
  24 months of validation would take in the practice period that earlier ideas were chosen on.

## Rules for changing code
- Run everything with `uv run` (for example `uv run loop.py explore 5 --task tasks/town`), not `python3`, and add
  packages with `uv add`. Docker Desktop must be running.
- A fresh checkout has no data: run `uv run tasks/town/scripts/make_data.py --task tasks/town` once.
- The TEPCO store comes from the internet, by hand:
  `uv run tasks/tepco/scripts/fetch.py --task tasks/tepco`. No test may download anything.
- After a change to the framework, check the TEPCO task by hand:
  `uv run tasks/tepco/scripts/check.py --task tasks/tepco` (about 10 s, no network). It
  gives the champion's MAE on the practice period beside TEPCO's forecast's, and writes
  nothing. No test does this.
- The agent's login token is in `.env` (git-ignored). Never print it.
- Before a commit: `uv run ruff check`, `uv run ruff format`, `uv run pyright`.
- All the tests: `uv run pytest` (about 3.5 minutes). Run the file for what you changed first:

  | You changed | Run | Time |
  |---|---|---|
  | `ledger.py` | `tests/test_ledger.py` | Under 1 s, no Docker |
  | `periods()` in the judge, or its command line | `tests/test_periods.py` | Under 1 s, no Docker |
  | The judge's verdict: `block_changes()`, `margin_of_error()` or `compare()` | `tests/test_margin.py` | About 1 s, no Docker |
  | `turn()`, `explore()`, `log()` or the reply schema | `tests/test_loop.py` | About 1 min |
  | The periods, `advance`, `reset`, `holdout` or the brief's template | `tests/test_as_of.py` | About 1 min |
  | The check of the model files against the ledger (`need_in_step()`), `put_back()` or what a command writes | `tests/test_model_files.py` | About 10 s |
  | `confirm()`, `need_confirmable()`, `need_ready()`, `need_new_pair()` or the judge's `ready` | `tests/test_confirm.py` | About 30 s |
  | A sandbox or the messages | `tests/test_sandboxes.py` | About 30 s |
  | `store.py`, `tasks/town/scripts/make_data.py` or `tasks/town/scripts/ingest.py` | `tests/test_store.py` | About 30 s |
  | How a task is named, `Task` in `loop.py`, either file of the brief, or an import in the framework | `tests/test_task.py` | About 10 s |
  | `settings.py`, or a place that uses a setting: the target, the unit, a period length, the reveal lag or `challenge_pct` | `tests/test_settings.py` | About 1.5 min |
  | `tasks/tepco/scripts/fetch.py`, `check_store()` or `reference_miss()` in `tasks/tepco/scripts/check.py`, or the TEPCO task's brief | `tests/test_tepco.py` | About 2 s, no network, no Docker |
  | The decisions or the engine (`simulate()`) in `tasks/town/scripts/research_sim.py` | `tests/test_research_sim.py` | About 1 s, no Docker |
  | `detect.py` (after a change to the judge's verdict too), or the checks in `tasks/town/scripts/detect_sim.py` | `tests/test_detect.py` | About 3 s, no Docker |
  | `tasks/town/scripts/linked_sim.py`: its methods, its links or issue #84's decision rule | `tests/test_linked_sim.py` | About 1 s, no Docker |
  | `tasks/town/scripts/compare_settings.py`, the decision rules of issues #71 and #74 | `tests/test_compare_settings.py` | About 1 s, no Docker |

- Copies that are kept in step by hand:

  | If you change | Change with it |
  |---|---|
  | The judge's walk or the practice period's bootstrap | `docker/model-sandbox/runner.py` and `agent/practice.py` (tests compare them) and `predictions()` in `tasks/town/scripts/loop_sim.py`, which its `errors()` and `research_sim.py` use (no test compares it, and it walks under the town's reveal lag of 1 only) |
  | How the judge cuts a period into weeks (`weeks()`) | `whole_weeks()` in `loop.py`, which gives the brief its week count (`tests/test_periods.py` compares them) |
  | The numpy, pandas, pyarrow or scipy version | `pyproject.toml` and both sandbox Dockerfiles |
  | The scikit-learn or LightGBM version, which only models use | Both sandbox Dockerfiles |

- No code the judge runs goes in the agent's folder (`docs/adr/0003`).
- No Python file outside `tasks/` and `tests/` imports from a task's folder: a test fails
  if one does. A task's scripts may import the framework. No test runs a town's
  simulation or builds its towns: a test may import a simulation's decision functions and
  check them on made-up arrays (`tests/test_research_sim.py`). `docs/working-notes.md` says
  when to run the simulations by hand.
- A function that works on a task is handed it. Nothing reads a task from a global or an
  environment variable, and no test works on `tasks/town` or `tasks/tepco`.
- In `loop.py`, `judge/`, `agent/`, `docker/` and a task's brief, write periods as rules,
  never as dates: a test fails on a written-out date. Everywhere else write dates in ISO 8601
  (`2025-12`).
- The brief is two files joined each turn: the task's `agent/program.md`, which must have a
  `{rules}` line, and `agent/rules.md`. Both are filled in with `str.format`: a brace meant
  to reach the agent as text must be doubled (`{{`), and a misspelt name stops the turn.
- Ruff and pyright skip each task's `agent/model.py`, `agent/challenger.py` and
  `state/history/`: the agent writes those. Never format or edit a file in a task's
  `state/`: it is the record.

## How Hank likes explanations
When using math or formulas, give a plain-English interpretation, a small numeric example
with real numbers, and an analogy or intuition. Minimize symbols and define every variable.

## Communication
- Speak in simple, plain English whenever possible. Lead with non-technical framing (motivation, what changed, what success looks like) and keep math, code paths, and implementation detail in lower sections or appendices.
- Decision rules belong in tables with concrete numerical thresholds, not prose.

## Scratch space
- `scratch/` at the repo root is gitignored and is where anything the work needs but the history does not goes: ad-hoc scripts, probe output, query dumps, run logs, etc.
- Use it instead of `/tmp`.
- One directory per piece of work, named `<YYYY-MM-DD>-<slug>` — the date it was created, never renamed afterwards — with the issue number first in the slug when there is one: `scratch/2026-10-04-99-variance-inflation/`, `scratch/2026-10-04-thriftserver-oom/`. So `ls scratch/` reads oldest to newest, which is the only question ever asked of the folder ("what can go?"), and an issue's work is still found with `ls scratch/ | grep 99`. The date is the directory's birthday, not the date of the thing it is about.
- A dated directory that is worth keeping gets a one-line `README.md` saying what the question was — a month later the slug gives the topic and nothing else.
- A loose file at the top level (`scratch/probe.py`) means throwaway: it may be deleted at any time, by anyone. Anything that should survive goes in a dated directory. Nothing sweeps the folder automatically; pruning is by hand, by date.

## Git conventions
- Unless told otherwise, make the code changes for a PR in a separate git worktree under `.claude/worktrees/` (gitignored), not in the main checkout, which stays on `main` for other work.
- Branches follow [Conventional Branch](https://conventionalbranch.org/)
- Commits follow [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/)

## Code clarity
- For Python code, always use NumPy-style docstrings (`Parameters` / `Returns` / `Raises` sections with the underlined-header format), not Google-style `Args:`.
- Use builtin types (`tuple`, `dict`, `list`, `set`) instead of typing module equivalents (`Tuple`, `Dict`, `List`, `Set`).
- Use `xxx | None` instead of `Optional[xxx]` for optional types.

## Agent skills

### Issue tracker

GitHub Issues on hankehly/autoresearch, via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root, created only when needed. See `docs/agents/domain.md`.
