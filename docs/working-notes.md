# Working notes

Setup, the token, the proxy's log, each test file and what it guards, and the code
checks in full. `CLAUDE.md` has the short version.

- uv manages Python 3.12 and the packages (`pyproject.toml`, `uv.lock`). Run everything with
  `uv run` (for example `uv run loop.py explore 5 --task tasks/town`), not `python3`, and add packages with `uv add`.
  numpy, pandas and pyarrow are pinned to the sandboxes' versions: change them in
  `pyproject.toml` and both sandbox Dockerfiles together. scipy is only for the simulations.
- A fresh checkout has no data: run `uv run tasks/town/scripts/make_data.py --task tasks/town` once. It
  makes the same days every time, and `loop.py` and `judge.py` stop with one line asking for
  it if the store is missing.
- The TEPCO task's store is built from the internet, by hand:
  `uv run tasks/tepco/scripts/fetch.py --task tasks/tepco` (about 60 downloads and 2 minutes
  the first time; later, one for the temperatures and one for each month that has ended).
  It stops with one line if a source cannot give a whole month, for example when TEPCO
  answers 404 for a month it has not published. The months before that one stay written.
  It downloads with `curl`, not Python's `urllib`: on 2026-12-05 Python could not check the
  certificate of the Cabinet Office's site on Hank's Mac (its list of trusted certificates
  was too old), and `curl`, which uses the Mac's Keychain, could.
  `tasks/tepco/README.md` has the columns and the sources.
- After a change to the framework, check the TEPCO task by hand, with Docker running:
  `uv run tasks/tepco/scripts/check.py --task tasks/tepco` (about 10 seconds; no token, and no
  network once the model sandbox's image is built). It is the one place the framework meets real data outside a batch, and no test
  takes its place: the automatic tests run the loop and the judge on the town only. It
  prints the champion's MAE on the practice period only, beside TEPCO's forecast's: on real
  data only judging an idea may score the validation period (`docs/adr/0005`).
  Compare what it prints with the practice row of the first results in
  `tasks/tepco/README.md`. While
  the champion is the baseline and the as-of date is 2026-11, a different MAE after a
  change to the judge's walk, the runner or the store means the change moved an MAE. It
  writes nothing, so it is safe between turns.
- Every command that works on a task needs `--task` and the task's folder. There is no
  default, and no environment variable names one: a command given no task, or a folder that
  is not there, stops with one line. The tests use this: each test file gets a temporary
  task folder outside the repo (the `task` fixture in `tests/conftest.py`), with a data
  store of its own and the as-of date 2025-12, so no test touches `tasks/town` and the
  numbers it expects don't depend on what the town's `state/as_of.txt` says.
- If you had a `data/` folder at the repo root from before tasks were folders, move it:
  `mv data tasks/town/data`. Or build it again with the command above and bring it up to the
  town's as-of date with `tasks/town/scripts/ingest.py`: the days are the same every time.
- `tasks/town/scripts/` holds the town's own programs, outside the main loop. Run each from
  the repo root:

  | Script | Command | `--task` |
  |---|---|---|
  | `make_data.py` | `uv run tasks/town/scripts/make_data.py --task tasks/town` | Needed |
  | `ingest.py` | `uv run tasks/town/scripts/ingest.py --through 2026-06 --task tasks/town` | Needed |
  | `answer_key.py` | `uv run judge/judge.py score val tasks/town/scripts/answer_key.py --as-of 2025-12 --task tasks/town` | Needed: it is a model, and the judge scores it |
  | `loop_sim.py` | `uv run tasks/town/scripts/loop_sim.py` (about 5 minutes), or the same with `advance` (about 16 minutes) | None: it makes its own towns |
  | `bundle_sim.py` | `uv run tasks/town/scripts/bundle_sim.py` (about 30 seconds) | None: it makes its own towns |
  | `research_sim.py` | The smoke test: `uv run tasks/town/scripts/research_sim.py run --out scratch/<date>-smoke --turns 100 --seeds 2 --towns 10` (about 10 seconds). The long batch: `uv run tasks/town/scripts/research_sim.py run --out scratch/<date>-long --strategies accumulation direct --turns 5000 --seeds 30 --towns 100` (more than a day: an accumulation run alone takes 2 to 7 hours; `docs/how-it-works.md` has the times). The lags' true effects: `uv run tasks/town/scripts/research_sim.py lags` (about 6 seconds) | None: it makes its own towns |
  | `detect_sim.py` | At a tiny size: `uv run tasks/town/scripts/detect_sim.py --out scratch/<date>-detect --towns 20 --series 100` (about 5 seconds). In full, without the last two options: about 2 minutes | None: it makes its own towns |
  | `linked_sim.py` | At a tiny size: `uv run tasks/town/scripts/linked_sim.py --out scratch/<date>-linked --series 2000` (about 8 seconds). In full, without the last option: about 4 minutes on 6 cores. `--check METHOD MONTHS` is the final check | None: it makes its own series and towns |

  A task's scripts may import the framework: the town's put the repo root on Python's path,
  three folders up from their own file. The framework imports nothing from a task. No test
  runs the simulations (they are too slow), so after moving or renaming anything they
  import (`judge.py`, `ledger.py`, `make_data.py`, `loop_sim.py`), run them all by hand.
  `research_sim.py`'s smoke test, run twice into two folders, must write the same
  `config.json`, `turns.csv`, `checkpoints.csv` and `confirmations.csv` both times.
- `tests/` holds the tests, which run with pytest. One command from the repo root runs them all:
  `uv run pytest` (about 3.5 minutes; Docker running, no token, no `make_data.py` first). One file:
  `uv run pytest tests/test_store.py`. Tests by name: `uv run pytest -k proxy`. `tests/conftest.py`
  holds what the test files share.
- GitHub runs the tests and the code checks on every pull request and every push to `main`
  (`.github/workflows/ci.yml`: the `pytest` job and the `checks` job). It needs no secret.
- On Linux, a Python program that ends straight after `pd.read_parquet()` on a file's path is
  now and then stopped on its way out: it prints `terminate called without an active exception`
  and its exit code says it failed, though its work was done. pandas opens the file and hands
  pyarrow a Python file, and a pyarrow thread that is still letting go of it when Python shuts
  down ends the program. This failed the `pytest` job about every second run: each judge
  command checks the store's columns, and `bar` ends straight after. So `store.read()` hands
  pyarrow the file's path (`pq.read_table()`), and pyarrow opens the file itself.

  | Measured 2026-12-05 on Linux, 3,000 runs each, 12 at a time | Runs that failed |
  |---|---|
  | The judge's `bar` command, reading with `pd.read_parquet()` | 28 |
  | The judge's `bar` command, reading with `pq.read_table()` | 0 |
  | `pd.read_parquet()`, then half a second of waiting before the end | 0 |

  The two programs that run in a sandbox still read with `pd.read_parquet()`
  (`docker/model-sandbox/runner.py`, `agent/practice.py`): both work for seconds after their
  read, and the last row says that is safe. A new program that reads a file and ends at once
  should read through `store.read()`.
- Code checks read the code without running it. Before a commit, run the first three; the
  `checks` job runs all but the last, and that one runs by itself.

  | Check | Command | What it stops |
  |---|---|---|
  | Ruff lint | `uv run ruff check` (add `--fix` to repair what it can) | Likely mistakes; a function with no return type or no docstring |
  | Ruff format | `uv run ruff format` | Any layout but the formatter's, 100 characters wide |
  | Pyright | `uv run pyright` | A value used as the wrong type, such as one that may be None |
  | zizmor, actionlint | In `ci.yml` | Unsafe settings and mistakes in the workflow file |
  | hadolint | In `ci.yml` | Common Dockerfile mistakes |
  | Pin test | `uv run pytest tests/test_pins.py` | numpy, pandas or pyarrow differing between `pyproject.toml` and a sandbox Dockerfile |
  | gitleaks | By itself before each commit, after `uv run pre-commit install` once per checkout | A commit that holds a secret, such as the token in `.env` |

  The rules, and each rule left out with its reason, are in `pyproject.toml` (`[tool.ruff]`,
  `[tool.pyright]`), `.hadolint.yaml` and `.gitleaks.toml`. Ruff and pyright skip
  each task's `agent/model.py` and `state/history/`: the agent writes those, and a kept idea must never fail a
  style check. A task's `scripts/` are checked like the framework's code: ruff reads every
  file it is not told to skip, and pyright reads `tasks/**/scripts`. Scripts that import
  each other by bare name, as the town's do, need their folder in `extraPaths` and in
  ruff's `src`. Three docker argument lists sit between `# fmt: off` and `# fmt: on`, so each
  setting keeps its reason beside it. The actions in `ci.yml` are pinned to commit hashes:
  to update one, change the hash and the version in the comment beside it.
- Docker Desktop must be running. `uv run loop.py build` builds the three images (`explore`,
  `advance` and `holdout` do it first anyway, and `confirm` builds the model sandbox's); `uv run pytest tests/test_sandboxes.py` checks the isolation
  (about 30 s).
- The three images have one name each on the Mac, whichever checkout built them. A test run
  builds them from its own `docker/` folder. So two git worktrees whose `docker/` folders
  differ must not run tests at the same time: each replaces the other's images, and a test
  then fails now and then on the other checkout's runner. Seen on 2026-12-06, between the
  worktrees of issues #28 and #34.
- The agent sandbox can't use the Mac's Keychain login, so `loop.py explore` needs a token: run
  `claude setup-token` once and `export CLAUDE_CODE_OAUTH_TOKEN=...` in the shell, or put
  `CLAUDE_CODE_OAUTH_TOKEN=...` in `.env` (git-ignored) and run
  `uv run --env-file .env loop.py explore N --task tasks/town`. The sandbox runs `claude -p --model sonnet` with
  Claude Code 2.1.319. In the first real batch (turns 9 to 33) a turn cost $0.03 to $0.12,
  usually about $0.05 (Claude Code's own estimate, `total_cost_usd` in the task's `state/history/`).
- The proxy stays up after a run; `docker exec autoresearch-agent-proxy cat /var/log/squid/access.log`
  lists every request the agent sent through it, until the next run or test run replaces
  the proxy. Attempts to go around the proxy fail without a trace.
- `uv run loop.py reset --task tasks/town` returns to the baseline and to the as-of date the research started
  under, puts the baseline back into both the champion and the challenger, and clears the
  ledger and history. It is also the way to change a task's period
  lengths: `explore`, `confirm`, `advance` and `holdout` refuse lengths other than the ledger was started
  under, and say so in one line.
- If `explore`, `confirm`, `advance` or `holdout` stops with a line such as `challenger.py is not the
  model the ledger names: the ledger names turn 12 as the challenger. Nothing was done. To
  put it back: cp .../state/history/turn_12.py .../agent/challenger.py`, a model file was
  edited by hand, or lost, since the loop last wrote it (issue #61). Run the `cp` the line
  gives, then the command again. Nothing was written, so nothing else needs undoing. Save
  the edited file first if you want to keep it: the loop only takes a model change through
  a turn, which gives it a ledger row. If the line says the history file itself is missing,
  the record is damaged: get the file back from a copy of `state/history/`, or `reset`.
  `reset` is never refused this way.
- Running `confirm` (issue #62): `uv run loop.py confirm --task tasks/town`. No token is
  needed: it starts no agent. It spends one try whatever happens once it has printed its
  `started` line, so run it when the challenger holds the ideas you want judged together.
  It checks everything below before it builds the model sandbox's image, so a refusal or
  a stopped Docker gives one line and no build, and it writes nothing until they pass.
  What its other lines mean:

  | It stops with | What to do |
  |---|---|
  | `there is no ledger` | `explore` first: there is no challenger yet |
  | `The challenger is the champion (turn N): nothing to confirm.` | `explore` until a candidate becomes the new challenger |
  | `this challenger was already confirmed against this champion under the as-of date ...` | The same validation months never judge the same pair twice: `explore` for a new challenger, or `advance` |
  | `the setup is not ready: Docker is not running` | Start Docker Desktop and run it again: no try was spent |
  | `the setup is not ready: the image autoresearch-model-sandbox is missing` | `uv run loop.py build`, then run it again |
  | `...: crashed` after `started` | A model failed in the judge's run: the try is spent. Its error is on the line. Fix the challenger through exploration |

  A confirmation cut short after `started` (Ctrl-C, a timeout) leaves the `started` row
  and no outcome row: the try counts, and the same pair is refused until a new challenger
  or an advance. Both model files are as they were.
- If you change `confirm()`, its checks (`need_confirmable()`, `need_ready()`, `need_new_pair()`) or the judge's `ready`, run
  `tests/test_confirm.py` (about 30 s). Most of it hands `confirm()` a stand-in judge,
  each test on a fresh copy of a task whose champion is turn 0 and challenger turn 1. It
  checks every verdict (kept, thrown away, the judge's error, Ctrl-C while the judge
  compares and while the outcome is written), each refusal and a setup that is not ready
  writing nothing, that a pair is the models' contents and not their turn numbers, that an
  advance lets the same pair be confirmed again, and that confirmation numbers are never
  reused. Its last tests use the real judge and model sandbox: the judge answers `ready`,
  the regression is kept against the 7-day average and becomes the champion, a model that
  crashes in the judge's run is `crashed` and one try, and across `start`, `explore`,
  `confirm`, `advance` and `holdout` only `confirm` asks about the validation period.
- If you change `need_in_step()`, `put_back()` or a command's writes, run
  `tests/test_model_files.py` (about 10 s; a stand-in agent and judge, no model sandbox). It
  checks that a hand-edited or lost model file stops `explore`, `confirm`, `advance` and
  `holdout` with one line naming the history file and writes nothing, that a missing
  `challenger.py` stops them even when the ledger names the champion as the challenger,
  that on the command line a refused command writes nothing, that a turn cut
  short just before or after it writes a `new challenger` row puts back every file it wrote,
  that `start` and `reset` cut short do too, and that `reset` is never refused.
- If you change a sandbox or the messages, run `tests/test_sandboxes.py`. Docker is a
  strong fence for an over-eager agent, not a guarantee against hostile code.
- If you change `ledger.py` (the ledgers' formats, the verdicts or the try count), run
  `tests/test_ledger.py` first: under a second, with no data store, and it passes with
  Docker stopped. It holds the try count's table (8 tries, then 1, 6, 12 and 13 months on),
  checked from rows typed into the test, and the try rule: a row is a try only when it says
  `started`.
- If you change the judge's bootstrap resampling (`resampled_mae_changes()`, `win_share()` or
  `margin_of_error()` in `judge/judge.py`), run `tests/test_margin.py` first: about a
  second, with no data store, and it passes with Docker stopped. On daily absolute errors
  made up in the test, it checks that an idea is kept exactly when its MAE change plus its
  margin of error is below zero: at a confidence level the idea just reaches, at one
  higher by a single resample in 10,000, and for 36 ideas at six confidence levels each.
  `tests/test_loop.py` asks the real judge for turn 3's margins at confidence levels of 95%
  and 99.5%, and expects the 0.073 and 0.109 of issue #32's table. The other 13 numbers of
  that table are in no test. They were measured by hand on 2026-12-05, by calling
  `margin_of_error()` with each confidence level on the daily absolute errors of the town's
  `state/history/turn_33.py`, `turn_19.py` and `turn_3.py` against `turn_1.py`. The town
  was reset on 2026-12-13, so those files are only in git, at commit `addd403`: get one
  with `git show addd403:tasks/town/state/history/turn_33.py`. Then
  `uv run judge/judge.py compare turn_1.py turn_33.py 16 --as-of 2025-12
  --task tasks/town` gives turn 33's MAE change of -0.068 and margin of 0.141 at its own
  confidence level, 99.69%.
- If you change `turn()`, `explore()`, `log()` or the reply schema, run `tests/test_loop.py`
  (about 1 minute; a stand-in agent, no token needed). `turn()` and `explore()` are handed
  their agent and their judge. In that file, turn 1 (a new challenger) and turn 10 (a crash
  in the practice run) are handed the real judge, through one that writes down each
  question, and use the model sandbox. The other 11 turns are handed a stand-in judge with
  fixed, made-up answers: they prove the loop's rules, not the judge. The file checks that
  a candidate at or above `challenge_pct` becomes the challenger and one below it doesn't,
  that the agent's workspace `model.py` is the challenger, that no turn asks the judge
  anything but `practice`, that the champion and the try count never change, and that
  `against` rebuilds the challenger's lineage. Its last tests run `explore()` twice on a
  task of their own, to show that the second run starts from the challenger the first
  left, and that a missing `challenger.py` is made from the champion only when the ledger
  names no other challenger.
- `agent/practice.py` carries its own copy of the judge's walk and bootstrap resampling,
  typed out again, because no code the judge runs is ever in the agent's workspace (reasons
  in `docs/adr/0003`). It reads the target, the unit, the practice period's length and the
  reveal lag from the `settings.json` the loop writes beside it each turn: values only.
  Change the copies together; `tests/test_loop.py` checks that they print the same numbers,
  `tests/test_as_of.py` checks it again after an advance, and `tests/test_settings.py`
  checks it under settings other than the town's. It is the agent's crash check too: a model
  that fails stops it with the model's own error. A separate `check.py` in the agent's
  folder did that until 2026-12-01.
- If you change `periods()` in `judge/judge.py` or the judge's command line, run
  `tests/test_periods.py` first: under a second, with no data store, and it passes with
  Docker stopped. It holds the periods table in `docs/how-it-works.md`, checked from dates
  typed into the test.
- If you change how a task is named on a command line, `Task` in `loop.py`, `store.of()`, or
  either file of the brief, run `tests/test_task.py` (about 10 s). It runs every command with
  no task, with a folder that is not there, with a folder that has no `task.toml` and with a
  missing or misspelt setting, a reveal lag that is not a whole number of 1 or more, or a
  `challenge_pct` above 100, and it holds the SHA-256 of the town's brief as issue #60 wrote
  it: a change to either file of the brief that is meant puts the new number there, which
  the test's failure prints. It checks the brief has no `submit`, no confidence level, no
  try count and no 60-line limit. It also reads every Python file git holds outside
  `tasks/` and `tests/`, and fails if one imports a task's script by name, or anything
  through the name `tasks`.
- If you change the periods, `advance`, `reset`, `holdout` or the brief's templates, run
  `tests/test_as_of.py` (about 1 minute; a temporary task folder). It also
  searches `loop.py`, `judge/`, `agent/`, `docker/` and each task's brief for written-out
  dates and fails if it finds one: write periods as rules there, and dates in ISO 8601 (`2025-12`) everywhere else.
- If you change `settings.py`, or a place that uses a setting (the target, the unit, a
  period length, the reveal lag or `challenge_pct`), run `tests/test_settings.py` (about 1.5 minutes). It
  makes five more tasks with the town's generator: `renamed` (the target called `demand`, in
  GWh), `longer` (that, with periods of 3, 18 and 6 months), `lagged` (`renamed` with a
  reveal lag of 2), and two whose lag leaves one known day, or none, before the practice
  period. The renamed town must get the town's MAEs, the judge and `practice.py` must agree
  under the longer lengths, every MAE printed or written for the agent must be in GWh, a
  target the store has no column for must stop each command with one line, and the loop must
  refuse a ledger's changed lengths until `reset`. For the reveal lag it scores models whose
  guess is an answer they were handed, and compares each MAE with one worked out from the
  store by date: the newest answer must be the one from two days before, on the first scored
  day too, `fit()` must get no later day, and `practice.py` must follow the same rule and
  print the judge's numbers. A model that reads its files must find no day in them that it
  was not handed, and a lag that holds back every day before the practice period must stop
  the judge and `practice.py` with one line. `tests/test_periods.py` checks other lengths
  from typed-in dates, and that 12 months still give the same 52-week bootstrap resamples.
- If you change `store.py`, `tasks/town/scripts/make_data.py` or `tasks/town/scripts/ingest.py`, run
  `tests/test_store.py` (about 30 s). It holds the SHA-256 of the old `judge/full_data.csv`,
  so the days 2023-01-01 to 2025-12-31 can't change unnoticed. `tests/test_size.py` scores a
  20-year, 303-column store; run it with `-s` to see the time printed (about 12 s for the
  validation period, one year).
- If you change `tasks/tepco/scripts/fetch.py`, run `tests/test_tepco.py` (about 2 s). It
  reads made-up files in TEPCO's two layouts, typed into the test in Shift-JIS, and builds
  a store in a temporary task folder from stand-in sites: `build()` is handed the function
  it downloads with. It checks that only whole months are written, that a later run
  changes no month and asks only for the new one, that a file with a day missing is not
  kept, and that TEPCO's forecast stays outside the store. The test file makes `curl` fail
  for itself, so no test can download anything, and it passes with Docker stopped. The real files are not tested: after a
  change, run the command above by hand on a copy of the task's folder with an empty
  `data/`. `fetch.py` is on pytest's path, pyright's `extraPaths` and ruff's `src`
  (`pyproject.toml`), so the test can `import fetch`.
  The same file checks two more of the task's parts, on made-up data: the brief's table
  names the columns the built store has, and the two plain functions of `check.py` work on
  stores written into the test. `check_store()` must refuse a store with a month or a day
  missing, a day held twice, a day in another month's folder, rows out of order or an empty
  cell, and `reference_miss()` must give 0.2 GW for forecasts typed into the test. What
  `check.py` prints, the task's baseline and its as-of date are in no test: run the command
  by hand. The file reads two files of `tasks/tepco`, its settings and its brief, and
  writes none.
- If you change `tasks/town/scripts/research_sim.py`, run `tests/test_research_sim.py`
  (about 1 s, Docker stopped). It checks each of the simulator's decisions on made-up
  arrays: the practice gate and the validation verdict against the judge's own
  `win_share()` and `bar()`, when a confirmation is due and when it is refused, the direct
  strategy's refusal, what a keep and a throw-away do, with and without a reset, the true
  verdicts and outcomes, that the truth covers the same months whatever the run's lengths,
  the days the parallel towns start and end on, and that no two banks share a town. Then it runs
  three whole lifecycles, one per strategy, through the simulator's engine with a stand-in lab of made-up
  arrays. It builds no town and runs no simulation. `research_sim.py` is on pytest's path
  (`pyproject.toml`), so the test can `import research_sim`; importing it reads the town's
  `task.toml` and writes nothing.
- If you change `tasks/town/scripts/compare_settings.py`, run
  `tests/test_compare_settings.py` (about 1 s, Docker stopped). It checks the decision rules
  of issues #71 and #74 on made-up batches: the three conditions at their edges, the
  false-positive counts the rule was agreed on, which winner goes forward, batches split by
  seed, the settings that never win, and the batches that are refused.
- If you change `detect.py` or `tasks/town/scripts/detect_sim.py`, run `tests/test_detect.py`
  (about 3 s, Docker stopped). It checks the estimate by hand and against the judge's own
  verdicts on made-up errors, that the simulation's upper bound is the judge's, that the
  estimate reads practice alone, and issue #75's three checks at their edges. No test runs
  `detect.py` on a task: do that by hand, with Docker running.
- If you change `tasks/town/scripts/linked_sim.py`, run `tests/test_linked_sim.py` (about 1 s,
  Docker stopped). It checks that each made-up link is as strong as it says, that `weeks` gives
  the judge's own verdicts and margins, that the t-test is scipy's, and issue #84's decision
  rule at its edges. The final check uses `town_misses()` of `detect_sim.py`.
- A model gets its `history` without a copy being made (pandas copy-on-write, switched on
  in `runner.py` and `agent/practice.py`). Writing to `history` is safe: the
  next call still sees the original table. Known cost that stays: the runner rebuilds its
  table once per revealed day.
