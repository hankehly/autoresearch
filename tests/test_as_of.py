"""Proves that the periods follow the as-of date, and that an advance moves them. Run it from the repo root:

    uv run pytest tests/test_as_of.py

Everything here happens in the test file's own task folder (see task in conftest.py), with a
data store, an as-of date and ledgers of its own. So tasks/town is never touched. The judge
and the model sandbox are the real ones. Only the agent
is replaced: a stand-in that changes model.py and returns a reply, as Claude Code would, so
no login token is needed. About 1 minute.

Each turn explores (docs/adr/0005): a candidate that beats the challenger on the practice
period becomes the new challenger, and nothing a turn does changes the champion. So an
advance measures the challenger, and the holdout scores the baseline alone: no idea is
kept until a confirmation keeps one.

An advance and the holdout are each handed a judge, as a turn is. Where a test reads which
questions one asked, it is handed a judge that writes each down and passes it on to the real
one, so the test can show that neither scores the validation period (docs/adr/0005).

The sections follow one store and one as-of date through time, step by step, as a person
would: make_data.py, a turn, six months arrive, an advance, a turn, one more month arrives,
another advance, a turn, the holdout, a reset, and an advance to a chosen month. Each step is a fixture that asks for the step
before it and records what it saw, so a test reads its step's record and can run alone.
"""

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import judge
import ledger
import loop
import settings
import store

ROOT = Path(__file__).resolve().parent.parent


def run(task, *command) -> subprocess.CompletedProcess:
    """Run one of the repo's scripts on a task from the repo root, the way a person would, but
    with no login token: nothing here may start a real agent turn.

    Parameters
    ----------
    task : loop.Task
        The task the script is told to work on, with --task.
    *command : str
        The script and its other arguments, as typed after `uv run`.

    Returns
    -------
    subprocess.CompletedProcess
        The finished run, with what it printed.
    """
    no_token = {
        name: value for name, value in os.environ.items() if name != "CLAUDE_CODE_OAUTH_TOKEN"
    }
    return subprocess.run(
        [sys.executable, *command, "--task", str(task.folder)],
        cwd=ROOT,
        env=no_token,
        capture_output=True,
        text=True,
    )


def periods(task, as_of) -> dict:
    """Ask the judge for a task's periods, with `judge.py periods`.

    Parameters
    ----------
    task : loop.Task
        The task.
    as_of : str
        The as-of date to ask about. The judge is told it: it never reads the as-of file.

    Returns
    -------
    dict
        "as_of", the as-of date, and for each period its first month, its last month and
        how many months it has. If the judge stopped: "stopped", the line it stopped with.
    """
    printed = run(task, "judge/judge.py", "periods", "--as-of", as_of)
    if printed.returncode != 0:
        return {"stopped": printed.stderr.strip()}
    found = json.loads(printed.stdout)
    return {
        name: months if name == "as_of" else (months[0], months[-1], len(months))
        for name, months in found.items()
    }


def score(task, period, model_path, as_of) -> float | None:
    """Score a model on one period of a task, with `judge.py score`.

    Parameters
    ----------
    task : loop.Task
        The task.
    period : str
        "practice", "val" or "holdout".
    model_path : Path
        The model to score.
    as_of : str
        The as-of date the period is counted back from.

    Returns
    -------
    float or None
        Its average miss in MWh, or None if the judge printed no score.
    """
    scored = run(task, "judge/judge.py", "score", period, str(model_path), "--as-of", as_of)
    return json.loads(scored.stdout or "{}").get("mae")


# Turns 0, 1 and 3 of the example run, as in tests/test_loop.py.
BASELINE = """
def fit(history) -> None:
    return None


def predict(state, history, today) -> float:
    return history["load"].tail(7).mean()
"""

REGRESSION = """
import numpy as np
import pandas as pd


def _features(dates, temps) -> np.ndarray:
    dow = np.asarray(pd.DatetimeIndex(dates).dayofweek)
    t = np.asarray(temps, dtype=float)
    cols = [(dow == d).astype(float) for d in range(7)]
    cols += [np.maximum(17 - t, 0), np.maximum(t - 21, 0)]
    return np.column_stack(cols)


def fit(history) -> np.ndarray:
    X = _features(history["date"], history["temp_forecast"])
    return np.linalg.lstsq(X, history["load"].to_numpy(float), rcond=None)[0]


def predict(state, history, today) -> float:
    X = _features([today["date"]], [today["temp_forecast"]])
    return float(X[0] @ state)
"""

WITH_YESTERDAY = """
import numpy as np
import pandas as pd


def _features(dates, temps, prev) -> np.ndarray:
    dow = np.asarray(pd.DatetimeIndex(dates).dayofweek)
    t = np.asarray(temps, dtype=float)
    p = np.asarray(prev, dtype=float)
    cols = [(dow == d).astype(float) for d in range(7)]
    cols += [np.maximum(17 - t, 0), np.maximum(t - 21, 0)]
    cols += [np.maximum(17 - p, 0), np.maximum(p - 21, 0)]
    return np.column_stack(cols)


def fit(history) -> np.ndarray:
    t = history["temp_forecast"].to_numpy(float)
    prev = np.r_[t[0], t[:-1]]
    X = _features(history["date"], t, prev)
    return np.linalg.lstsq(X, history["load"].to_numpy(float), rcond=None)[0]


def predict(state, history, today) -> float:
    prev = history["temp_forecast"].iloc[-1] if len(history) else today["temp_forecast"]
    X = _features([today["date"]], [today["temp_forecast"]], [prev])
    return float(X[0] @ state)
"""

CRASHES = """
def fit(history) -> None:
    raise ValueError("this model can't be measured")


def predict(state, history, today) -> float:
    return 100.0
"""

# This model says which is its newest month, as its guess: month=2024-06 comes back as 202406.
NAMES_ITS_NEWEST_MONTH = """
import os


def fit(history) -> None:
    return None


def predict(state, history, today) -> float:
    return float(max(os.listdir("/data")).removeprefix("month=").replace("-", ""))
"""


@pytest.fixture(scope="module")
def models(tmp_path_factory) -> dict[str, Path]:
    """Save the test models that the judge scores from a file.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        pytest's own fixture, which makes temporary folders.

    Returns
    -------
    dict[str, Path]
        Where each model was saved, by name: "baseline", "regression" and "newest".
    """
    folder = tmp_path_factory.mktemp("models")
    paths = {}
    for name, code in [
        ("baseline", BASELINE),
        ("regression", REGRESSION),
        ("newest", NAMES_ITS_NEWEST_MONTH),
    ]:
        paths[name] = folder / f"{name}.py"
        paths[name].write_text(code)
    return paths


# The scores a model should get under each as-of date. Those for 2025-12 are the example run's
# (tasks/town/state/ledger.tsv and the README's table). The later ones were worked out once, by a separate
# script that had each period's months typed in by hand and never called the judge.
#                       practice  val    holdout
EXPECTED = {
    "2025-12": {"baseline": (5.656, 5.782, 5.819), "regression": (3.036, 2.915, 2.751)},
    "2026-06": {"baseline": (5.696, 5.802, 5.610), "regression": (2.970, 2.768, 2.670)},
    "2026-07": {"baseline": (5.650, 5.801, 5.877), "regression": (2.917, 2.807, 2.721)},
}

# The table in issue #4: each period's first month, last month and number of months.
PERIODS = {
    "2025-12": {
        "as_of": "2025-12",
        "training": ("2023-01", "2023-06", 6),
        "practice": ("2023-07", "2024-06", 12),
        "val": ("2024-07", "2025-06", 12),
        "holdout": ("2025-07", "2025-12", 6),
    },
    "2026-06": {
        "as_of": "2026-06",
        "training": ("2023-01", "2023-12", 12),
        "practice": ("2024-01", "2024-12", 12),
        "val": ("2025-01", "2025-12", 12),
        "holdout": ("2026-01", "2026-06", 6),
    },
}


# --- No date is written into the code or the brief ----------------------------------------
# The periods come from the as-of date, so a date typed into these files would go stale at the
# next advance. A written-out date is a four-digit year, or two month names side by side.
# Of a task, only its brief is searched. Its ledgers are records, whose as_of column holds
# months, and its champion is the agent's code.

MONTH = "(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
WRITTEN_DATE = re.compile(rf"\b(?:19|20)\d\d\b|\b{MONTH}\W{{0,3}}{MONTH}\b")


def test_no_written_out_date_in_loop_py_judge_agent_docker_or_a_tasks_brief():
    searched = [ROOT / "loop.py", *sorted(ROOT.glob("tasks/*/agent/program.md"))]
    for folder in ("judge", "agent", "docker"):
        # the code, the loop's rules and the sandboxes' files. Nothing else: a stray file that isn't text would stop the search
        searched += [
            path
            for path in sorted((ROOT / folder).rglob("*"))
            if path.suffix in (".py", ".md", ".conf") or path.name == "Dockerfile"
        ]
    dates_found = []
    for path in searched:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if WRITTEN_DATE.search(line):
                dates_found.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:60]}")
    assert dates_found == []


def test_the_search_itself_finds_a_year_a_month_beside_a_year_and_two_months_side_by_side():
    assert all(
        WRITTEN_DATE.search(text)
        for text in ("through 2024-06", "Jul 2023", "Jan-Jun", "July - December")
    )


# --- As-of date 2025-12: the periods are the ones the code used to list, so no score changes ---


@pytest.fixture(scope="module")
def made(task) -> subprocess.CompletedProcess:
    """Run make_data.py on the test file's task, as a person does once after a fresh checkout.

    Parameters
    ----------
    task : loop.Task
        The test file's task.

    Returns
    -------
    subprocess.CompletedProcess
        The finished run. The task's store then holds 2023-01 to 2025-12.
    """
    return run(task, "tasks/town/scripts/make_data.py")


@pytest.fixture(scope="module")
def at_2025_12(task, made, models) -> dict:
    """Ask the judge for the periods and the two models' scores, under the as-of date 2025-12.

    Parameters
    ----------
    task : loop.Task
        The test file's task.
    made : subprocess.CompletedProcess
        The step before: the store holds 2023-01 to 2025-12.
    models : dict[str, Path]
        The saved test models.

    Returns
    -------
    dict
        "periods", what `judge.py periods` printed, and "scores": for "baseline" and
        "regression", the practice, validation and holdout scores.
    """
    # what the loop would tell the judge: the task's as-of file says 2025-12
    as_of = loop.read_as_of(task)
    return {
        "periods": periods(task, as_of),
        "scores": {
            name: tuple(
                score(task, period, models[name], as_of)
                for period in ("practice", "val", "holdout")
            )
            for name in ("baseline", "regression")
        },
    }


def test_make_data_py_fills_a_temporary_store(made):
    assert made.returncode == 0, made.stderr[-300:]


def test_as_of_2025_12_the_periods_are_the_first_column_of_the_issues_table(at_2025_12):
    assert at_2025_12["periods"] == PERIODS["2025-12"]


@pytest.mark.parametrize("name", ["baseline", "regression"])
def test_as_of_2025_12_the_model_scores_as_it_always_has_on_practice_validation_and_holdout(
    name, at_2025_12
):
    assert at_2025_12["scores"][name] == EXPECTED["2025-12"][name]


# --- The judge stops when the store can't fill the periods -------------------------------


@pytest.fixture(scope="module")
def judge_stopped(task, at_2025_12, models) -> dict:
    """Ask the judge about two as-of dates the store can't serve. Nothing is written to ask:
    the as-of file says 2025-12 throughout.

    Parameters
    ----------
    task : loop.Task
        The test file's task.
    at_2025_12 : dict
        The step before: the store ends at 2025-12.
    models : dict[str, Path]
        The saved test models.

    Returns
    -------
    dict
        "store_too_short", the line the judge stopped with under 2026-06, and "score_run",
        its attempt to score then. "nothing_to_learn_from", the line it stopped with under
        2025-06: counting back from there, the practice period starts at the store's first month.
    """
    baseline = str(models["baseline"])
    return {
        "store_too_short": periods(task, "2026-06").get("stopped", ""),
        "score_run": run(task, "judge/judge.py", "score", "val", baseline, "--as-of", "2026-06"),
        "nothing_to_learn_from": periods(task, "2025-06").get("stopped", ""),
    }


def test_the_judge_stops_with_one_line_if_the_store_does_not_reach_the_as_of_date(judge_stopped):
    stopped = judge_stopped["store_too_short"]
    assert len(stopped.splitlines()) == 1
    assert "2026-06" in stopped and "2025-12" in stopped


def test_and_it_scores_nothing_then(judge_stopped):
    assert judge_stopped["score_run"].returncode != 0
    assert judge_stopped["score_run"].stdout == ""


def test_the_judge_stops_with_one_line_if_the_store_has_no_month_before_the_practice_period(
    judge_stopped,
):
    stopped = judge_stopped["nothing_to_learn_from"]
    assert len(stopped.splitlines()) == 1
    assert "before the practice period, 2023-01 to 2023-12" in stopped


# --- A stand-in for the agent, and what the tests read of the task -------------------------

PRACTICE = ("practice_against", "practice", "practice_wins")
VALIDATION = ("val_mae", "win_pct", "bar_pct")


def play(task, model_code) -> tuple[dict[str, str], str]:
    """Run a task's next exploration turn. The stand-in agent writes model_code over model.py.

    Parameters
    ----------
    task : loop.Task
        The task.
    model_code : str
        The model the stand-in agent leaves in its workspace.

    Returns
    -------
    tuple[dict[str, str], str]
        The turn's row in the full ledger, and the brief (program.md) the stand-in agent
        found in its workspace.
    """
    found = {}

    def stand_in(task, work, as_of) -> dict:
        found["brief"] = (work / "program.md").read_text()
        (work / "model.py").write_text(model_code)
        return {
            "structured_output": {
                "idea": "an idea worth trying",
                "lesson": "What this turn taught me.",
                "practice": None,
            }
        }

    # the turn is handed the stand-in agent and the real judge
    loop.turn(task, ledger.last_turn(ledger.read(task.ledger)) + 1, stand_in, loop.judge)
    return ledger.read(task.ledger)[-1], found["brief"]


def cells(row, *names) -> list[str]:
    """Pick cells from a ledger row.

    Parameters
    ----------
    row : dict[str, str]
        A row of the full ledger.
    *names : str
        The columns wanted.

    Returns
    -------
    list[str]
        Their cells, in the order asked for.
    """
    return [row[name] for name in names]


def stops(action, *args) -> str:
    """Run something that may stop the program, such as loop.advance.

    Parameters
    ----------
    action : Callable
        What to run.
    *args
        What to hand it: for loop.advance, the task and the judge.

    Returns
    -------
    str
        The line it stopped with, or "" if it ran to the end.
    """
    try:
        action(*args)
    except SystemExit as stop:
        return str(stop.code)
    return ""


def agent_ledger(task) -> list[str]:
    """Read the agent's copy of a task's ledger.

    Parameters
    ----------
    task : loop.Task
        The task.

    Returns
    -------
    list[str]
        Its lines: two comment lines, the column names, then one line per row.
    """
    return task.agent_ledger.read_text().splitlines()


def in_agent_sandbox(task, work, *command) -> str:
    """Run a command in an agent sandbox with the agent's months at /data and no network.
    Its workspace holds practice.py, the settings.json the loop writes, the regression as
    challenger.py and WITH_YESTERDAY as model.py.

    Parameters
    ----------
    task : loop.Task
        The task whose months the sandbox gets.
    work : Path
        An empty folder, which becomes the sandbox's workspace.
    *command : str
        The command to run in the workspace.

    Returns
    -------
    str
        What the command printed, or the end of its error.
    """
    # pytest makes its folders readable by you alone. On Linux the sandbox's user is not you
    # (Docker on a Mac lets it in anyway), so let others read this one.
    work.chmod(0o755)
    shutil.copy(ROOT / "agent" / "practice.py", work / "practice.py")
    loop.write_settings(task, work)
    (work / "challenger.py").write_text(REGRESSION)
    (work / "model.py").write_text(WITH_YESTERDAY)
    ran = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--network",
            "none",
            "-v",
            f"{work}:/work",
            *store.mounts(task.store, loop.agent_months(task, loop.read_as_of(task))),
            "autoresearch-agent-sandbox",
            *command,
        ],
        capture_output=True,
        text=True,
    )
    return ran.stdout or ran.stderr[-300:]


# --- Before any advance: every row records the as-of date 2025-12 --------------------------


@pytest.fixture(scope="module")
def turn_1(task, judge_stopped) -> dict:
    """Start the ledgers from the baseline (loop.start()) and play turn 1: the regression,
    under 2025-12.

    Parameters
    ----------
    task : loop.Task
        The test file's task, which has no champion yet.
    judge_stopped : dict
        The step before: the as-of date is 2025-12 again.

    Returns
    -------
    dict
        "row", turn 1's row in the full ledger; "rows", the full ledger; "agent_ledger", the
        lines of the agent's copy; "brief", the program.md in the agent's workspace; and
        "template", the task's own brief, agent/program.md in its folder.
    """
    task.champion.write_text(BASELINE)
    loop.start(task, loop.judge)
    row, brief = play(task, REGRESSION)
    return {
        "row": row,
        "rows": ledger.read(task.ledger),
        "agent_ledger": agent_ledger(task),
        "brief": brief,
        "template": task.brief.read_text(),
    }


def test_turn_1_under_2025_12_the_regression_is_the_new_challenger_with_the_score_it_always_had(
    turn_1,
):
    assert cells(turn_1["row"], "turn", "verdict", "practice", "val_mae") == [
        "1",
        "new challenger",
        "3.036",
        "-",
    ]


def test_both_rows_so_far_record_the_as_of_date_they_were_measured_under(turn_1):
    assert [row["as_of"] for row in turn_1["rows"]] == ["2025-12", "2025-12"]


def test_the_agents_copy_has_the_as_of_column_too(turn_1):
    assert turn_1["agent_ledger"][2].split("\t")[:3] == ["turn", "event", "as_of"]
    assert turn_1["agent_ledger"][4].split("\t")[:3] == ["1", "explore", "2025-12"]


def test_the_brief_in_the_workspace_has_its_dates_filled_in(turn_1):
    # data 2023-01 to 2024-06, practice 2023-07 to 2024-06
    brief = turn_1["brief"]
    assert "`/data` holds 2023-01 to 2024-06" in brief
    assert "practice period, 2023-07 to 2024-06" in brief
    assert "/data/month=2023-01/part.parquet" in brief
    assert "on the 12 months after your data ends" in brief
    assert "of their 52 weeks" in brief
    assert [line for line in brief.splitlines() if "{" in line] == []  # no {name} is left unfilled


def test_the_tasks_own_brief_is_a_template_and_names_no_date(turn_1):
    assert "{data_first} to {data_last}" in turn_1["template"]


# --- Months that arrive move nothing ------------------------------------------------------


@pytest.fixture(scope="module")
def six_months_arrived(task, turn_1) -> dict:
    """Run `ingest.py --through 2026-06`, and ask where the periods and the agent's months are.

    Parameters
    ----------
    task : loop.Task
        The test file's task.
    turn_1 : dict
        The step before: one new challenger, under the as-of date 2025-12.

    Returns
    -------
    dict
        "run", the finished ingest; "newest", the store's newest month; "periods", what
        `judge.py periods` printed; and "agent_newest", the newest month the agent has.
    """
    ingest = run(task, "tasks/town/scripts/ingest.py", "--through", "2026-06")
    return {
        "run": ingest,
        "newest": store.months(task.store)[-1],
        "periods": periods(task, loop.read_as_of(task)),
        "agent_newest": loop.agent_months(task, loop.read_as_of(task))[-1],
    }


def test_ingest_through_2026_06_adds_six_months_to_the_store(six_months_arrived):
    assert six_months_arrived["run"].returncode == 0, six_months_arrived["run"].stderr[-300:]
    assert six_months_arrived["newest"] == "2026-06"


def test_the_periods_stay_where_they_were_the_as_of_date_is_still_2025_12(six_months_arrived):
    assert six_months_arrived["periods"] == PERIODS["2025-12"]


def test_the_agents_months_still_end_at_2024_06(six_months_arrived):
    assert six_months_arrived["agent_newest"] == "2024-06"


# --- loop.advance(task): an advance happens whole or not at all ------------------------------


def interrupted(*values) -> None:
    """Stands in for ledger.agent_copy() when Ctrl-C arrives after the full ledger got its row
    and before the agent's copy is rewritten."""
    raise KeyboardInterrupt


def files_an_advance_writes(task) -> list[bytes]:
    """Read the three files an advance writes: the as-of file and the two ledgers.

    Parameters
    ----------
    task : loop.Task
        The test file's task.

    Returns
    -------
    list[bytes]
        The contents of the as-of file, the full ledger and the agent's copy, in that order.
    """
    return [path.read_bytes() for path in (task.as_of_file, task.ledger, task.agent_ledger)]


@pytest.fixture(scope="module")
def advances_cut_short(six_months_arrived, task) -> dict:
    """Try three advances that can't finish: one whose challenger crashes, one interrupted
    while the challenger is measured, and one interrupted while it writes the ledgers. None
    changes the challenger, which is still the regression.

    Parameters
    ----------
    six_months_arrived : dict
        The step before: the store reaches 2026-06, and the as-of date is still 2025-12.
    task : loop.Task
        The test file's task.

    Returns
    -------
    dict
        "before", the three files an advance writes, as they were. "crashed", the line the
        first advance stopped with, and "after_crashed", the three files after it.
        "measured_under", the as-of date the second advance asked for the challenger's score
        under, "as_of_file_then", what the as-of file said at that moment, and
        "after_measuring", the three files after it. "after_interrupted", the three files
        after the third.
    """
    seen: dict[str, Any] = {"before": files_an_advance_writes(task)}

    def crashing(task, command, *args) -> dict:
        """Stands in for loop.judge(): the challenger fails when it is scored, as a model
        that crashes does. (Editing challenger.py to crash would be refused first: it would
        no longer be the model the ledger names.)"""
        if command != "score":
            return loop.judge(task, command, *args)
        return {"error": "RuntimeError: no guess today"}

    seen["crashed"] = stops(loop.advance, task, crashing)
    seen["after_crashed"] = files_an_advance_writes(task)

    def interrupted_while_measuring(task, command, *args) -> dict:
        """Stands in for loop.judge(): Ctrl-C arrives while the challenger is scored."""
        if command != "score":
            return loop.judge(task, command, *args)
        seen["measured_under"] = args[-1]  # the as-of date: the last of what follows "score"
        seen["as_of_file_then"] = task.as_of_file.read_text()
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        loop.advance(task, interrupted_while_measuring)
    seen["after_measuring"] = files_an_advance_writes(task)

    with pytest.MonkeyPatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(ledger, "agent_copy", interrupted)
        loop.advance(task, loop.judge)
    seen["after_interrupted"] = files_an_advance_writes(task)
    return seen


def test_an_advance_that_cant_measure_the_challenger_stops_and_leaves_the_as_of_date_and_the_ledger_as_they_were(
    advances_cut_short,
):
    assert "could not be measured" in advances_cut_short["crashed"]
    assert advances_cut_short["before"][0] == b"2025-12\n"
    assert advances_cut_short["after_crashed"] == advances_cut_short["before"]


def test_an_advance_measures_the_challenger_under_the_new_date_while_the_as_of_file_still_holds_the_old_one(
    advances_cut_short,
):
    assert advances_cut_short["measured_under"] == "2026-06"
    assert advances_cut_short["as_of_file_then"] == "2025-12\n"
    assert advances_cut_short["after_measuring"] == advances_cut_short["before"]


def test_an_advance_interrupted_while_it_writes_the_ledgers_leaves_the_as_of_date_and_both_ledgers_as_they_were(
    advances_cut_short,
):
    assert advances_cut_short["after_interrupted"] == advances_cut_short["before"]


# --- loop.advance(task): the as-of date moves to the store's newest month ---------------------


@pytest.fixture(scope="module")
def advanced_to_2026_06(advances_cut_short, task, recording_judge) -> dict:
    """Advance: loop.advance(), with the store reaching 2026-06.

    Parameters
    ----------
    advances_cut_short : dict
        The step before: the as-of date is still 2025-12, and the challenger is the regression.
    task : loop.Task
        The test file's task.
    recording_judge : Callable
        The fixture in conftest.py: a real judge that writes down each question.

    Returns
    -------
    dict
        "stopped", the line the advance stopped with ("" if it ran to the end); "asked", the
        questions it asked the judge; "as_of", the text of the as-of file; "periods", what
        `judge.py periods` printed; "rows", the full ledger; "agent_ledger", the lines of the
        agent's copy; "champion", the task's agent/model.py; and "challenger", its
        agent/challenger.py.
    """
    asked = []
    stopped = stops(loop.advance, task, recording_judge(asked))
    return {
        "asked": asked,
        "stopped": stopped,
        "as_of": task.as_of_file.read_text(),
        "periods": periods(task, loop.read_as_of(task)),
        "rows": ledger.read(task.ledger),
        "agent_ledger": agent_ledger(task),
        "champion": task.champion.read_text(),
        "challenger": task.challenger.read_text(),
    }


def test_advance_as_of_txt_reads_2026_06(advanced_to_2026_06):
    assert advanced_to_2026_06["stopped"] == ""
    assert advanced_to_2026_06["as_of"] == "2026-06\n"


def test_advance_the_periods_are_the_second_column_of_the_issues_table(advanced_to_2026_06):
    assert advanced_to_2026_06["periods"] == PERIODS["2026-06"]


def test_advance_one_advanced_row_with_no_turn_number_under_the_new_as_of_date(advanced_to_2026_06):
    rows = advanced_to_2026_06["rows"]
    assert cells(rows[-1], "turn", "as_of", "verdict") == ["-", "2026-06", "advanced"]
    assert len(rows) == 3


def test_advance_its_row_is_the_advance_event_measured_against_nothing(advanced_to_2026_06):
    row = advanced_to_2026_06["rows"][-1]
    assert cells(row, "event", "against", "confirmation") == ["advance", "-", "-"]


def test_advance_the_row_holds_the_challengers_mae_on_the_new_practice_period(
    advanced_to_2026_06,
):
    # 2.970
    row = advanced_to_2026_06["rows"][-1]
    assert float(row["practice"]) == EXPECTED["2026-06"]["regression"][0]


def test_advance_the_row_has_no_validation_number(advanced_to_2026_06):
    row = advanced_to_2026_06["rows"][-1]
    assert cells(row, "val_mae", "win_pct", "bar_pct", "margin") == ["-", "-", "-", "-"]


def test_advance_asks_the_judge_nothing_on_the_validation_period(
    advanced_to_2026_06, on_validation
):
    asked = advanced_to_2026_06["asked"]
    assert asked, "advance() was handed the recording judge, so it asked it something"
    assert on_validation(asked) == []


def test_advance_asks_for_the_new_periods_and_the_challengers_practice_mae_and_nothing_else(
    advanced_to_2026_06, task
):
    assert advanced_to_2026_06["asked"] == [
        ("periods", "--as-of", "2026-06"),
        ("score", "practice", task.challenger, "--as-of", "2026-06"),
    ]


def test_advance_old_rows_are_not_measured_again(advanced_to_2026_06, turn_1):
    assert advanced_to_2026_06["rows"][:2] == turn_1["rows"]


def test_advance_neither_model_changes(advanced_to_2026_06):
    assert (advanced_to_2026_06["champion"], advanced_to_2026_06["challenger"]) == (
        BASELINE,
        REGRESSION,
    )


def test_agents_copy_the_top_lines_give_the_challengers_new_practice_score_and_the_threshold(
    advanced_to_2026_06,
):
    assert advanced_to_2026_06["agent_ledger"][:2] == [
        "# Challenger: turn 1, practice MAE 2.97 MWh",
        "# To replace the challenger, a candidate needs a win share of at least 90% over the practice bootstrap resamples.",
    ]


def test_agents_copy_the_advanced_row_shows_the_new_practice_score_and_no_validation_number(
    advanced_to_2026_06,
):
    row = dict(
        zip(ledger.AGENT_COLUMNS, advanced_to_2026_06["agent_ledger"][-1].split("\t"), strict=True)
    )
    assert cells(row, *PRACTICE, "verdict") == [
        "-",
        "2.97",
        "-",
        "advanced",
    ]
    assert "2.768" not in "\n".join(advanced_to_2026_06["agent_ledger"])  # its validation MAE


# --- After the advance: the agent and the judge work on the new periods --------------------


@pytest.fixture(scope="module")
def turn_2(advanced_to_2026_06, task, tmp_path_factory) -> dict:
    """Under the as-of date 2026-06: look into the agent sandbox, play turn 2 (WITH_YESTERDAY),
    and try a second advance.

    Parameters
    ----------
    advanced_to_2026_06 : dict
        The step before: the as-of date is 2026-06.
    task : loop.Task
        The test file's task.
    tmp_path_factory : pytest.TempPathFactory
        pytest's own fixture, which makes temporary folders.

    Returns
    -------
    dict
        "months", the month folders the agent sandbox holds; "practice", the three numbers
        practice.py prints there for the regression against WITH_YESTERDAY; "row" and
        "brief", turn 2's row and brief; "second_advance", the line a second advance stopped
        with; and "as_of" and "rows", the as-of file and the full ledger after it.
    """
    months = sorted(in_agent_sandbox(task, tmp_path_factory.mktemp("agent"), "ls", "/data").split())
    printed = in_agent_sandbox(
        task, tmp_path_factory.mktemp("agent"), "python", "practice.py", "challenger.py", "model.py"
    )
    lines = [line.split() for line in printed.splitlines() if ":" in line]
    row, brief = play(task, WITH_YESTERDAY)
    return {
        "months": months,
        "practice": {words[0].rstrip(":"): float(words[1]) for words in lines},
        "row": row,
        "brief": brief,
        "second_advance": stops(loop.advance, task, loop.judge),
        "as_of": task.as_of_file.read_text(),
        "rows": ledger.read(task.ledger),
    }


def test_the_agent_sandbox_holds_data_through_2024_12_24_months_from_2023_01(turn_2):
    months = turn_2["months"]
    assert (len(months), months[:1], months[-1:]) == (24, ["month=2023-01"], ["month=2024-12"])


def test_practice_py_scores_the_newest_12_months_of_that_data(turn_2):
    # 2024-01 to 2024-12: 2.970 against 2.922, won 86.18%
    assert turn_2["practice"] == {"challenger_mae": 2.97, "model_mae": 2.922, "wins_pct": 86.18}


def test_a_turn_after_the_advance_its_row_is_turn_2_under_the_as_of_date_2026_06(turn_2):
    assert cells(turn_2["row"], "turn", "as_of") == ["2", "2026-06"]


def test_that_turn_the_loop_measured_the_same_practice_numbers_as_practice_py_too_few_wins_to_replace_the_challenger(
    turn_2,
):
    assert cells(turn_2["row"], *PRACTICE, "verdict", *VALIDATION) == [
        "2.97",
        "2.922",
        "86.18",
        "dropped on practice",
        "-",
        "-",
        "-",
    ]


def test_that_turn_the_brief_named_the_new_dates(turn_2):
    # data 2023-01 to 2024-12 and practice 2024-01 to 2024-12
    assert "`/data` holds 2023-01 to 2024-12" in turn_2["brief"]
    assert "practice period, 2024-01 to 2024-12" in turn_2["brief"]


def test_a_second_advance_stops_nothing_newer_to_advance_to(turn_2):
    assert "Nothing to advance to" in turn_2["second_advance"]
    assert turn_2["as_of"] == "2026-06\n"
    assert len(turn_2["rows"]) == 4


# --- One more month arrives: before the next advance it is mounted nowhere -------------------


def newest_month_in_the_model_sandbox(task, model_path, period) -> float:
    """Start a model sandbox for one period and ask the model that names its newest month.

    Parameters
    ----------
    task : loop.Task
        The task whose store the sandbox's months come from.
    model_path : Path
        The saved NAMES_ITS_NEWEST_MONTH model.
    period : str
        The period the sandbox is opened for: "practice", "val" or "holdout".

    Returns
    -------
    float
        Its newest month folder, as a number: month=2024-06 is 202406.
    """
    found = judge.periods(
        loop.read_as_of(task), store.months(task.store), **settings.lengths(task.settings)
    )
    months = found[period]
    sandbox = judge.open_model_sandbox(task.store, model_path, months[0])
    guess = judge.request(sandbox, {"op": "predict", "today": {"date": "2000-01-01"}})["guess"]
    assert sandbox.stdin is not None  # open_model_sandbox() opens it as a pipe
    sandbox.stdin.close()
    sandbox.wait()
    return guess


@pytest.fixture(scope="module")
def one_more_month_arrived(task, turn_2, models) -> dict:
    """Run `ingest.py --through 2026-07`, and ask what the sandboxes hold: the as-of date is still 2026-06.

    Parameters
    ----------
    task : loop.Task
        The test file's task.
    turn_2 : dict
        The step before: the as-of date is 2026-06, and so is the store's newest month.
    models : dict[str, Path]
        The saved test models.

    Returns
    -------
    dict
        "newest", the store's newest month; "agent_newest", the newest month the agent has;
        and "model_sandbox_newest", the newest month in the model sandbox for each period.
    """
    run(task, "tasks/town/scripts/ingest.py", "--through", "2026-07")
    return {
        "newest": store.months(task.store)[-1],
        "agent_newest": loop.agent_months(task, loop.read_as_of(task))[-1],
        "model_sandbox_newest": {
            period: newest_month_in_the_model_sandbox(task, models["newest"], period)
            for period in ("practice", "val", "holdout")
        },
    }


def test_ingest_through_2026_07_adds_one_month(one_more_month_arrived):
    assert one_more_month_arrived["newest"] == "2026-07"


def test_the_agents_months_still_end_at_2024_12(one_more_month_arrived):
    assert one_more_month_arrived["agent_newest"] == "2024-12"


@pytest.mark.parametrize(
    "period, newest", [("practice", 202312), ("val", 202412), ("holdout", 202512)]
)
def test_model_sandbox_under_2026_06_its_newest_month_is_the_one_before_the_period(
    period, newest, one_more_month_arrived
):
    assert one_more_month_arrived["model_sandbox_newest"][period] == newest


# --- The next advance moves one month, and candidates are measured on the new practice period ----


@pytest.fixture(scope="module")
def advanced_to_2026_07(one_more_month_arrived, task) -> dict:
    """Advance again, with the store reaching 2026-07, and play turn 3 (WITH_YESTERDAY again).

    Parameters
    ----------
    one_more_month_arrived : dict
        The step before: the store reaches 2026-07, and the as-of date is 2026-06.
    task : loop.Task
        The test file's task.

    Returns
    -------
    dict
        "stopped", the line the advance stopped with ("" if it ran to the end); "as_of", the
        text of the as-of file; "advanced_row", the row the advance added; "agent_ledger_top",
        the first line of the agent's copy; and "row", turn 3's row.
    """
    stopped = stops(loop.advance, task, loop.judge)
    seen = {
        "stopped": stopped,
        "as_of": task.as_of_file.read_text(),
        "advanced_row": ledger.read(task.ledger)[-1],
        "agent_ledger_top": agent_ledger(task)[0],
    }
    seen["row"], _ = play(task, WITH_YESTERDAY)
    return seen


def test_advance_after_one_more_month_as_of_txt_reads_2026_07(advanced_to_2026_07):
    assert advanced_to_2026_07["stopped"] == ""
    assert advanced_to_2026_07["as_of"] == "2026-07\n"


def test_its_row_holds_the_challengers_practice_mae_one_month_on_and_no_validation_number(
    advanced_to_2026_07,
):
    # 2.917
    row = advanced_to_2026_07["advanced_row"]
    assert cells(row, "as_of", "verdict", "val_mae") == ["2026-07", "advanced", "-"]
    assert float(row["practice"]) == EXPECTED["2026-07"]["regression"][0]


def test_agents_copy_the_top_line_follows_the_newest_advance(advanced_to_2026_07):
    assert advanced_to_2026_07["agent_ledger_top"] == "# Challenger: turn 1, practice MAE 2.917 MWh"


def test_a_turn_under_2026_07_the_same_idea_now_wins_95_17_pct_on_practice_so_it_is_the_new_challenger(
    advanced_to_2026_07,
):
    assert cells(advanced_to_2026_07["row"], "turn", "as_of", *PRACTICE, "verdict") == [
        "3",
        "2026-07",
        "2.917",
        "2.846",
        "95.17",
        "new challenger",
    ]


def test_that_turn_scored_nothing_on_the_validation_period_and_no_turn_was_a_try(
    advanced_to_2026_07, task
):
    # the try count fading after an advance is in tests/test_ledger.py's table
    assert cells(advanced_to_2026_07["row"], *VALIDATION) == ["-", "-", "-"]
    assert ledger.try_count(ledger.read(task.ledger), "2026-07", 12) == 0


# --- loop.holdout(task): the holdout period of the as-of date, and no other ---------------------


@pytest.fixture(scope="module")
def holdout_printed(task, advanced_to_2026_07, recording_judge) -> dict:
    """Run loop.holdout() under the as-of date 2026-07.

    Parameters
    ----------
    task : loop.Task
        The test file's task.
    advanced_to_2026_07 : dict
        The step before: the as-of date is 2026-07, and no idea has been kept.
    recording_judge : Callable
        The fixture in conftest.py: a real judge that writes down each question.

    Returns
    -------
    dict
        "printed", what loop.holdout() printed, and "asked", the questions it asked the judge.
    """
    printed, asked = io.StringIO(), []
    with contextlib.redirect_stdout(printed):
        loop.holdout(task, recording_judge(asked))
    return {"printed": printed.getvalue(), "asked": asked}


def test_holdout_the_baseline_alone_with_its_holdout_mae_and_nothing_else(holdout_printed):
    # exploration kept no idea, so the baseline is the only champion there has been
    table = {
        line.split(":")[0]: line.split()[-1:]
        for line in holdout_printed["printed"].splitlines()
        if line.startswith("turn ")
    }
    assert table == {"turn 0": ["5.88"]}


def test_holdout_prints_no_validation_column_or_mae(holdout_printed):
    printed = holdout_printed["printed"]
    header = next(line for line in printed.splitlines() if line.startswith("model"))
    assert header.split()[-1] == "holdout"
    assert "val" not in header
    assert "5.80" not in printed  # the baseline's validation MAE


def test_holdout_it_says_which_months_the_holdout_period_holds_and_names_no_validation_months(
    holdout_printed,
):
    printed = holdout_printed["printed"]
    assert "holdout is 2026-02 to 2026-07" in printed
    assert "validation" not in printed


def test_holdout_asks_the_judge_nothing_on_the_validation_period(holdout_printed, on_validation):
    asked = holdout_printed["asked"]
    assert asked, "holdout() was handed the recording judge, so it asked it something"
    assert on_validation(asked) == []


def test_holdout_asks_for_the_periods_and_each_models_holdout_mae(holdout_printed, task):
    assert holdout_printed["asked"] == [
        ("periods", "--as-of", "2026-07"),
        ("score", "holdout", task.history / "turn_0.py", "--as-of", "2026-07"),
    ]


# --- loop.reset(task): back to the as-of date in the start row; the store keeps its months -------


@pytest.fixture(scope="module")
def after_reset(holdout_printed, task) -> dict:
    """Reset: loop.reset().

    Parameters
    ----------
    holdout_printed : dict
        The step before: the as-of date is 2026-07.
    task : loop.Task
        The test file's task.

    Returns
    -------
    dict
        "as_of", the text of the as-of file; "newest", the store's newest month; "model"
        and "challenger", the task's agent/model.py and agent/challenger.py; and "left_behind", which of the ledgers, the record of the
        period lengths they were started under and the history folder still exist.
    """
    loop.reset(task)
    return {
        "as_of": task.as_of_file.read_text(),
        "newest": store.months(task.store)[-1],
        "model": task.champion.read_text(),
        "challenger": task.challenger.read_text(),
        "left_behind": [
            path.name
            for path in (task.ledger, task.agent_ledger, task.lengths_file, task.history)
            if path.exists()
        ],
    }


def test_reset_as_of_txt_reads_2025_12_again(after_reset):
    assert after_reset["as_of"] == "2025-12\n"


def test_reset_the_store_still_holds_the_ingested_months(after_reset):
    assert after_reset["newest"] == "2026-07"


def test_reset_the_baseline_is_back_in_both_models_and_the_ledgers_and_history_are_cleared(
    after_reset,
):
    assert after_reset["model"] == after_reset["challenger"] == BASELINE
    assert after_reset["left_behind"] == []


# With no ledger yet, an advance starts one first, as `explore` does, so the start row still
# records the as-of date the research started under. The baseline is measured before the
# ledger is made, so a baseline that can't be measured leaves nothing half made.


@pytest.fixture(scope="module")
def advanced_with_no_ledger(after_reset, task) -> dict:
    """With no ledger: try an advance whose baseline crashes, then advance, then reset again.

    Parameters
    ----------
    after_reset : dict
        The step before: no ledgers, the baseline as model.py, the as-of date 2025-12.
    task : loop.Task
        The test file's task.

    Returns
    -------
    dict
        "crashed", the line the first advance stopped with; "left_behind", which ledgers
        exist after it; and "as_of_after_crashed", the as-of file then. "stopped", the line
        the second advance stopped with ("" if it ran to the end), and "rows", the full
        ledger after it. "as_of_after_reset", the as-of file after the reset that follows.
    """
    task.champion.write_text(CRASHES)
    seen = {
        "crashed": stops(loop.advance, task, loop.judge),
        "left_behind": [path.name for path in (task.ledger, task.agent_ledger) if path.exists()],
        "as_of_after_crashed": task.as_of_file.read_text(),
    }
    task.champion.write_text(BASELINE)

    seen["stopped"] = stops(loop.advance, task, loop.judge)
    seen["rows"] = ledger.read(task.ledger)
    loop.reset(task)
    seen["as_of_after_reset"] = task.as_of_file.read_text()
    return seen


def test_advance_with_no_ledger_and_a_baseline_that_cant_be_measured_it_stops_and_no_ledger_is_left_behind(
    advanced_with_no_ledger,
):
    assert "could not be measured" in advanced_with_no_ledger["crashed"]
    assert advanced_with_no_ledger["left_behind"] == []
    assert advanced_with_no_ledger["as_of_after_crashed"] == "2025-12\n"


def test_advance_with_no_ledger_the_baselines_start_row_is_measured_under_2025_12_then_the_advanced_row_under_2026_07(
    advanced_with_no_ledger,
):
    assert advanced_with_no_ledger["stopped"] == ""
    assert [
        cells(row, "turn", "as_of", "verdict", "practice", "val_mae")
        for row in advanced_with_no_ledger["rows"]
    ] == [
        ["0", "2025-12", "start", "5.656", "-"],
        ["-", "2026-07", "advanced", "5.65", "-"],
    ]


def test_so_a_reset_after_that_still_returns_to_2025_12(advanced_with_no_ledger):
    assert advanced_with_no_ledger["as_of_after_reset"] == "2025-12\n"


# --- loop.advance(task, to): to a chosen month, short of the store's newest ---------------------


@pytest.fixture(scope="module")
def advanced_to_a_chosen_month(advanced_with_no_ledger, task) -> dict:
    """With no ledger: try three months advance must refuse, one of them on the command line,
    then advance to 2026-03, then to the store's newest month, then reset.

    Parameters
    ----------
    advanced_with_no_ledger : dict
        The step before: no ledgers, the baseline as model.py, the as-of date 2025-12, and the
        store reaching 2026-07.
    task : loop.Task
        The test file's task.

    Returns
    -------
    dict
        "refused", the line each refused month stopped with; "command_line", the finished
        `loop.py advance --to` run; and "left_behind" and "as_of_after_refused", which
        ledgers exist and the as-of file after them. "printed", what the advance to 2026-03
        printed; "as_of_chosen", the as-of file after it; "stopped_newest", the line the
        advance with no month stopped with; "rows", the full ledger after both advances; and
        "as_of_after_reset", the as-of file after the reset.
    """
    seen: dict[str, Any] = {
        "refused": {
            month: stops(loop.advance, task, loop.judge, month)
            for month in ("2025-12", "2025-11", "2026-08")
        },
        "command_line": run(task, "loop.py", "advance", "--to", "2026-08"),
        "left_behind": [path.name for path in (task.ledger, task.agent_ledger) if path.exists()],
        "as_of_after_refused": task.as_of_file.read_text(),
    }
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        loop.advance(task, loop.judge, "2026-03")
    seen["printed"] = printed.getvalue()
    seen["as_of_chosen"] = task.as_of_file.read_text()
    seen["stopped_newest"] = stops(loop.advance, task, loop.judge)
    seen["rows"] = ledger.read(task.ledger)
    loop.reset(task)
    seen["as_of_after_reset"] = task.as_of_file.read_text()
    return seen


@pytest.mark.parametrize(
    "month, said",
    [
        ("2025-12", "the as-of date is 2025-12, and an advance only moves forward"),
        ("2025-11", "the as-of date is 2025-12, and an advance only moves forward"),
        ("2026-08", "the data store holds 2023-01 to 2026-07"),
    ],
)
def test_advance_to_a_month_not_later_or_not_in_the_store_is_refused(
    month, said, advanced_to_a_chosen_month
):
    assert advanced_to_a_chosen_month["refused"][month] == f"Can't advance to {month}: {said}."


def test_advance_to_on_the_command_line_is_refused_the_same_way(advanced_to_a_chosen_month):
    ran = advanced_to_a_chosen_month["command_line"]
    assert ran.returncode == 1
    assert "Can't advance to 2026-08: the data store holds 2023-01 to 2026-07." in ran.stderr


def test_a_refused_month_writes_nothing_not_even_a_ledgers_first_row(advanced_to_a_chosen_month):
    assert advanced_to_a_chosen_month["left_behind"] == []
    assert advanced_to_a_chosen_month["as_of_after_refused"] == "2025-12\n"


def test_advance_to_2026_03_moves_the_periods_five_months_and_spends_none_of_the_months_after(
    advanced_to_a_chosen_month,
):
    assert advanced_to_a_chosen_month["as_of_chosen"] == "2026-03\n"
    assert (
        "as-of date 2025-12 -> 2026-03: training 2023-01 to 2023-09, practice 2023-10 to 2024-09,"
        " val 2024-10 to 2025-09, holdout 2025-10 to 2026-03"
    ) in advanced_to_a_chosen_month["printed"]


def test_a_later_advance_with_no_month_spends_the_rest_its_row_follows_the_chosen_months(
    advanced_to_a_chosen_month,
):
    assert advanced_to_a_chosen_month["stopped_newest"] == ""
    assert [
        cells(row, "turn", "as_of", "verdict") for row in advanced_to_a_chosen_month["rows"]
    ] == [
        ["0", "2025-12", "start"],
        ["-", "2026-03", "advanced"],
        ["-", "2026-07", "advanced"],
    ]


def test_a_reset_after_advancing_to_a_chosen_month_still_returns_to_2025_12(
    advanced_to_a_chosen_month,
):
    assert advanced_to_a_chosen_month["as_of_after_reset"] == "2025-12\n"
