"""Proves that confirm judges the challenger against the champion (issue #62). Run it from the repo root:

    uv run pytest tests/test_confirm.py

`confirm` starts no agent. It has the judge compare the challenger with the champion on the
validation period, and if the challenger is kept, it becomes the champion (docs/adr/0005).
Every confirmation that reaches the validation period is exactly one try, even if it crashes
or is cut short: its `started` row is written to disk before the judge is asked, and is never
taken back. Its outcome row follows it, and shares its confirmation number.

The first sections hand each command a stand-in judge, on a fresh copy of a task for each
test, so nothing runs a model: they cover every verdict, every refusal and a confirmation cut
short. The last section hands the real judge and model sandbox one confirmation kept and one
whose model crashes, and shows that confirm is the only command that asks about the
validation period. About 30 seconds.
"""

import contextlib
import io
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import ledger
import loop

ROOT = Path(__file__).resolve().parent.parent

# The models. The stand-in judge runs none of them, so they need only differ.
BASELINE = "def predict(state, history, today) -> float:\n    return 1.0\n"
BETTER = "def predict(state, history, today) -> float:\n    return 2.0\n"
OTHER = "def predict(state, history, today) -> float:\n    return 3.0\n"

# The stand-in judge's answers. "practice" and "compare" call the first model they are handed
# the champion: in a turn it is the challenger.
PERIODS = {
    "training": ["2023-01"],
    "practice": ["2024-01"],
    "val": ["2025-01"],
    "holdout": ["2025-07"],
}
ANSWERS = {
    "score": {"mae": 5.0},
    "practice": {"champion_mae": 5.0, "candidate_mae": 4.0, "win_pct": 99.0},
    "periods": {"as_of": "2025-09", **PERIODS},
    "ready": {"ready": True},
}
KEEP = {
    "champion_mae": 5.0,
    "candidate_mae": 4.5,
    "mae_change": -0.5,
    "margin": 0.1,
    "win_pct": 99.12,
    "bar_pct": 95.0,
    "keep": True,
}
THROW_AWAY = KEEP | {"candidate_mae": 4.95, "mae_change": -0.05, "win_pct": 61.3, "keep": False}
THROW_AWAY |= {"margin": 0.2}
FAILS = {"error": "model.py crashed or ran out of time"}


def stand_in_judge(asked, compare=KEEP, ready=None) -> Callable[..., dict]:
    """A judge with fixed answers, which writes down each question it is asked.

    Parameters
    ----------
    asked : list[tuple]
        Filled in with each question: the command, then what followed it.
    compare : dict or BaseException
        Its answer to "compare". An exception is raised instead, as Ctrl-C would arrive.
    ready : dict or None
        Its answer to "ready". None: {"ready": True}.

    Returns
    -------
    Callable[..., dict]
        The stand-in, called as loop.judge() is.
    """

    def stand_in(task, command, *args) -> dict:
        asked.append((command, *args))
        if command == "compare":
            if isinstance(compare, BaseException):
                raise compare
            return compare
        if command == "ready" and ready is not None:
            return ready
        return ANSWERS[command]

    return stand_in


def stand_in_agent(model_code) -> Callable[[loop.Task, Path, str], dict]:
    """An agent that writes model_code over the workspace's model.py and replies.

    Parameters
    ----------
    model_code : str
        What it writes.

    Returns
    -------
    Callable[[loop.Task, Path, str], dict]
        The stand-in, called as loop.run_agent() is.
    """

    def stand_in(task, work, as_of) -> dict:
        (work / "model.py").write_text(model_code)
        idea, lesson = "an idea worth trying", "What this turn taught me."
        return {"structured_output": {"idea": idea, "lesson": lesson, "practice": None}}

    return stand_in


def quietly(command, *args) -> tuple[str, str]:
    """Run a command with its printing held back.

    Parameters
    ----------
    command : Callable
        What to run, such as loop.confirm.
    *args
        What to hand it.

    Returns
    -------
    tuple[str, str]
        The line it stopped with, or "" if it ran to the end; and what it printed.
    """
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            command(*args)
    except SystemExit as stop:
        return str(stop.code), printed.getvalue()
    return "", printed.getvalue()


def files_of(task) -> dict[str, bytes]:
    """Read every file of a task outside its data store.

    Parameters
    ----------
    task : loop.Task
        The task.

    Returns
    -------
    dict[str, bytes]
        Each file's contents, by its path inside the task's folder.
    """
    store = task.folder / "data"
    return {
        str(path.relative_to(task.folder)): path.read_bytes()
        for path in sorted(task.folder.rglob("*"))
        if path.is_file() and store not in path.parents
    }


def tries(task) -> float:
    """The task's try count under its as-of date.

    Parameters
    ----------
    task : loop.Task
        The task.

    Returns
    -------
    float
        The try count, from its full ledger.
    """
    rows = ledger.read(task.ledger)
    return ledger.try_count(rows, loop.read_as_of(task), task.settings["validation_months"])


def explore(task, model_code) -> None:
    """Play one exploration turn whose candidate, model_code, beats the challenger on practice.

    Parameters
    ----------
    task : loop.Task
        The task.
    model_code : str
        The candidate: the new challenger.
    """
    quietly(loop.explore, task, 1, stand_in_agent(model_code), stand_in_judge([]))
    assert task.challenger.read_text() == model_code


@pytest.fixture(scope="module")
def explored_once(make_task) -> loop.Task:
    """A task whose challenger is not its champion: started, then one turn made a new challenger.

    The champion is BASELINE (turn 0), the challenger is BETTER (turn 1). The as-of date is
    2025-09, so the store holds three months an advance may move to.

    Parameters
    ----------
    make_task : Callable
        The fixture in conftest.py that makes a task with its store filled.

    Returns
    -------
    loop.Task
        The task. Tests work on copies of it.
    """
    task = make_task("confirm")
    task.as_of_file.write_text("2025-09\n")
    task.champion.write_text(BASELINE)
    explore(task, BETTER)
    return task


@pytest.fixture
def task(explored_once, tmp_path) -> Iterator[loop.Task]:
    """A fresh copy of that task, for one test to change as it likes.

    Parameters
    ----------
    explored_once : loop.Task
        The task to copy.
    tmp_path : Path
        pytest's own fixture: an empty folder for this test.

    Yields
    ------
    loop.Task
        The copy.
    """
    folder = tmp_path / "task"
    shutil.copytree(explored_once.folder, folder)
    yield loop.Task(folder)


# --- A confirmation that is kept ------------------------------------------------------------


def test_a_kept_confirmation_makes_the_challenger_the_champion_and_counts_one_try(task):
    assert tries(task) == 0
    stopped, _ = quietly(loop.confirm, task, stand_in_judge([], KEEP))
    assert stopped == ""
    assert task.champion.read_text() == task.challenger.read_text() == BETTER
    started, kept = ledger.read(task.ledger)[-2:]
    assert [(r["verdict"], r["event"], r["turn"], r["against"]) for r in (started, kept)] == [
        ("started", "confirm", "1", "0"),
        ("KEPT", "confirm", "1", "0"),
    ]
    assert started["confirmation"] == kept["confirmation"] == "1"
    assert tries(task) == 1


def test_a_kept_confirmation_asks_ready_then_compare_with_the_two_history_files_as_try_1(task):
    asked = []
    quietly(loop.confirm, task, stand_in_judge(asked, KEEP))
    assert asked == [
        ("ready", "--as-of", "2025-09"),
        (
            "compare",
            task.history / "turn_0.py",
            task.history / "turn_1.py",
            1.0,
            "--as-of",
            "2025-09",
        ),
    ]


def test_a_kept_confirmations_outcome_row_holds_the_validation_numbers_and_its_started_row_none(
    task,
):
    quietly(loop.confirm, task, stand_in_judge([], KEEP))
    started, kept = ledger.read(task.ledger)[-2:]
    validation = ("val_mae", "win_pct", "bar_pct", "margin")
    assert [started[column] for column in validation] == ["-", "-", "-", "-"]
    assert [kept[column] for column in validation] == ["4.5", "99.12", "95.0", "0.1"]


def test_a_confirmation_prints_the_mae_change_its_margin_the_confidence_level_and_the_verdict(
    task,
):
    _, printed = quietly(loop.confirm, task, stand_in_judge([], KEEP))
    assert (
        printed.splitlines()[-1]
        == "MAE change -0.500 ± 0.100 MWh at a 95.0% confidence level: KEPT"
    )


def test_after_a_kept_confirmation_the_next_command_finds_both_files_in_step(task):
    quietly(loop.confirm, task, stand_in_judge([], KEEP))
    loop.need_in_step(task)  # stops the test if a file is not the model the ledger names


# --- A confirmation that is thrown away -----------------------------------------------------


def test_a_thrown_away_confirmation_leaves_both_models_and_counts_one_try(task):
    stopped, printed = quietly(loop.confirm, task, stand_in_judge([], THROW_AWAY))
    assert stopped == ""
    assert task.champion.read_text() == BASELINE
    assert task.challenger.read_text() == BETTER
    rows = ledger.read(task.ledger)
    assert [(r["verdict"], r["confirmation"]) for r in rows[-2:]] == [
        ("started", "1"),
        ("thrown away", "1"),
    ]
    assert tries(task) == 1
    assert printed.splitlines()[-1].endswith(": thrown away")


# --- A confirmation whose judge errors, or that is cut short -------------------------------


def test_a_confirmation_whose_judge_errors_leaves_started_and_crashed_and_counts_one_try(task):
    stopped, _ = quietly(loop.confirm, task, stand_in_judge([], FAILS))
    assert stopped == ""
    assert task.champion.read_text() == BASELINE
    assert task.challenger.read_text() == BETTER
    rows = ledger.read(task.ledger)
    assert [(r["verdict"], r["confirmation"]) for r in rows[-2:]] == [
        ("started", "1"),
        ("crashed", "1"),
    ]
    assert [rows[-1][column] for column in ("val_mae", "win_pct", "bar_pct", "margin")] == [
        "-",
        "-",
        "-",
        "-",
    ]
    assert tries(task) == 1


def test_a_confirmation_interrupted_while_the_judge_compares_leaves_its_started_row(task):
    # the test that closes issue #2: a Ctrl-C never gives a free try
    before = files_of(task)
    with pytest.raises(KeyboardInterrupt):
        quietly(loop.confirm, task, stand_in_judge([], KeyboardInterrupt()))
    rows = ledger.read(task.ledger)
    assert (rows[-1]["verdict"], rows[-1]["event"], rows[-1]["confirmation"]) == (
        "started",
        "confirm",
        "1",
    )
    assert tries(task) == 1
    assert task.champion.read_text() == BASELINE
    # no other file changed but the two ledgers, which gained the started row
    after = files_of(task)
    changed = {path for path in before.keys() | after.keys() if before.get(path) != after.get(path)}
    assert changed == {"state/ledger.tsv", "agent/ledger.tsv"}


def test_a_kept_confirmation_cut_short_as_it_swaps_in_the_champion_keeps_only_the_started_row(
    task, monkeypatch
):
    real = ledger.replace_whole

    def interrupted(path, content) -> None:
        if path == task.champion:
            raise KeyboardInterrupt
        real(path, content)

    monkeypatch.setattr(ledger, "replace_whole", interrupted)
    with pytest.raises(KeyboardInterrupt):
        quietly(loop.confirm, task, stand_in_judge([], KEEP))
    monkeypatch.undo()
    assert task.champion.read_text() == BASELINE
    assert ledger.read(task.ledger)[-1]["verdict"] == "started"
    assert tries(task) == 1
    loop.need_in_step(task)  # the files and the ledger agree


def test_a_kept_confirmation_cut_short_as_it_writes_the_agents_copy_puts_the_champion_back(
    task, monkeypatch
):
    real = ledger.agent_copy

    def agent_copy(rows, challenge_pct, unit) -> str:
        if rows[-1]["verdict"] == "KEPT":
            raise KeyboardInterrupt
        return real(rows, challenge_pct, unit)

    monkeypatch.setattr(ledger, "agent_copy", agent_copy)
    with pytest.raises(KeyboardInterrupt):
        quietly(loop.confirm, task, stand_in_judge([], KEEP))
    monkeypatch.undo()
    assert task.champion.read_text() == BASELINE
    assert ledger.read(task.ledger)[-1]["verdict"] == "started"
    loop.need_in_step(task)


# --- A setup that isn't ready ---------------------------------------------------------------


@pytest.mark.parametrize(
    "ready",
    [
        {"ready": False, "why": "Docker is not running"},
        {"error": "the data store has no column named load"},
    ],
)
def test_a_setup_that_isnt_ready_writes_nothing_and_counts_no_try(task, ready):
    before, asked = files_of(task), []
    stopped, _ = quietly(loop.confirm, task, stand_in_judge(asked, KEEP, ready))
    assert "the setup is not ready" in stopped
    assert len(stopped.splitlines()) == 1
    assert [question[0] for question in asked] == ["ready"]
    assert files_of(task) == before
    assert tries(task) == 0


# --- Each refusal writes nothing, and asks the judge nothing -------------------------------


def refused(task) -> str:
    """Run confirm where it must be refused, and check that it wrote and asked nothing.

    Parameters
    ----------
    task : loop.Task
        The task.

    Returns
    -------
    str
        The one line it stopped with.
    """
    before, asked = files_of(task), []
    stopped, _ = quietly(loop.confirm, task, stand_in_judge(asked, KEEP))
    assert len(stopped.splitlines()) == 1, stopped
    assert asked == []
    assert files_of(task) == before
    return stopped


def test_with_no_ledger_confirm_is_refused(make_task):
    task = make_task("no_ledger")
    task.champion.write_text(BASELINE)
    assert "there is no ledger" in refused(task)


@pytest.mark.parametrize("role", ["champion", "challenger"])
def test_a_model_file_that_does_not_match_the_ledger_is_refused(task, role):
    getattr(task, role).write_text(OTHER)
    assert "is not the model the ledger names" in refused(task)


def test_a_challenger_that_is_the_champion_is_refused(make_task):
    task = make_task("no_challenger")
    task.as_of_file.write_text("2025-09\n")
    task.champion.write_text(BASELINE)
    quietly(loop.start, task, stand_in_judge([]))
    assert refused(task) == "The challenger is the champion (turn 0): nothing to confirm."


def test_after_a_kept_confirmation_confirming_again_is_refused_the_challenger_is_the_champion(
    task,
):
    quietly(loop.confirm, task, stand_in_judge([], KEEP))
    assert refused(task) == "The challenger is the champion (turn 1): nothing to confirm."


@pytest.mark.parametrize("compare", [THROW_AWAY, FAILS, KeyboardInterrupt()])
def test_the_same_pair_started_under_this_as_of_date_is_refused_whatever_became_of_it(
    task, compare
):
    with contextlib.suppress(KeyboardInterrupt):
        quietly(loop.confirm, task, stand_in_judge([], compare))
    assert "already confirmed against this champion" in refused(task)
    assert tries(task) == 1


def test_a_challenger_rebuilt_with_the_same_contents_as_one_already_started_is_refused(task):
    quietly(loop.confirm, task, stand_in_judge([], THROW_AWAY))
    explore(task, OTHER)  # turn 2
    explore(task, BETTER)  # turn 3: turn 1's contents again
    assert ledger.challenger(ledger.read(task.ledger))["turn"] == "3"
    assert "already confirmed against this champion" in refused(task)


def test_a_new_challenger_after_a_thrown_away_confirmation_may_be_confirmed_with_the_next_number(
    task,
):
    quietly(loop.confirm, task, stand_in_judge([], THROW_AWAY))
    explore(task, OTHER)  # turn 2
    stopped, _ = quietly(loop.confirm, task, stand_in_judge([], THROW_AWAY))
    assert stopped == ""
    confirmations = [r["confirmation"] for r in ledger.read(task.ledger) if r["event"] == "confirm"]
    assert confirmations == ["1", "1", "2", "2"]
    assert tries(task) == 2


def test_after_an_advance_the_same_pair_may_be_confirmed_again(task):
    quietly(loop.confirm, task, stand_in_judge([], THROW_AWAY))
    quietly(loop.advance, task, stand_in_judge([]))  # 2025-09 -> 2025-12, the store's newest
    assert loop.read_as_of(task) == "2025-12"
    asked = []
    stopped, _ = quietly(loop.confirm, task, stand_in_judge(asked, THROW_AWAY))
    assert stopped == ""
    # the first try now counts 9/12: three of its months have left the validation period
    assert asked[-1][3] == 9 / 12 + 1
    assert ledger.read(task.ledger)[-1]["confirmation"] == "2"


# --- The agent's copy ------------------------------------------------------------------------


def test_the_agents_copy_shows_the_confirmations_verdicts_and_no_validation_number(task):
    quietly(loop.confirm, task, stand_in_judge([], KEEP))
    copy = task.agent_ledger.read_text()
    verdicts = [line.split("\t")[8] for line in copy.splitlines()[3:] if "\tconfirm\t" in line]
    assert verdicts == ["started", "KEPT"]
    assert [number for number in ("4.5", "99.12", "95.0", "0.1") if number in copy] == []


# --- With the real judge and model sandbox ---------------------------------------------------
# The models are tests/test_as_of.py's: the baseline, the average of the last 7 days, and the
# regression on weekday and temperature, which the judge keeps on the validation period by
# far: its validation MAE under the as-of date 2025-12 is 2.915 MWh against the baseline's
# 5.782 (tasks/town/state/ledger.tsv).

REAL_BASELINE = """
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

CRASHES = """
def fit(history) -> None:
    raise ValueError("this model can't be measured")


def predict(state, history, today) -> float:
    return 100.0
"""


def test_the_real_judge_answers_that_the_setup_is_ready(explored_once):
    assert loop.judge(explored_once, "ready", "--as-of", "2025-12") == {"ready": True}


def test_the_real_judge_says_a_store_that_does_not_reach_the_as_of_date_is_not_ready(
    explored_once,
):
    assert "error" in loop.judge(explored_once, "ready", "--as-of", "2026-06")


@pytest.fixture(scope="module")
def every_command(make_task, recording_judge) -> dict:
    """Run every command that is handed a judge on one task, each with a recording judge.

    start, an exploration turn whose candidate is the regression, confirm (kept), an advance
    from 2025-09 to 2025-12, and the holdout. The judge and the model sandbox are the real
    ones; only the agent is a stand-in.

    Parameters
    ----------
    make_task : Callable
        The fixture in conftest.py that makes a task with its store filled.
    recording_judge : Callable
        The fixture in conftest.py that makes a judge that writes down every question.

    Returns
    -------
    dict
        "asked", the questions each command asked, by its name; "task", the task; "printed",
        what confirm printed.
    """
    task = make_task("every_command")
    task.as_of_file.write_text("2025-09\n")
    task.champion.write_text(REAL_BASELINE)
    asked = {name: [] for name in ("start", "explore", "confirm", "advance", "holdout")}
    quietly(loop.start, task, recording_judge(asked["start"]))
    quietly(loop.explore, task, 1, stand_in_agent(REGRESSION), recording_judge(asked["explore"]))
    stopped, printed = quietly(loop.confirm, task, recording_judge(asked["confirm"]))
    assert stopped == ""
    quietly(loop.advance, task, recording_judge(asked["advance"]))
    quietly(loop.holdout, task, recording_judge(asked["holdout"]))
    return {"asked": asked, "task": task, "printed": printed}


def test_with_the_real_judge_a_far_better_challenger_is_kept_and_becomes_the_champion(
    every_command,
):
    task = every_command["task"]
    rows = ledger.read(task.ledger)
    confirmation = [r for r in rows if r["event"] == "confirm"]
    assert [(r["turn"], r["against"], r["verdict"]) for r in confirmation] == [
        ("1", "0", "started"),
        ("1", "0", "KEPT"),
    ]
    assert float(confirmation[1]["val_mae"]) < 4  # the baseline's is above 5.7
    assert confirmation[1]["bar_pct"] == "95.0"
    assert task.champion.read_text() == REGRESSION
    assert every_command["printed"].splitlines()[-1].endswith("at a 95.0% confidence level: KEPT")


def test_confirm_is_the_only_command_that_asks_the_judge_about_the_validation_period(
    every_command, on_validation
):
    asked = every_command["asked"]
    assert {name: len(on_validation(questions)) for name, questions in asked.items()} == {
        "start": 0,
        "explore": 0,
        "confirm": 1,
        "advance": 0,
        "holdout": 0,
    }
    assert [question[0] for question in asked["confirm"]] == ["ready", "compare"]


def test_with_the_real_judge_a_challenger_that_crashes_in_the_judges_run_is_crashed_one_try(
    make_task,
):
    task = make_task("crashes")
    task.as_of_file.write_text("2025-09\n")
    task.champion.write_text(REAL_BASELINE)
    explore(task, CRASHES)  # the stand-in judge passed it on practice
    stopped, printed = quietly(loop.confirm, task, loop.judge)
    assert stopped == ""
    rows = ledger.read(task.ledger)
    assert [(r["verdict"], r["confirmation"]) for r in rows[-2:]] == [
        ("started", "1"),
        ("crashed", "1"),
    ]
    assert tries(task) == 1
    assert task.champion.read_text() == REAL_BASELINE
    assert printed.splitlines()[-1].endswith(": crashed")


def test_on_the_command_line_confirm_is_refused_the_same_way(task):
    task.champion.write_text(OTHER)
    before = files_of(task)
    ran = subprocess.run(
        [sys.executable, "loop.py", "confirm", "--task", str(task.folder)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert ran.returncode != 0
    assert f"cp {task.history / 'turn_0.py'} {task.champion}" in ran.stderr
    assert files_of(task) == before


def test_on_the_command_line_a_challenger_that_is_the_champion_is_refused_in_one_line(make_task):
    task = make_task("no_challenger_command_line")
    task.as_of_file.write_text("2025-09\n")
    task.champion.write_text(BASELINE)
    quietly(loop.start, task, stand_in_judge([]))
    before = files_of(task)
    ran = subprocess.run(
        [sys.executable, "loop.py", "confirm", "--task", str(task.folder)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert ran.stderr.strip() == "The challenger is the champion (turn 0): nothing to confirm."
    assert files_of(task) == before


def test_a_started_row_whose_history_file_is_missing_stops_confirm(task):
    quietly(loop.confirm, task, stand_in_judge([], THROW_AWAY))
    explore(task, OTHER)  # turn 2, a new challenger, so turn 1's file is no model file's
    (task.history / "turn_1.py").unlink()
    assert "turn_1.py, which is missing" in refused(task)


# --- A refusal writes nothing, even on an older ledger (Copilot's review of #67) ------------


def started_with_no_challenger_file(make_task, name) -> loop.Task:
    """A task as an older ledger leaves it: started, no challenger.py, no period lengths record.

    Its ledger names the baseline, turn 0, as both the champion and the challenger, as the
    town's does. need_in_step() would make challenger.py from the champion, and
    need_same_lengths() would record the lengths.

    Parameters
    ----------
    make_task : Callable
        The fixture in conftest.py that makes a task with its store filled.
    name : str
        The task's name.

    Returns
    -------
    loop.Task
        The task.
    """
    task = make_task(name)
    task.as_of_file.write_text("2025-09\n")
    task.champion.write_text(BASELINE)
    quietly(loop.start, task, stand_in_judge([]))
    task.challenger.unlink()
    task.lengths_file.unlink()
    return task


def confirm_on_the_command_line(task) -> subprocess.CompletedProcess:
    """Run `loop.py confirm` on a task from the repo root, as a person would.

    Parameters
    ----------
    task : loop.Task
        The task.

    Returns
    -------
    subprocess.CompletedProcess
        The run, its printing captured as text.
    """
    return subprocess.run(
        [sys.executable, "loop.py", "confirm", "--task", str(task.folder)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def test_a_refusal_on_a_ledger_that_names_no_other_challenger_does_not_make_challenger_py(
    make_task,
):
    task = started_with_no_challenger_file(make_task, "no_challenger_file")
    assert refused(task) == "The challenger is the champion (turn 0): nothing to confirm."
    assert not task.challenger.exists()


def test_on_the_command_line_that_refusal_makes_neither_challenger_py_nor_the_lengths_record(
    make_task,
):
    task = started_with_no_challenger_file(make_task, "no_challenger_file_command_line")
    before = files_of(task)
    ran = confirm_on_the_command_line(task)
    assert ran.stderr.strip() == "The challenger is the champion (turn 0): nothing to confirm."
    assert files_of(task) == before


def test_on_the_command_line_a_pair_already_started_does_not_record_the_lengths(task):
    quietly(loop.confirm, task, stand_in_judge([], THROW_AWAY))
    task.lengths_file.unlink()  # as a ledger from before the record existed
    before = files_of(task)
    ran = confirm_on_the_command_line(task)
    assert "already confirmed against this champion" in ran.stderr
    assert files_of(task) == before


def test_on_the_command_line_a_hand_edited_champion_on_such_a_ledger_still_names_the_cp(
    make_task,
):
    task = started_with_no_challenger_file(make_task, "edited_champion_command_line")
    task.champion.write_text(OTHER)
    before = files_of(task)
    ran = confirm_on_the_command_line(task)
    assert "model.py is not the model the ledger names" in ran.stderr
    assert files_of(task) == before
