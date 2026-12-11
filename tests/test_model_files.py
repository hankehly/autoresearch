"""Proves that the model files and the ledger stay in step (issue #61). Run it from the repo root:

    uv run pytest tests/test_model_files.py

The ledger is the record (docs/adr/0005). The champion, agent/model.py, must be the history
file of the turn the ledger names as the champion, and the challenger, agent/challenger.py,
that of the turn it names as the challenger. explore, advance and holdout check both first.
On a mismatch they stop with one line that names the history file to copy back, and write
nothing. reset is never refused: it puts the baseline back into both files.

A command that is cut short puts back the files it wrote, so it never leaves a model file
and the ledger disagreeing.

Every command runs whole on a task of its own, a copy made fresh for each test, and is handed
a stand-in agent and a stand-in judge: nothing here runs a model, so no model sandbox is
needed. Each test then reads what the command left behind. About 10 s.
"""

import contextlib
import io
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import ledger
import loop

# The three models. Nothing runs them: the judge is a stand-in, so they need only differ.
BASELINE = "def predict(state, history, today) -> float:\n    return 1.0\n"
BETTER = "def predict(state, history, today) -> float:\n    return 2.0\n"
EDITED = "def predict(state, history, today) -> float:\n    return 3.0  # edited by hand\n"

# The stand-in judge's answers. "practice" calls the first model it is handed the champion:
# in a turn, it is the challenger.
ANSWERS = {
    "score": {"mae": 5.0},
    "practice": {"champion_mae": 5.0, "candidate_mae": 4.0, "win_pct": 99.0},
    "periods": {
        "as_of": "2025-12",
        "training": ["2023-01"],
        "practice": ["2024-01"],
        "val": ["2025-01"],
        "holdout": ["2025-07"],
    },
}


def stand_in_judge(asked) -> Callable[..., dict]:
    """A judge with fixed answers, which writes down each question it is asked.

    Parameters
    ----------
    asked : list[tuple]
        Filled in with each question: the command, then what followed it.

    Returns
    -------
    Callable[..., dict]
        The stand-in, called as loop.judge() is.
    """

    def stand_in(task, command, *args) -> dict:
        asked.append((command, *args))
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


def quietly(command, *args) -> str:
    """Run a command with its printing held back.

    Parameters
    ----------
    command : Callable
        What to run, such as loop.explore.
    *args
        What to hand it.

    Returns
    -------
    str
        The line it stopped with, or "" if it ran to the end.
    """
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            command(*args)
    except SystemExit as stop:
        return str(stop.code)
    return ""


def written(task) -> dict[str, bytes]:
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


@pytest.fixture(scope="module")
def explored_once(make_task) -> loop.Task:
    """A task whose challenger is not its champion: started, then one turn made a new challenger.

    The champion is the baseline (turn 0), the challenger is BETTER (turn 1). The as-of date
    is 2025-09, so the store holds three months an advance may move to.

    Parameters
    ----------
    make_task : Callable
        The fixture in conftest.py that makes a task with its store filled.

    Returns
    -------
    loop.Task
        The task. Tests work on copies of it.
    """
    task = make_task("in_step")
    task.as_of_file.write_text("2025-09\n")
    task.champion.write_text(BASELINE)
    quietly(loop.explore, task, 1, stand_in_agent(BETTER), stand_in_judge([]))
    assert task.challenger.read_text() == BETTER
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


def no_agent(task, work, as_of) -> dict:
    """An agent that must never be started: a command refused before any turn."""
    raise AssertionError("the agent was started")


# Each command, as a test runs it: with stand-ins for the agent and the judge.
COMMANDS = {
    "explore": lambda task: loop.explore(task, 1, no_agent, stand_in_judge([])),
    "advance": lambda task: loop.advance(task, stand_in_judge([])),
    "holdout": lambda task: loop.holdout(task, stand_in_judge([])),
}


# --- A hand-edited model file stops every command, and nothing is written ------------------


@pytest.mark.parametrize("command", COMMANDS)
def test_a_hand_edited_challenger_stops_the_command_and_names_the_history_file_to_copy_back(
    task, command
):
    task.challenger.write_text(EDITED)
    before = written(task)
    stopped = quietly(COMMANDS[command], task)
    assert len(stopped.splitlines()) == 1, stopped
    assert f"cp {task.history / 'turn_1.py'} {task.challenger}" in stopped
    assert written(task) == before


@pytest.mark.parametrize("command", COMMANDS)
def test_a_hand_edited_champion_stops_the_command_and_names_the_history_file_to_copy_back(
    task, command
):
    task.champion.write_text(EDITED)
    before = written(task)
    stopped = quietly(COMMANDS[command], task)
    assert len(stopped.splitlines()) == 1, stopped
    assert f"cp {task.history / 'turn_0.py'} {task.champion}" in stopped
    assert written(task) == before


# --- A missing challenger file -------------------------------------------------------------


@pytest.mark.parametrize("command", COMMANDS)
def test_a_lost_challenger_stops_the_command_when_the_ledger_names_another_challenger(
    task, command
):
    task.challenger.unlink()  # the ledger names turn 1 as the challenger, turn 0 as the champion
    before = written(task)
    stopped = quietly(COMMANDS[command], task)
    assert "challenger.py is missing" in stopped
    assert f"cp {task.history / 'turn_1.py'} {task.challenger}" in stopped
    assert written(task) == before


@pytest.mark.parametrize("command", ["advance", "holdout"])
def test_a_missing_challenger_is_made_from_the_champion_when_the_ledger_names_none_other(
    make_task, command
):
    # a ledger whose challenger is its champion, and no challenger file: as the town's is
    fresh = make_task(f"no_challenger_{command}")
    fresh.as_of_file.write_text("2025-09\n")
    fresh.champion.write_text(BASELINE)
    quietly(loop.start, fresh, stand_in_judge([]))
    fresh.challenger.unlink()
    assert quietly(COMMANDS[command], fresh) == ""
    assert fresh.challenger.read_text() == BASELINE


# --- A turn cut short puts back what it wrote -------------------------------------------------


def interrupt_the_new_challengers(name, monkeypatch) -> None:
    """Make Ctrl-C arrive in one of the ledger's functions while turn 2's new challenger is written.

    Parameters
    ----------
    name : str
        "add", which writes the row to the full ledger, or "agent_copy", which writes the
        agent's copy after it. The Ctrl-C comes when the row is turn 2's: before it is
        written, or just after.
    monkeypatch : pytest.MonkeyPatch
        pytest's own fixture, which puts the function back after the test.
    """
    real = getattr(ledger, name)

    def interrupted(*args, **cells):
        # add(path, turn, as_of, idea, verdict, **cells), or agent_copy(rows, challenge_pct, unit)
        row = {"turn": str(args[1]), "verdict": args[4]} if name == "add" else args[0][-1]
        if row["turn"] == "2" and row["verdict"] == ledger.NEW_CHALLENGER:
            raise KeyboardInterrupt
        return real(*args, **cells)

    monkeypatch.setattr(ledger, name, interrupted)


@pytest.mark.parametrize("name", ["add", "agent_copy"])
def test_a_turn_cut_short_as_it_writes_a_new_challenger_puts_back_every_file_it_wrote(
    task, monkeypatch, name
):
    before = written(task)
    interrupt_the_new_challengers(name, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        quietly(loop.explore, task, 1, stand_in_agent(EDITED), stand_in_judge([]))
    monkeypatch.undo()
    assert written(task) == before
    # so the ledger and the challenger file agree, and the next command is not refused
    assert quietly(COMMANDS["holdout"], task) == ""


# --- reset is never refused, and puts the baseline back into both files -----------------------


def test_reset_with_both_files_edited_by_hand_is_not_refused_and_puts_the_baseline_back(task):
    task.champion.write_text(EDITED)
    task.challenger.write_text(EDITED)
    assert quietly(loop.reset, task) == ""
    assert task.champion.read_text() == task.challenger.read_text() == BASELINE


def test_a_reset_cut_short_as_it_writes_the_challenger_puts_back_every_file(task, monkeypatch):
    before = written(task)
    real = ledger.replace_whole

    def interrupted(path, content) -> None:
        if path == task.challenger:
            raise KeyboardInterrupt
        real(path, content)

    monkeypatch.setattr(ledger, "replace_whole", interrupted)
    with pytest.raises(KeyboardInterrupt):
        loop.reset(task)
    monkeypatch.undo()
    assert written(task) == before


def test_a_start_cut_short_as_it_makes_the_challenger_leaves_no_file_behind(make_task, monkeypatch):
    fresh = make_task("start_cut_short")
    fresh.as_of_file.write_text("2025-09\n")
    fresh.champion.write_text(BASELINE)
    before = written(fresh)
    real = ledger.replace_whole

    def interrupted(path, content) -> None:
        if path == fresh.challenger:
            raise KeyboardInterrupt
        real(path, content)

    monkeypatch.setattr(ledger, "replace_whole", interrupted)
    with pytest.raises(KeyboardInterrupt):
        quietly(loop.explore, fresh, 1, no_agent, stand_in_judge([]))
    assert written(fresh) == before
