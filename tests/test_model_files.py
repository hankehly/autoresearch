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
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import ledger
import loop

ROOT = Path(__file__).resolve().parent.parent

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
    task = unstarted_task(make_task, "in_step")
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
    """An agent that must never be started: handed to a command that must stop before any turn.

    Parameters
    ----------
    task : loop.Task
        The task, as loop.run_agent() is handed it.
    work : Path
        The turn's workspace.
    as_of : str
        The as-of date.

    Returns
    -------
    dict
        Nothing: it stops the test.

    Raises
    ------
    AssertionError
        Always.
    """
    raise AssertionError("the agent was started")


def started_task(make_task, name) -> loop.Task:
    """A new task whose research has started: a ledger with the baseline's row alone.

    Parameters
    ----------
    make_task : Callable
        The fixture in conftest.py that makes a task with its store filled.
    name : str
        The task's name.

    Returns
    -------
    loop.Task
        The task, under the as-of date 2025-09, its champion and challenger BASELINE.
    """
    task = unstarted_task(make_task, name)
    quietly(loop.start, task, stand_in_judge([]))
    return task


def unstarted_task(make_task, name) -> loop.Task:
    """A new task with BASELINE as its champion and no ledger yet, under the as-of date 2025-09.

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
    return task


def interrupt_writing(monkeypatch, model) -> None:
    """Make Ctrl-C arrive when a model file is about to be swapped in.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        pytest's own fixture, which puts ledger.replace_whole() back after the test.
    model : Path
        The model file: Ctrl-C comes instead of its new contents.
    """
    real = ledger.replace_whole

    def interrupted(path, content) -> None:
        if path == model:
            raise KeyboardInterrupt
        real(path, content)

    monkeypatch.setattr(ledger, "replace_whole", interrupted)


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
    before = files_of(task)
    stopped = quietly(COMMANDS[command], task)
    assert len(stopped.splitlines()) == 1, stopped
    assert f"cp {task.history / 'turn_1.py'} {task.challenger}" in stopped
    assert files_of(task) == before


@pytest.mark.parametrize("command", COMMANDS)
def test_a_hand_edited_champion_stops_the_command_and_names_the_history_file_to_copy_back(
    task, command
):
    task.champion.write_text(EDITED)
    before = files_of(task)
    stopped = quietly(COMMANDS[command], task)
    assert len(stopped.splitlines()) == 1, stopped
    assert f"cp {task.history / 'turn_0.py'} {task.champion}" in stopped
    assert files_of(task) == before


# --- A missing challenger file -------------------------------------------------------------


@pytest.mark.parametrize("command", COMMANDS)
def test_a_lost_challenger_stops_the_command_when_the_ledger_names_another_challenger(
    task, command
):
    task.challenger.unlink()  # the ledger names turn 1 as the challenger, turn 0 as the champion
    before = files_of(task)
    stopped = quietly(COMMANDS[command], task)
    assert "challenger.py is missing" in stopped
    assert f"cp {task.history / 'turn_1.py'} {task.challenger}" in stopped
    assert files_of(task) == before


@pytest.mark.parametrize("command", COMMANDS)
def test_a_missing_challenger_is_made_from_the_champion_when_the_ledger_names_none_other(
    make_task, command
):
    # a ledger whose challenger is its champion, and no challenger file: as the town's is
    task = started_task(make_task, f"no_challenger_{command}")
    task.challenger.unlink()
    if command == "explore":  # one turn that leaves model.py as it found it: no change
        assert quietly(loop.explore, task, 1, stand_in_agent(BASELINE), stand_in_judge([])) == ""
    else:
        assert quietly(COMMANDS[command], task) == ""
    assert task.challenger.read_text() == BASELINE


# --- On the command line, the check comes first --------------------------------------------


def test_on_the_command_line_a_refused_command_writes_nothing_not_even_the_lengths_record(task):
    # a ledger from before the loop recorded its lengths, which a command records when it checks them
    task.lengths_file.unlink()
    task.challenger.write_text(EDITED)
    before = files_of(task)
    ran = subprocess.run(
        [sys.executable, "loop.py", "holdout", "--task", str(task.folder)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert ran.returncode != 0
    assert f"cp {task.history / 'turn_1.py'} {task.challenger}" in ran.stderr
    assert files_of(task) == before


# --- A command cut short puts back what it wrote ----------------------------------------------


def interrupt_the_new_challengers_row(name, monkeypatch) -> None:
    """Make Ctrl-C arrive while turn 2's `new challenger` row is written.

    Parameters
    ----------
    name : str
        "add", which writes the row to the full ledger, or "agent_copy", which writes the
        agent's copy after it: so the Ctrl-C comes before the row is written, or just after.
    monkeypatch : pytest.MonkeyPatch
        pytest's own fixture, which puts the function back after the test.
    """
    real_add, real_agent_copy = ledger.add, ledger.agent_copy

    def add(path, turn, as_of, idea, verdict, **cells) -> dict[str, str]:
        if str(turn) == "2" and verdict == ledger.NEW_CHALLENGER:
            raise KeyboardInterrupt
        return real_add(path, turn, as_of, idea, verdict, **cells)

    def agent_copy(rows, challenge_pct, unit) -> str:
        if rows[-1]["turn"] == "2" and rows[-1]["verdict"] == ledger.NEW_CHALLENGER:
            raise KeyboardInterrupt
        return real_agent_copy(rows, challenge_pct, unit)

    monkeypatch.setattr(ledger, name, {"add": add, "agent_copy": agent_copy}[name])


@pytest.mark.parametrize("name", ["add", "agent_copy"])
def test_a_turn_cut_short_as_it_writes_a_new_challenger_puts_back_every_file_it_wrote(
    task, monkeypatch, name
):
    before = files_of(task)
    interrupt_the_new_challengers_row(name, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        quietly(loop.explore, task, 1, stand_in_agent(EDITED), stand_in_judge([]))
    monkeypatch.undo()
    assert files_of(task) == before
    # so the ledger and the challenger file agree, and the next command is not refused
    assert quietly(COMMANDS["holdout"], task) == ""


def test_a_turn_cut_short_as_it_swaps_in_the_new_challenger_puts_back_every_file_it_wrote(
    task, monkeypatch
):
    before = files_of(task)
    interrupt_writing(monkeypatch, task.challenger)
    with pytest.raises(KeyboardInterrupt):
        quietly(loop.explore, task, 1, stand_in_agent(EDITED), stand_in_judge([]))
    monkeypatch.undo()
    assert files_of(task) == before


def test_a_start_cut_short_as_it_makes_the_challenger_leaves_no_file_behind(make_task, monkeypatch):
    task = unstarted_task(make_task, "start_cut_short")
    before = files_of(task)
    interrupt_writing(monkeypatch, task.challenger)
    with pytest.raises(KeyboardInterrupt):
        quietly(loop.explore, task, 1, no_agent, stand_in_judge([]))
    assert files_of(task) == before


# --- reset is never refused, and puts the baseline back into both files -----------------------


def test_reset_with_both_files_edited_by_hand_is_not_refused_and_puts_the_baseline_back(task):
    task.champion.write_text(EDITED)
    task.challenger.write_text(EDITED)
    assert quietly(loop.reset, task) == ""
    assert task.champion.read_text() == task.challenger.read_text() == BASELINE


def test_a_reset_cut_short_as_it_writes_the_challenger_puts_back_every_file(task, monkeypatch):
    before = files_of(task)
    interrupt_writing(monkeypatch, task.challenger)
    with pytest.raises(KeyboardInterrupt):
        loop.reset(task)
    assert files_of(task) == before


def test_a_reset_cut_short_as_it_removes_the_history_is_still_a_whole_reset(task, monkeypatch):
    real = shutil.rmtree

    def interrupted(path, *args, **kwargs) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(shutil, "rmtree", interrupted)
    with pytest.raises(KeyboardInterrupt):
        loop.reset(task)
    monkeypatch.setattr(shutil, "rmtree", real)
    # no history is left beside no ledger: the next start would reuse its turn numbers
    assert not task.history.exists()
    assert not task.ledger.exists()
    assert task.champion.read_text() == task.challenger.read_text() == BASELINE


def test_a_reset_cut_short_as_it_moves_the_history_aside_puts_back_every_file(task, monkeypatch):
    before = files_of(task)
    real = Path.rename

    def interrupted(self, target) -> Path:
        if self == task.history:
            raise KeyboardInterrupt
        return real(self, target)

    monkeypatch.setattr(Path, "rename", interrupted)
    with pytest.raises(KeyboardInterrupt):
        loop.reset(task)
    monkeypatch.undo()
    assert files_of(task) == before


def test_a_reset_whose_history_cant_be_put_back_keeps_the_moved_history(task, monkeypatch):
    # Ctrl-C arrives just after the history is moved aside, and moving it back then fails
    real = Path.rename

    def interrupted(self, target) -> Path:
        if self == task.history:
            real(self, target)
            raise KeyboardInterrupt
        raise OSError("can't move it back")

    monkeypatch.setattr(Path, "rename", interrupted)
    with pytest.raises(OSError):
        loop.reset(task)
    monkeypatch.undo()
    kept = list(task.state.glob(".history-removed-*/history/turn_0.py"))
    assert [path.read_text() for path in kept] == [BASELINE]


def test_the_cp_line_quotes_a_path_with_a_space(explored_once, tmp_path):
    folder = tmp_path / "my task"
    shutil.copytree(explored_once.folder, folder)
    spaced = loop.Task(folder)
    spaced.challenger.write_text(EDITED)
    stopped = quietly(COMMANDS["holdout"], spaced)
    assert f"cp '{spaced.history / 'turn_1.py'}' '{spaced.challenger}'" in stopped
