"""What the test files share. pytest loads this file by itself, before any test file.

Run the tests from the repo root (Docker must be running; no login token is needed):

    uv run pytest                        # every test (about 3.5 minutes)
    uv run pytest tests/test_store.py    # one file
    uv run pytest -k proxy               # the tests with "proxy" in their names
    uv run pytest -v                     # one line per test, by name

No test works on tasks/town or tasks/tepco: none touches its data/ or state/, and none
changes its agent/. Each test file gets a task folder of its own (the task fixture below), outside the
repo, with the town's settings. Its data store is empty, so a fresh checkout needs no
`make_data.py` first, and its as-of date is 2025-12, so the scores a test expects stay right
after the town's as-of date has advanced. A test file that needs a task under other
settings makes one with the make_task fixture. A function is handed the task it works on,
and a program a test starts is told it with --task, so nothing can reach the town by mistake.
GitHub runs the same command on every pull request (.github/workflows/ci.yml).

A fixture is a function that prepares something a test needs. A test asks for one by naming
it as a parameter. "module" scope means it runs once for a test file, "session" scope once
for the whole run, and `autouse` means every test gets it without asking.
"""

import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import loop

ROOT = Path(__file__).resolve().parent.parent
TOWN = ROOT / "tasks" / "town"  # read here, never written


def towns_settings(**changes) -> str:
    """The text of the town's settings file, tasks/town/task.toml, with some settings changed.

    Parameters
    ----------
    **changes
        The settings to change, by name, each with its new value: for example
        `target="demand"`. With none, only the validation period is set, to 12 months.

    Returns
    -------
    str
        The text, its comments kept. Each changed setting keeps its line, with the new value.
    """
    text = (TOWN / "task.toml").read_text()
    # The scores the tests expect were measured on these months of the town's data, so a task of
    # the tests keeps 12 months of validation whatever the town's own settings say
    changes = {"validation_months": 12, **changes}
    for name, value in changes.items():
        # json.dumps writes text in double quotes and a number as it is, as TOML does
        text, found = re.subn(rf"^{name} = .*$", f"{name} = {json.dumps(value)}", text, flags=re.M)
        assert found == 1, f"the town's task.toml has no line for {name}"
    return text


def lay_out(folder, **changes) -> loop.Task:
    """Lay a folder out as tasks/town is, without its champion, ledgers or data.

    Parameters
    ----------
    folder : Path
        An empty folder.
    **changes
        Settings that differ from the town's, by name, as towns_settings() takes them.

    Returns
    -------
    loop.Task
        The task: the town's settings with those changed, the town's brief and the as-of
        date 2025-12, which tasks/town had on a fresh checkout.
    """
    (folder / "task.toml").write_text(towns_settings(**changes))
    (folder / "agent").mkdir()
    shutil.copy(TOWN / "agent" / "program.md", folder / "agent" / "program.md")
    (folder / "state").mkdir()
    (folder / "state" / "as_of.txt").write_text("2025-12\n")
    return loop.Task(folder)


def fill(task) -> None:
    """Fill a task's store with the town's data, as a person does once after a fresh checkout.
    The store then holds 2023-01 to 2025-12, its target column named as the task's settings say.

    Parameters
    ----------
    task : loop.Task
        The task.
    """
    subprocess.run(
        [
            sys.executable,
            "tasks/town/scripts/make_data.py",
            *("--task", str(task.folder), "--start", "2023-01"),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )


@pytest.fixture(scope="session", autouse=True)
def images() -> None:
    """Build the three Docker images before the first test, so the tests check the
    sandboxes as the current files describe them. Quick when nothing has changed."""
    loop.build()


@pytest.fixture(scope="module")
def task(tmp_path_factory) -> Iterator[loop.Task]:
    """Give a test file a task folder of its own, laid out as tasks/town is.

    It holds the town's settings, the town's brief and the as-of date 2025-12. It has no
    champion, no ledgers and no data yet: a test file writes the model it starts from, and
    fills the store with the filled_store fixture or with make_data.py.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        pytest's own fixture, which makes temporary folders.

    Yields
    ------
    loop.Task
        The task. Its folder is outside the repo, so every test that uses it also shows that
        a task need not sit in tasks/.
    """
    folder = tmp_path_factory.mktemp("task")
    yield lay_out(folder)
    shutil.rmtree(folder)  # the data above all: a store is megabytes


@pytest.fixture(scope="module")
def filled_store(task) -> None:
    """Fill the test file's task with the town's data. Its store then holds 2023-01 to 2025-12.

    Parameters
    ----------
    task : loop.Task
        The test file's task.
    """
    fill(task)


@pytest.fixture(scope="session")
def recording_judge() -> Callable[[list[tuple]], Callable[..., dict]]:
    """Give a test a judge that writes down every question it is asked, then answers it truly.

    A command that is handed its judge, as start(), advance() and holdout() are, can be
    handed this one in loop.judge()'s place. The answers are the real judge's, so the
    command does what it always does, and the test can read which questions it asked.

    Returns
    -------
    Callable[[list[tuple]], Callable[..., dict]]
        `recording_judge(asked)`: a judge that adds each question to the list asked, as the
        command, then what followed it, and passes it on to loop.judge(). The task the
        question was about is left out.
    """

    def make(asked) -> Callable[..., dict]:
        def judge(task, command, *args) -> dict:
            asked.append((command, *args))
            return loop.judge(task, command, *args)

        return judge

    return make


@pytest.fixture(scope="session")
def on_validation() -> Callable[[list[tuple]], list[tuple]]:
    """Give a test a way to pick out the questions to the judge that measure the validation period.

    Only judging an idea may (docs/adr/0005): "compare", or "score" with the period "val".

    Returns
    -------
    Callable[[list[tuple]], list[tuple]]
        `on_validation(asked)`: the questions in asked, as recording_judge() writes them
        down, that measure the validation period. Empty if there are none.
    """

    def pick(asked) -> list[tuple]:
        return [
            (command, *args)
            for command, *args in asked
            if command == "compare" or (command == "score" and args[0] == "val")
        ]

    return pick


@pytest.fixture(scope="module")
def make_task(tmp_path_factory) -> Iterator[Callable[..., loop.Task]]:
    """Give a test file a way to make more tasks of its own, each under other settings.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        pytest's own fixture, which makes temporary folders.

    Yields
    ------
    Callable[..., loop.Task]
        `make_task(name, **changes)`: a new task named for its folder, laid out as the task
        fixture's is, with the settings in changes in place of the town's, for example
        `target="demand"`. Its store is already filled by the town's own generator,
        make_data.py, so it holds the town's days under those settings.
    """
    made = []

    def make(name, **changes) -> loop.Task:
        folder = tmp_path_factory.mktemp(name)
        made.append(folder)
        task = lay_out(folder, **changes)
        fill(task)
        return task

    yield make
    for folder in made:
        shutil.rmtree(folder)
