"""What the test files share. pytest loads this file by itself, before any test file.

Run the tests from the repo root (Docker must be running; no login token is needed):

    uv run pytest                        # every test (about 3.5 minutes)
    uv run pytest tests/test_store.py    # one file
    uv run pytest -k proxy               # the tests with "proxy" in their names
    uv run pytest -v                     # one line per test, by name

No test works on tasks/town: none touches its data/ or state/, and none changes its
agent/. Each test file gets a task folder of its own (the task fixture below), outside the
repo. Its data store is empty, so a fresh checkout needs no `make_data.py` first, and its
as-of date is 2025-12, so the scores a test expects stay right after the town's as-of date
has advanced. A function is handed the task it works on, and a program a test starts is
told it with --task, so nothing can reach the town by mistake.
GitHub runs the same command on every pull request (.github/workflows/ci.yml).

A fixture is a function that prepares something a test needs. A test asks for one by naming
it as a parameter. "module" scope means it runs once for a test file, "session" scope once
for the whole run, and `autouse` means every test gets it without asking.
"""

import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

import loop

ROOT = Path(__file__).resolve().parent.parent
TOWN = ROOT / "tasks" / "town"  # read here, never written


@pytest.fixture(scope="session", autouse=True)
def images() -> None:
    """Build the three Docker images before the first test, so the tests check the
    sandboxes as the current files describe them. Quick when nothing has changed."""
    loop.build()


@pytest.fixture(scope="module")
def task(tmp_path_factory) -> Iterator[loop.Task]:
    """Give a test file a task folder of its own, laid out as tasks/town is.

    It holds the town's brief and the as-of date 2025-12, which tasks/town had on a fresh
    checkout. It has no champion, no ledgers and no data yet: a test file writes the model it
    starts from, and fills the store with the filled_store fixture or with make_data.py.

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
    (folder / "agent").mkdir()
    shutil.copy(TOWN / "agent" / "program.md", folder / "agent" / "program.md")
    (folder / "state").mkdir()
    (folder / "state" / "as_of.txt").write_text("2025-12\n")
    yield loop.Task(folder)
    shutil.rmtree(folder)  # the data above all: a store is megabytes


@pytest.fixture(scope="module")
def filled_store(task) -> None:
    """Fill the test file's task with the town's data, as a person does once after a fresh
    checkout. Its store then holds 2023-01 to 2025-12.

    Parameters
    ----------
    task : loop.Task
        The test file's task.
    """
    subprocess.run(
        [sys.executable, "tasks/town/scripts/make_data.py", "--task", str(task.folder)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
