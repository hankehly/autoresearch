"""Proves that the judge counts the four periods back from the as-of date it is given. Run it from the repo root:

    uv run pytest tests/test_periods.py

periods() in judge/judge.py is handed two values, an as-of date and the months in the data
store, and reads no file. So every test here types both in: no data store, no as-of file and
no Docker are needed, and the file takes under a second.

tests/test_as_of.py asks the real judge program the same questions on a real store, and
follows the periods through an advance.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import judge

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session", autouse=True)
def images() -> None:
    """Take the place of conftest.py's fixture of the same name, which builds the Docker
    images before the first test. Nothing here uses them, so this file passes with Docker
    stopped."""


def months(first, last) -> list[str]:
    """List every month from first to last, as the data store lists its months.

    Parameters
    ----------
    first : str
        The oldest month, written as year-month.
    last : str
        The newest month, written as year-month.

    Returns
    -------
    list[str]
        The months, oldest first: months("2025-11", "2026-01") is 2025-11, 2025-12, 2026-01.
    """
    return [str(month) for month in pd.period_range(first, last, freq="M")]


def ends(found) -> dict[str, tuple[str, str, int]]:
    """Shorten what periods() returns to each period's first month, last month and length.

    Parameters
    ----------
    found : dict[str, list[str]]
        The four periods, each a list of months.

    Returns
    -------
    dict[str, tuple[str, str, int]]
        For each period: its first month, its last month and how many months it has.
    """
    return {name: (listed[0], listed[-1], len(listed)) for name, listed in found.items()}


# --- The table in docs/how-it-works.md and the README: the periods under two as-of dates ---


def test_as_of_2025_12_a_fresh_checkout():
    assert ends(judge.periods("2025-12", months("2023-01", "2025-12"))) == {
        "training": ("2023-01", "2023-06", 6),
        "practice": ("2023-07", "2024-06", 12),
        "val": ("2024-07", "2025-06", 12),
        "holdout": ("2025-07", "2025-12", 6),
    }


def test_as_of_2026_06_after_a_six_month_advance():
    assert ends(judge.periods("2026-06", months("2023-01", "2026-06"))) == {
        "training": ("2023-01", "2023-12", 12),
        "practice": ("2024-01", "2024-12", 12),
        "val": ("2025-01", "2025-12", 12),
        "holdout": ("2026-01", "2026-06", 6),
    }


def test_the_periods_come_back_oldest_first():
    found = judge.periods("2025-12", months("2023-01", "2025-12"))
    assert list(found) == ["training", "practice", "val", "holdout"]


def test_months_that_arrived_after_the_as_of_date_are_in_no_period():
    # six months have arrived and nobody has advanced: the periods are where they were
    arrived = judge.periods("2025-12", months("2023-01", "2026-06"))
    assert arrived == judge.periods("2025-12", months("2023-01", "2025-12"))


@pytest.mark.parametrize("as_of", months("2025-12", "2026-12"))
def test_under_every_as_of_date_the_periods_follow_one_another_with_no_gap_and_no_month_twice(
    as_of,
):
    found = judge.periods(as_of, months("2023-01", "2026-12"))
    in_order = found["training"] + found["practice"] + found["val"] + found["holdout"]
    assert in_order == months("2023-01", as_of)
    assert [len(found[name]) for name in ("practice", "val", "holdout")] == [
        judge.PRACTICE_MONTHS,
        judge.VALIDATION_MONTHS,
        judge.HOLDOUT_MONTHS,
    ]


def test_a_one_month_advance_moves_every_period_one_month_on():
    stored = months("2023-01", "2026-07")
    before, after = judge.periods("2026-06", stored), judge.periods("2026-07", stored)
    for name in ("practice", "val", "holdout"):
        assert (
            after[name][:-1] == before[name][1:]
        )  # it loses its oldest month and gains a newer one
    assert after["holdout"][-1] == "2026-07"
    # the month the practice period lost joins the training period
    assert after["training"] == before["training"] + before["practice"][:1]


# --- The judge stops when the store can't fill the periods -------------------------------


def test_it_stops_with_one_line_if_the_store_does_not_reach_the_as_of_date():
    with pytest.raises(ValueError) as stopped:
        judge.periods("2026-06", months("2023-01", "2025-12"))
    line = str(stopped.value)
    assert line == "The data store ends at 2025-12, before the as-of date, 2026-06."


def test_it_stops_with_one_line_if_the_store_has_no_month_before_the_practice_period():
    # counting back from 2025-06, the practice period starts at the store's first month
    with pytest.raises(ValueError) as stopped:
        judge.periods("2025-06", months("2023-01", "2025-12"))
    line = str(stopped.value)
    assert len(line.splitlines()) == 1
    assert "before the practice period, 2023-01 to 2023-12" in line
    assert line.endswith("The as-of date is 2025-06.")


def test_one_month_before_the_practice_period_is_enough():
    found = judge.periods("2025-07", months("2023-01", "2025-12"))
    assert found["training"] == ["2023-01"]


# --- The judge is told the as-of date: a command without one stops ------------------------
# The judge reads its command line before it looks for the data store, so these need no store.


def ask_the_judge(*command) -> subprocess.CompletedProcess:
    """Run judge.py from the repo root, as a person or the loop would.

    Parameters
    ----------
    *command : str
        What is typed after `uv run judge/judge.py`.

    Returns
    -------
    subprocess.CompletedProcess
        The finished run, with what it printed.
    """
    return subprocess.run(
        [sys.executable, "judge/judge.py", *command], cwd=ROOT, capture_output=True, text=True
    )


@pytest.mark.parametrize(
    "command",
    [
        ["score", "val", "model.py", "--task", "a-task"],
        ["compare", "model.py", "model.py", "3", "--task", "a-task"],
        ["practice", "model.py", "model.py", "--task", "a-task"],
        ["periods", "--task", "a-task"],
    ],
    ids=lambda command: command[0],
)
def test_a_command_with_no_as_of_date_stops_and_says_it_is_required(command):
    stopped = ask_the_judge(*command)
    assert stopped.returncode != 0
    assert stopped.stdout == ""
    assert stopped.stderr.strip().splitlines()[-1].endswith("required: --as-of")
