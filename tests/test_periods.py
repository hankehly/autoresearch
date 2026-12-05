"""Proves that the judge counts the four periods back from the as-of date it is given. Run it from the repo root:

    uv run pytest tests/test_periods.py

periods() in judge/judge.py is handed an as-of date, the months in the data store and the
three period lengths, and reads no file. So every test here types them all in: no data store,
no as-of file, no settings file and no Docker are needed, and the file takes under a second.

tests/test_as_of.py asks the real judge program the same questions on a real store, and
follows the periods through an advance. tests/test_settings.py asks it about a task whose
settings file gives other lengths.
"""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import judge
import loop

ROOT = Path(__file__).resolve().parent.parent
# The town's period lengths, as its settings file (tasks/town/task.toml) gives them.
TOWNS_LENGTHS = {"holdout_months": 6, "validation_months": 12, "practice_months": 12}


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
    assert ends(judge.periods("2025-12", months("2023-01", "2025-12"), **TOWNS_LENGTHS)) == {
        "training": ("2023-01", "2023-06", 6),
        "practice": ("2023-07", "2024-06", 12),
        "val": ("2024-07", "2025-06", 12),
        "holdout": ("2025-07", "2025-12", 6),
    }


def test_as_of_2026_06_after_a_six_month_advance():
    assert ends(judge.periods("2026-06", months("2023-01", "2026-06"), **TOWNS_LENGTHS)) == {
        "training": ("2023-01", "2023-12", 12),
        "practice": ("2024-01", "2024-12", 12),
        "val": ("2025-01", "2025-12", 12),
        "holdout": ("2026-01", "2026-06", 6),
    }


def test_the_periods_come_back_oldest_first():
    found = judge.periods("2025-12", months("2023-01", "2025-12"), **TOWNS_LENGTHS)
    assert list(found) == ["training", "practice", "val", "holdout"]


def test_months_that_arrived_after_the_as_of_date_are_in_no_period():
    # six months have arrived and nobody has advanced: the periods are where they were
    arrived = judge.periods("2025-12", months("2023-01", "2026-06"), **TOWNS_LENGTHS)
    assert arrived == judge.periods("2025-12", months("2023-01", "2025-12"), **TOWNS_LENGTHS)


@pytest.mark.parametrize("as_of", months("2025-12", "2026-12"))
def test_under_every_as_of_date_the_periods_follow_one_another_with_no_gap_and_no_month_twice(
    as_of,
):
    found = judge.periods(as_of, months("2023-01", "2026-12"), **TOWNS_LENGTHS)
    in_order = found["training"] + found["practice"] + found["val"] + found["holdout"]
    assert in_order == months("2023-01", as_of)
    assert [len(found[name]) for name in ("practice", "val", "holdout")] == [12, 12, 6]


def test_a_one_month_advance_moves_every_period_one_month_on():
    stored = months("2023-01", "2026-07")
    before, after = (
        judge.periods("2026-06", stored, **TOWNS_LENGTHS),
        judge.periods("2026-07", stored, **TOWNS_LENGTHS),
    )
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
        judge.periods("2026-06", months("2023-01", "2025-12"), **TOWNS_LENGTHS)
    line = str(stopped.value)
    assert line == "The data store ends at 2025-12, before the as-of date, 2026-06."


def test_it_stops_with_one_line_if_the_store_has_no_month_before_the_practice_period():
    # counting back from 2025-06, the practice period starts at the store's first month
    with pytest.raises(ValueError) as stopped:
        judge.periods("2025-06", months("2023-01", "2025-12"), **TOWNS_LENGTHS)
    line = str(stopped.value)
    assert len(line.splitlines()) == 1
    assert "before the practice period, 2023-01 to 2023-12" in line
    assert line.endswith("The as-of date is 2025-06.")


def test_one_month_before_the_practice_period_is_enough():
    found = judge.periods("2025-07", months("2023-01", "2025-12"), **TOWNS_LENGTHS)
    assert found["training"] == ["2023-01"]


# --- A task with other period lengths: the same rule, counted with its own lengths ------------
# The lengths are a task's settings (its task.toml). A task whose margins of error are wider
# may choose a longer validation period, for example.


def test_holdout_3_validation_18_practice_6_as_of_2025_12():
    found = judge.periods(
        "2025-12",
        months("2023-01", "2025-12"),
        holdout_months=3,
        validation_months=18,
        practice_months=6,
    )
    assert ends(found) == {
        "training": ("2023-01", "2023-09", 9),
        "practice": ("2023-10", "2024-03", 6),
        "val": ("2024-04", "2025-09", 18),
        "holdout": ("2025-10", "2025-12", 3),
    }


def test_holdout_1_validation_24_practice_1_after_a_six_month_advance():
    found = judge.periods(
        "2026-06",
        months("2023-01", "2026-06"),
        holdout_months=1,
        validation_months=24,
        practice_months=1,
    )
    assert ends(found) == {
        "training": ("2023-01", "2024-04", 16),
        "practice": ("2024-05", "2024-05", 1),
        "val": ("2024-06", "2026-05", 24),
        "holdout": ("2026-06", "2026-06", 1),
    }


def test_with_other_lengths_one_month_before_the_practice_period_is_still_enough():
    # a practice period of 17 months, counted back from 2025-12, starts at 2023-02
    found = judge.periods(
        "2025-12",
        months("2023-01", "2025-12"),
        holdout_months=6,
        validation_months=12,
        practice_months=17,
    )
    assert found["training"] == ["2023-01"]


def test_with_other_lengths_no_month_before_the_practice_period_stops_with_the_same_line():
    # 18 months: the practice period starts at the store's first month, 2023-01
    with pytest.raises(ValueError) as stopped:
        judge.periods(
            "2025-12",
            months("2023-01", "2025-12"),
            holdout_months=6,
            validation_months=12,
            practice_months=18,
        )
    line = str(stopped.value)
    assert len(line.splitlines()) == 1
    assert "before the practice period, 2023-01 to 2024-06" in line


# --- The 7-day blocks the judge reshuffles: as many as the scored period has whole weeks -------
# The last block takes the days left over. So any 12 months, 365 or 366 days, are the 52
# weeks the judge always reshuffled, and a period of another length has as many blocks as it
# has whole weeks.


def blocks(days) -> list[int]:
    """How many days each 7-day block of a scored period holds, oldest block first.

    Parameters
    ----------
    days : int
        How many days the period has.

    Returns
    -------
    list[int]
        One number per block: the judge's weeks(), counted.
    """
    return [int(count) for count in np.bincount(judge.weeks(days))]


@pytest.mark.parametrize(
    "days, count, last",
    [
        pytest.param(365, 52, 8, id="12 months"),
        pytest.param(366, 52, 9, id="12 months with a 29 February"),
        pytest.param(181, 25, 13, id="6 months, 2023-01 to 2023-06"),
        pytest.param(548, 78, 9, id="18 months, 2024-04 to 2025-09"),
        pytest.param(28, 4, 7, id="one February"),
    ],
)
def test_a_period_has_one_block_per_whole_week_and_the_last_takes_the_days_left_over(
    days, count, last
):
    held = blocks(days)
    assert (len(held), held[-1]) == (count, last)
    assert set(held[:-1]) == {7}  # every block but the last is a week
    assert sum(held) == days


# The brief tells the agent how many weeks the judge re-deals. The loop never imports the
# judge, so it counts them itself (whole_weeks() in loop.py), and the two counts meet here.


@pytest.mark.parametrize(
    "first, count",
    [("2024-07", 12), ("2023-03", 12), ("2024-04", 18), ("2023-07", 6), ("2024-02", 1)],
    ids=["12 months", "12 months with a 29 February", "18 months", "6 months", "one February"],
)
def test_the_brief_gives_as_many_weeks_as_the_judge_re_deals(first, count):
    spanned = [str(month) for month in pd.period_range(first, periods=count, freq="M")]
    days = sum(pd.Period(month).days_in_month for month in spanned)
    assert loop.whole_weeks(spanned) == len(blocks(days))


# The SHA-256 of the re-deals the judge drew before the number of blocks was worked out from
# the period's length. They were one table, drawn once:
#
#     git show d5f0cad:judge/judge.py | grep -n "^WEEKS\|^RESHUFFLES\|^PICKS"
#     62:WEEKS = 52
#     63:RESHUFFLES = 10_000  # how many times we re-deal the weeks
#     66:PICKS = np.random.default_rng(0).integers(0, WEEKS, size=(RESHUFFLES, WEEKS))
#
#     uv run python -c "import hashlib, numpy as np; print(hashlib.sha256(np.random.default_rng(0)
#         .integers(0, 52, size=(10_000, 52)).tobytes()).hexdigest())"
OLD_RE_DEALS_SHA256 = "f7eb85e4d6d10ae8b5b93d945cddf7fa98cc5861f32ba3702ec79ecf71cabdcf"


def test_for_52_blocks_the_judge_re_deals_them_as_it_always_has():
    re_deals = judge.re_deals(52)
    assert re_deals.shape == (10_000, 52)
    assert hashlib.sha256(re_deals.tobytes()).hexdigest() == OLD_RE_DEALS_SHA256


def test_for_78_blocks_each_re_deal_draws_78_of_them():
    re_deals = judge.re_deals(78)
    assert re_deals.shape == (10_000, 78)
    assert (re_deals.min(), re_deals.max()) == (0, 77)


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
