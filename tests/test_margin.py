"""Proves the judge's verdict: a one-sided t-test on the MAE changes of 6 blocks of weeks. Run it
from the repo root:

    uv run pytest tests/test_margin.py

An idea is kept exactly when its MAE change plus its margin of error is below zero
(margin_of_error() in judge/judge.py). The MAE change is the idea's MAE minus the champion's,
below zero when the idea is better. The margin is checked against scipy's own t-test and
against numbers worked out by hand.

They are plain functions of two lists of daily errors, so every test types its errors in or
draws them from a fixed seed: no data store and no Docker are needed, and the file takes
about a second. tests/test_loop.py asks the real judge program for the margins of two
models whose scores we know, and tests/test_linked_sim.py checks the judge against the
simulation that chose the method.
"""

import numpy as np
import pytest
from scipy import stats

import judge


@pytest.fixture(scope="session", autouse=True)
def images() -> None:
    """Take the place of conftest.py's fixture of the same name, which builds the Docker
    images before the first test. Nothing here uses them, so this file passes with Docker
    stopped."""


def misses(true_change, days=730, seed=1) -> tuple[np.ndarray, np.ndarray]:
    """Make up the daily absolute errors of a champion and of an idea, the same every time.

    Parameters
    ----------
    true_change : float
        The idea's error minus the champion's on an average day: below zero when the idea
        is better.
    days : int
        How many days the scored period has.
    seed : int
        Which made-up period: another seed gives other days.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The champion's error on each day, then the idea's. Day by day the idea's is the
        champion's plus the true change, plus chance: a spread of 0.5 that no day shares
        with another.
    """
    rng = np.random.default_rng(seed)
    old = rng.uniform(2, 4, days)
    return old, old + true_change + rng.normal(0, 0.5, days)


def in_blocks(changes, weeks_each) -> tuple[np.ndarray, np.ndarray]:
    """Make up a period whose 6 blocks change the MAE by known amounts."""
    new = np.repeat(np.array(changes, dtype=float), np.array(weeks_each) * 7)
    return np.zeros(len(new)), new


NUMBERS = (1, 4, 8.33, 10, 16, 300)
BARS = [judge.bar(number) for number in NUMBERS]


# --- The blocks -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("days", "held"),
    [
        (365, [63, 63, 63, 63, 56, 57]),  # 12 months: 52 weeks, the last one of 8 days
        (730, [126, 126, 119, 119, 119, 121]),  # 24 months: 104 weeks, the last one of 9 days
        (731, [126, 126, 119, 119, 119, 122]),  # with a 29 February
        (42, [7] * 6),  # the shortest period it can cut
    ],
)
def test_the_6_blocks_hold_every_day_once_in_whole_weeks(days, held):
    # the change on a day is its place in the period, so each block's average gives its days away
    day = np.arange(days, dtype=float)
    ends = np.cumsum(held)
    expected = [day[end - size : end].mean() for end, size in zip(ends, held, strict=True)]
    assert ends[-1] == days
    assert judge.block_changes(np.zeros(days), day) == pytest.approx(expected)


# --- The margin of error --------------------------------------------------------------------


def test_the_margin_by_hand():
    old, new = in_blocks([-0.3, -0.1, -0.2, -0.4, -0.2, 0.0], [17] * 6)
    # their standard deviation is sqrt(0.1 / 5) = 0.1414, over sqrt(6) = 0.0577
    assert judge.margin_of_error(old, new, judge.bar(1)) == pytest.approx(0.1163, abs=1e-4)
    assert judge.margin_of_error(old, new, judge.bar(10)) == pytest.approx(0.2328, abs=1e-4)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("bar", BARS)
def test_the_margin_is_scipys_one_sided_t_test_on_the_blocks(bar, seed):
    old, new = misses(-0.05, days=6 * 17 * 7, seed=seed)  # equal blocks, as a t-test takes them
    blocks = (new - old).reshape(6, -1).mean(axis=1)
    change = new.mean() - old.mean()
    upper = change + judge.margin_of_error(old, new, bar)
    interval = stats.ttest_1samp(blocks, 0).confidence_interval(2 * bar - 1)
    assert upper == pytest.approx(interval.high)  # a two-sided interval's upper end
    _, p = stats.ttest_1samp(blocks, 0, alternative="less")
    assert (upper < 0) == (p < 1 - bar)


def test_the_margin_of_error_grows_with_the_bar():
    old, new = misses(true_change=-0.05)
    margins = [judge.margin_of_error(old, new, bar) for bar in BARS]
    assert margins == sorted(margins)
    assert margins[0] < margins[-1]


def test_a_change_that_is_the_same_on_every_day_has_no_margin_of_error():
    old, _ = misses(true_change=0.0)
    assert judge.margin_of_error(old, old - 1, bar=0.95) == pytest.approx(0, abs=1e-9)


def test_an_idea_that_changes_no_days_error_has_no_change_and_no_margin_and_is_not_kept():
    old, _ = misses(true_change=0.0)
    assert judge.margin_of_error(old, old, bar=0.95) == 0  # and 0 + 0 is not below zero


# --- The verdict ----------------------------------------------------------------------------


def verdict(monkeypatch, old, new, number) -> dict:
    """Ask compare() about made-up daily errors, in place of two models in the sandbox."""
    errors = {"champion": old, "idea": new}
    monkeypatch.setattr(judge, "daily_misses", lambda store, path, *rest: errors[path])
    return judge.compare("", "champion", "idea", number, [], "load", 1)


def test_an_idea_is_kept_exactly_when_its_mae_change_plus_its_margin_is_below_zero(monkeypatch):
    verdicts = []
    for true_change in (0.0, -0.05, -0.08, -0.15):
        for seed in range(4):
            old, new = misses(true_change, seed=seed)
            for number in NUMBERS:
                judged = verdict(monkeypatch, old, new, number)
                margin = judge.margin_of_error(old, new, judge.bar(number))
                assert judged["keep"] == (new.mean() - old.mean() + margin < 0)
                assert judged["margin"] == round(margin, 3)
                verdicts.append(judged["keep"])
    assert 20 < sum(verdicts) < len(verdicts) - 20  # many of each verdict


def test_a_models_win_in_one_block_alone_is_not_enough(monkeypatch):
    # the same MAE change of -0.2, once from every block and once from a single lucky one
    steady = in_blocks([-0.25, -0.15, -0.2, -0.25, -0.15, -0.2], [17] * 6)
    lucky = in_blocks([-1.2, 0, 0, 0, 0, 0], [17] * 6)
    assert verdict(monkeypatch, *steady, 1)["mae_change"] == -0.2
    assert verdict(monkeypatch, *lucky, 1)["mae_change"] == -0.2
    assert verdict(monkeypatch, *steady, 1)["keep"] is True
    assert verdict(monkeypatch, *lucky, 1)["keep"] is False


def test_models_that_are_no_better_are_kept_as_often_as_the_level_says():
    kept = [
        new.mean() - old.mean() + judge.margin_of_error(old, new, judge.bar(1)) < 0
        for old, new in (misses(0.0, seed=seed) for seed in range(2000))
    ]
    assert np.mean(kept) == pytest.approx(0.05, abs=0.015)
