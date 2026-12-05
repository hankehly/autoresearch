"""Proves that a gain's margin of error and the judge's verdict are two readings of the same re-deals. Run it from the repo root:

    uv run pytest tests/test_margin.py

The verdict counts wins: an idea is kept when it wins at least the bar's share of the
re-deals (win_share() and bar() in judge/judge.py). The margin of error is read off the same
re-deals (margin_of_error() there): the measured gain, minus the gain that only 100% minus
the bar of the re-deals fall below. So an idea is kept exactly when its gain is bigger than
its margin of error, and every test here checks the two against each other or against a
number worked out by hand.

Both are plain functions of two lists of daily misses, so every test types its misses in or
draws them from a fixed seed: no data store and no Docker are needed, and the file takes
about a second. tests/test_loop.py asks the real judge program for the margins of two
models whose scores we know.
"""

import numpy as np
import pytest

import judge


@pytest.fixture(scope="session", autouse=True)
def images() -> None:
    """Take the place of conftest.py's fixture of the same name, which builds the Docker
    images before the first test. Nothing here uses them, so this file passes with Docker
    stopped."""


def misses(true_gain, days=365, seed=1) -> tuple[np.ndarray, np.ndarray]:
    """Make up the daily misses of a champion and of an idea, the same every time.

    Parameters
    ----------
    true_gain : float
        How much lower the idea's miss is on an average day.
    days : int
        How many days the scored period has.
    seed : int
        Which made-up period: another seed gives other days.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The champion's miss on each day, then the idea's. Day by day the idea's is the
        champion's minus the true gain, plus chance: a spread of 0.5 that no day shares
        with another.
    """
    rng = np.random.default_rng(seed)
    old = rng.uniform(2, 4, days)
    return old, old - true_gain + rng.normal(0, 0.5, days)


def gain(old, new) -> float:
    """Work out the measured gain, as the judge does.

    Parameters
    ----------
    old : np.ndarray
        The champion's miss on each day.
    new : np.ndarray
        The idea's, on the same days.

    Returns
    -------
    float
        The champion's average miss minus the idea's.
    """
    return float(old.mean() - new.mean())


# --- Kept exactly when the gain is bigger than its margin of error --------------------------


def test_an_idea_clears_a_bar_it_just_reaches_and_misses_a_bar_one_re_deal_higher():
    old, new = misses(true_gain=0.05)
    wins = round(judge.win_share(old, new) * judge.RESHUFFLES)
    assert 5_000 < wins < judge.RESHUFFLES  # a close call: it wins most re-deals, not all
    # the bar it just reaches: the judge keeps it, so its gain is the bigger number
    assert gain(old, new) > judge.margin_of_error(old, new, bar=wins / judge.RESHUFFLES)
    # one re-deal more than it won: the judge throws it away, so its gain is not
    assert gain(old, new) <= judge.margin_of_error(old, new, bar=(wins + 1) / judge.RESHUFFLES)


# Ideas with no true gain, a small one and a clear one, on periods of 12 months, 12 months
# with a 29 February and 18 months, each judged as the 1st idea, the 4th, the 10th, the 16th,
# the 300th, and as number 8.33 (8 tries and a one-month advance). Some are kept and some are
# thrown away: the test checks that, so it cannot pass by never keeping anything.
BARS = [judge.bar(number) for number in (1, 4, 8.33, 10, 16, 300)]
IDEAS = [
    misses(true_gain, days, seed)
    for true_gain in (0.0, 0.02, 0.05, 0.08)
    for days in (365, 366, 548)
    for seed in (1, 2, 3)
]


def test_an_idea_is_kept_exactly_when_its_gain_is_bigger_than_its_margin_of_error():
    verdicts = []
    for old, new in IDEAS:
        for bar in BARS:
            kept = judge.win_share(old, new) >= bar  # the verdict, as compare() gives it
            assert kept == (gain(old, new) > judge.margin_of_error(old, new, bar))
            verdicts.append(kept)
    assert 20 < sum(verdicts) < len(verdicts) - 20  # many of each verdict


def test_an_idea_that_changes_no_days_miss_has_no_gain_and_no_margin_and_is_not_kept():
    old, _ = misses(true_gain=0.0)
    assert judge.win_share(old, old) == 0  # it wins no re-deal: thrown away
    assert gain(old, old) == 0
    assert judge.margin_of_error(old, old, bar=0.95) == 0  # and 0 is not bigger than 0


# --- What the margin of error measures ------------------------------------------------------


def test_a_gain_that_is_the_same_on_every_day_has_no_margin_of_error():
    # the idea misses by 1 less on every day, so every re-deal gains 1: none of it is chance
    old, _ = misses(true_gain=0.0)
    assert judge.margin_of_error(old, old - 1, bar=0.95) == pytest.approx(0, abs=1e-9)
    assert judge.win_share(old, old - 1) == 1


def test_the_margin_of_error_grows_with_the_bar():
    old, new = misses(true_gain=0.05)
    margins = [judge.margin_of_error(old, new, bar) for bar in BARS]
    assert margins == sorted(margins)
    assert margins[0] < margins[-1]


def test_at_a_95_percent_bar_the_margin_is_about_1_645_standard_deviations_of_the_gain():
    # The made-up days share nothing with one another, so the gain's standard deviation can
    # be worked out without a re-deal: the spread of the daily gains over the square root of
    # the number of days. Here that is 0.5 / sqrt(3,640) = 0.0083, and 1.645 of them (the
    # share of a bell curve below that is 95%) are 0.0136. Ten years of days, so that the
    # re-deals have 520 weeks to draw from and settle close to it.
    old, new = misses(true_gain=0.05, days=3_640)
    by_hand = 1.645 * (old - new).std() / np.sqrt(len(old))
    assert by_hand == pytest.approx(0.0136, abs=0.0005)
    assert judge.margin_of_error(old, new, bar=0.95) == pytest.approx(by_hand, rel=0.1)
