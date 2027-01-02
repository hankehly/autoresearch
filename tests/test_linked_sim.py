"""Proves the methods, the made-up links and the decision rule of issue #84's simulation
(tasks/town/scripts/linked_sim.py). Run it from the repo root:

    uv run pytest tests/test_linked_sim.py

Every test types its numbers in or draws them from a fixed seed. No town is built, no
simulation is run and no Docker is needed.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import judge
import linked_sim as L


@pytest.fixture(scope="session", autouse=True)
def images() -> None:
    """Take the place of conftest.py's fixture of the same name, which builds the Docker
    images before the first test. Nothing here uses them."""


def draws(weeks=52, count=4, seed=0) -> np.ndarray:
    """Draw a few unlinked series."""
    return np.random.default_rng(seed).normal(size=(count, weeks))


# --- The links ---------------------------------------------------------------------------------


def long_link(k) -> float:
    return L.SPELL_SHARE * max(0, 1 - k / L.SPELL)


@pytest.mark.parametrize("link", L.LINKS)
def test_each_link_is_as_strong_as_it_says(link) -> None:
    found = L.series(link, 4000, 104, np.random.default_rng(0))
    assert found.mean() == pytest.approx(0, abs=0.02)
    assert found.std() == pytest.approx(1, abs=0.01)
    for k in (1, 2, 4, 8, 12):
        if link == "long":
            expected = long_link(k)
        else:
            expected = 0.0 if link == "none" else float(link.split()[1]) ** k
        assert (found[:, :-k] * found[:, k:]).mean() == pytest.approx(expected, abs=0.02)


# --- The methods -------------------------------------------------------------------------------


@pytest.mark.parametrize(("weeks", "blocks"), [(52, 13), (52, 6), (104, 13), (156, 19), (156, 6)])
def test_blocks_cover_every_week_once(weeks, blocks) -> None:
    starts, sizes = L.cut(weeks, blocks)
    assert len(sizes) == blocks and sizes.sum() == weeks
    assert sizes.max() - sizes.min() <= 1
    assert starts.tolist() == [0, *np.cumsum(sizes)[:-1]]


def test_weeks_is_the_win_share_the_judge_used_until_issue_86() -> None:
    weekly = draws() - 0.2
    found = L.METHODS["weeks"](weekly)
    for one, upper in zip(weekly, found, strict=True):
        new = np.repeat(one, 7)
        old = np.zeros(len(new))
        for bar, value in zip(L.BARS, upper, strict=True):
            assert (value < 0) == (judge.win_share(old, new) >= bar)


@pytest.mark.parametrize("weeks", [52, 104, 156])
def test_t_6_blocks_is_the_judge(weeks) -> None:
    weekly = draws(weeks) - 0.2
    for one, upper in zip(weekly, L.METHODS["t-6-blocks"](weekly), strict=True):
        new = np.repeat(one, 7)
        old = np.zeros(len(new))
        by_judge = [new.mean() + judge.margin_of_error(old, new, bar) for bar in L.BARS]
        assert upper == pytest.approx(by_judge)


def test_bootstrap_of_blocks_moves_whole_blocks() -> None:
    # 13 blocks of 4 equal weeks: the same as a bootstrap of 13 single weeks
    thirteen = draws(13)
    found = L.METHODS["blocks-4"](np.repeat(thirteen, 4, axis=1))
    assert found == pytest.approx(L.by_bootstrap(thirteen, 13))


def test_t_test_is_scipys() -> None:
    weekly = draws()
    found = L.METHODS["t-4"](weekly)
    for one, upper in zip(weekly, found, strict=True):
        test = stats.ttest_1samp(one.reshape(13, 4).mean(axis=1), 0)
        for bar, value in zip(L.BARS, upper, strict=True):
            by_scipy = test.confidence_interval(
                2 * bar - 1
            ).high  # its upper end is one-sided at bar
            assert value == pytest.approx(by_scipy)


def test_six_blocks_is_t_8_at_12_months_only() -> None:
    one, two = draws(52), draws(104)
    assert L.METHODS["t-6-blocks"](one) == pytest.approx(L.METHODS["t-8"](one))
    assert L.METHODS["t-6-blocks"](two) != pytest.approx(L.METHODS["t-8"](two))


def test_widening_is_right_on_long_series() -> None:
    rng = np.random.default_rng(0)
    assert L.widening(L.series("none", 50, 20_000, rng)).mean() == pytest.approx(1, abs=0.03)
    weights = [1 - k / 9 for k in range(1, 9)]
    expected = (1 + 2 * sum(w * long_link(k) for k, w in enumerate(weights, 1))) ** 0.5
    found = L.widening(L.series("long", 50, 20_000, rng)).mean()
    assert found == pytest.approx(expected, rel=0.03)


def test_widening_never_narrows() -> None:
    ups_and_downs = np.tile([1.0, -1.0], (1, 26))
    assert L.widening(ups_and_downs).tolist() == [1.0]


@pytest.mark.parametrize("method", L.METHODS)
def test_a_true_change_moves_the_upper_bound_by_as_much(method) -> None:
    # So the smallest detectable improvement can be read off series with no true change
    weekly = draws()
    assert L.METHODS[method](weekly - 0.3) == pytest.approx(L.METHODS[method](weekly) - 0.3)


def test_the_final_check_draws_other_series() -> None:
    first, final = (L.judge_series((s, 0, 0, 5, ("t-4",), (12,))) for s in (0, 1))
    assert not np.allclose(first, final)


# --- The decision rule -------------------------------------------------------------------------


def results(times=None, sizes=None) -> pd.DataFrame:
    """Make up the results of every method: all unsafe and as good as today's, unless told.

    Parameters
    ----------
    times : dict, optional
        By (method, months): times the nominal rate, in every cell of that method and length.
    sizes : dict, optional
        By method: its smallest detectable improvement.
    """
    return pd.DataFrame(
        {
            "method": method,
            "months": months,
            "link": link,
            "try_number": number,
            "times_nominal": (times or {}).get((method, months), 9.0),
            "detectable": (sizes or {}).get(method, 1.0),
        }
        for method in L.METHODS
        for months in L.LENGTHS
        for link in L.LINKS
        for number in L.NUMBERS
    )


@pytest.mark.parametrize(
    ("link", "times", "passes"),
    [
        ("none", 1.5, True),
        ("none", 1.51, False),
        ("short 0.3", 1.5, True),
        ("short 0.3", 1.51, False),
        ("long", 2.0, True),
        ("long", 2.01, False),
        ("short 0.5", 50.0, True),
    ],
)
@pytest.mark.parametrize("number", L.NUMBERS)
def test_safe_at_its_edges(link, times, passes, number) -> None:
    rows = pd.DataFrame({"link": list(L.LINKS) * 3, "try_number": np.repeat(L.NUMBERS, 6)})
    here = (rows["link"] == link) & (rows["try_number"] == number)
    assert L.safe(rows.assign(times_nominal=np.where(here, times, 1.0))) is passes


def test_the_safe_method_that_detects_the_smallest_improvement_is_chosen() -> None:
    times = {("t-4", 12): 1.0, ("t-8", 12): 1.0, ("widened", 12): 1.0}
    sizes = {"weeks": 1.0, "blocks-4": 1.05, "t-4": 1.4, "t-8": 1.3, "widened": 1.2}
    assert L.decide(results(times, sizes)) == ("widened", 12)


def test_within_2_percent_the_first_listed_is_chosen() -> None:
    times = {("t-4", 12): 1.0, ("widened", 12): 1.0}
    assert L.decide(results(times, {"t-4": 1.22, "widened": 1.2})) == ("t-4", 12)
    assert L.decide(results(times, {"t-4": 1.23, "widened": 1.2})) == ("widened", 12)


def test_the_shortest_safe_length_is_chosen() -> None:
    times = {("t-4", 36): 1.0, ("t-6-blocks", 24): 1.0, ("t-6-blocks", 36): 1.0}
    assert L.decide(results(times, {"t-6-blocks": 2.0})) == ("t-6-blocks", 24)
    assert L.decide(results()) is None


def test_summarize_by_hand() -> None:
    found = L.summarize(np.array([-0.1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]), 1)
    assert found["false_positives"] == pytest.approx(1 / 11)
    assert found["times_nominal"] == pytest.approx(1 / 11 / 0.05)
    assert found["detectable"] == pytest.approx(0.8)
