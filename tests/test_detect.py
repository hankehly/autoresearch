"""Proves the estimate of the smallest improvement the judge reliably detects (detect.py) and the
checks the town's simulation makes of it (tasks/town/scripts/detect_sim.py). Run it from the
repo root:

    uv run pytest tests/test_detect.py

Every test types its numbers in or draws them from a fixed seed. No town is built, no
simulation is run and no Docker is needed.
"""

import numpy as np
import pytest

import detect
import detect_sim
import judge


@pytest.fixture(scope="session", autouse=True)
def images() -> None:
    """Take the place of conftest.py's fixture of the same name, which builds the Docker
    images before the first test. Nothing here uses them."""


def differences(change, days=365, seed=1) -> tuple[np.ndarray, np.ndarray]:
    """Make up two models' daily errors whose average difference is about `change`.

    Parameters
    ----------
    change : float
        The true change: below zero when the second model is better.
    days : int
        How many days.
    seed : int
        Another seed gives other days.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The first model's errors and the second's.
    """
    rng = np.random.default_rng(seed)
    old = rng.uniform(2, 4, days)
    return old, old + change + rng.normal(0, 0.5, days)


# --- The estimate ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("number", "by_hand"),
    [(1, 0.049 * 2.905), (10, 0.049 * 5.167), (20, 0.049 * 6.024)],
)
def test_estimate_by_hand(number, by_hand) -> None:
    assert detect.smallest_detectable(0.049, 365, 365, number) == pytest.approx(by_hand, rel=1e-3)


def test_needed_is_what_finding_14s_simulation_measured() -> None:
    # The smallest detectable improvement of t-6-blocks with no link, over 100,000 series, in
    # standard deviations of the MAE change. The simulation never calls detect.needed()
    measured = {1: 2.906, 10: 5.180, 20: 6.033}
    for number, size in measured.items():
        assert detect.needed(number) == pytest.approx(size, rel=0.01)


def test_four_times_the_validation_halves_it() -> None:
    one, four = (detect.smallest_detectable(0.049, 365, days, 5) for days in (365, 4 * 365))
    assert four == pytest.approx(one / 2)


def test_spread_is_the_chance_in_the_average() -> None:
    # 365 days that each vary by 0.5 on their own: their average varies by 0.5 / sqrt(365)
    spreads = [detect.spread(*differences(-0.1, seed=seed)) for seed in range(20)]
    assert np.mean(spreads) == pytest.approx(0.5 / 365**0.5, rel=0.05)


def test_the_judge_keeps_an_improvement_of_that_size_4_times_in_5() -> None:
    # The judge itself, on 400 made-up validation periods with that true change
    size = detect.smallest_detectable(0.5 / 365**0.5, 365, 365, 1)
    kept = [
        new.mean() - old.mean() + judge.margin_of_error(old, new, judge.bar(1)) < 0
        for old, new in (differences(-size, seed=seed) for seed in range(400))
    ]
    assert np.mean(kept) == pytest.approx(detect.DETECTED, abs=0.06)


def test_carry_over_of_weekly_differences() -> None:
    weeks = detect_sim.weekly(0.5, 5_000, np.random.default_rng(0))
    new = np.repeat(weeks, 7)
    assert detect.carry_over(np.zeros(len(new)), new) == pytest.approx(0.5, abs=0.05)


# --- The simulation's reading of the judge -----------------------------------------------------


def test_judged_scores_the_first_days_of_the_validation_period() -> None:
    practice, (old, new) = differences(-0.1, seed=1), differences(-0.1, days=3 * 365, seed=2)
    lengths = [365, 2 * 365, 3 * 365]
    found = detect_sim.judged(practice, (old, new), lengths)
    assert found.shape == (9, 3)
    for c, (months, number) in enumerate(detect_sim.CELLS):
        days = lengths[detect_sim.LENGTHS.index(months)]
        assert found[c, 0] == new[:days].mean() - old[:days].mean()
        spread = detect.spread(*practice)  # practice alone, never the validation period
        upper = found[c, 0] + judge.margin_of_error(old[:days], new[:days], judge.bar(number))
        assert found[c, 1] == upper  # the judge's own margin
        assert found[c, 2] == detect.smallest_detectable(spread, 365, days, number)


# --- The answer read off the towns -------------------------------------------------------------


def test_summarize_by_hand() -> None:
    # Ten towns, a true change of -0.10. With it taken off, the upper bounds are -0.015, -0.005,
    # 0.005 and so on up to 0.075. Two towns in ten keep an idea that is no better, and the
    # improvement that 80% of them keep is 0.057 (two tenths of the way from 0.055 to 0.065)
    upper = -0.015 + 0.01 * np.arange(10) - 0.10
    estimates = 0.057 * np.array([1.0] * 7 + [1.3, 1.4, 0.6])
    found = np.column_stack([np.full(10, -0.10), upper, estimates])
    cell = detect_sim.summarize(found, -0.10)
    assert cell["measured"] == pytest.approx(0.057)
    assert cell["false_positives"] == 0.2
    assert cell["kept"] == 1.0  # every upper bound is below zero at the true change
    assert (cell["kept_0.02"], cell["kept_0.05"], cell["kept_0.10"]) == (0.4, 0.7, 1.0)
    assert cell["ratio"] == pytest.approx(1.0)
    assert cell["near"] == 0.8  # 1.3 is within a third, 1.4 and 0.6 are not


def row(ratios, false_positives, nominal=0.05) -> dict:
    """One pair's summary, with only what check() reads."""
    return {"ratios": np.array(ratios), "false_positives": false_positives, "nominal": nominal}


@pytest.mark.parametrize(
    ("ratio", "passes"), [(0.79, False), (0.8, True), (1.25, True), (1.26, False)]
)
def test_right_on_average_at_its_edges(ratio, passes) -> None:
    assert detect_sim.check([row([ratio] * 5, 0.05)])["right_on_average"] is passes


@pytest.mark.parametrize(("far", "passes"), [(2, True), (3, False)])
def test_trusted_at_its_edge(far, passes) -> None:
    ratios = [1.0] * (10 - far) + [1.5] * far
    assert detect_sim.check([row(ratios, 0.05)])["trusted"] is passes


@pytest.mark.parametrize(("rate", "passes"), [(0.075, True), (0.076, False)])
def test_not_fooled_at_its_edge(rate, passes) -> None:
    assert detect_sim.check([row([1.0], rate)])["not_fooled"] is passes


def test_every_pair_counts_equally() -> None:
    found = detect_sim.check([row([1.0] * 4, 0.02), row([2.0] * 4, 0.10)])
    assert found["false_positives"] == pytest.approx(0.06)
    assert found["near"] == 0.5


# --- Differences that carry over ---------------------------------------------------------------


@pytest.mark.parametrize("correlation", detect_sim.CARRY_OVER)
def test_weekly_differences_carry_over_as_asked(correlation) -> None:
    weeks = detect_sim.weekly(correlation, 50_000, np.random.default_rng(0))
    assert weeks.mean() == pytest.approx(0, abs=0.03)
    assert weeks.std() == pytest.approx(1, abs=0.03)
    assert np.corrcoef(weeks[:-1], weeks[1:])[0, 1] == pytest.approx(correlation, abs=0.02)


def test_the_pairs_are_12_and_differ() -> None:
    names = [tuple(map(detect_sim.R.model_id, pair)) for pair in detect_sim.PAIRS.values()]
    assert len(set(names)) == 12
    assert all(old != new for old, new in names)
