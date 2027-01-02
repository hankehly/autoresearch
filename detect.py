"""Estimate, before any try is spent, how small an improvement a task's judge can reliably detect.

    uv run detect.py CHAMPION.py OTHER.py --task tasks/tepco

CHAMPION.py and OTHER.py are two model files that differ about as much as the ideas to come will.
Both are measured in the model sandbox, so Docker must be running. It writes nothing.

The judge keeps an idea when its measured MAE change is clear of chance. A small true
improvement often is not, so it is thrown away. The smallest detectable improvement is the true
drop in MAE that the judge keeps 80% of the time. It depends on the two models, on how long
the validation period is, and on how many tries came before.

It is estimated from the practice period alone (docs/adr/0005): how much the two models' MAE
change varies there, scaled to the length of the validation period. tasks/town/scripts/
detect_sim.py checks the estimate against made-up towns, where the answer is known.
"""

import argparse
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "judge"))
import judge  # the judge's own bootstrap and confidence level, so the estimate is of that judge
import loop

NUMBERS = (1, 10, 20)  # the tries the printed table covers: the 1st, 10th and 20th
# Above this much carry-over between weeks the judge kept models that were no better more than 1.5
# times as often as its confidence level says, in most of detect_sim.py's cells (issue #75)
CARRY_OVER_LIMIT = 0.1
DETECTED = 0.80  # "reliably": the share of the time the judge keeps an improvement that large


def spread(old, new) -> float:
    """Measure how much chance moves two models' MAE change over a period as long as this one.

    It is the standard deviation of the MAE change over the judge's bootstrap resamples of the
    period's weeks.

    Parameters
    ----------
    old : np.ndarray
        The champion's absolute error on each day of the period, oldest day first.
    new : np.ndarray
        The other model's, on the same days.

    Returns
    -------
    float
        The standard deviation, in the task's unit.
    """
    return float(judge.resampled_mae_changes(old, new).std())


def smallest_detectable(practice_spread, practice_days, validation_days, number) -> float:
    """Estimate the smallest true improvement the judge keeps 80% of the time.

    Two things must fit into the improvement: the margin of error the judge asks for, and some
    room for a validation period that came out unlucky. Each is a number of standard
    deviations: 1.645 for a 95% confidence level, and 0.84 so that only 1 period in 5 is
    unluckier. Chance shrinks with the square root of the period's length.

    Example: a spread of 0.049 over 365 days of practice, and 365 days of validation. As the
    1st try the estimate is 0.049 x (1.645 + 0.842) = 0.122. As the 20th, at 99.75%, it is
    0.049 x (2.807 + 0.842) = 0.179.

    Parameters
    ----------
    practice_spread : float
        What spread() gives for the two models on the practice period.
    practice_days : int
        How many days that period has.
    validation_days : int
        How many days the validation period has.
    number : float
        The number the idea would be judged as: the try count plus one.

    Returns
    -------
    float
        The improvement, above zero, in the task's unit.
    """
    chance = practice_spread * (practice_days / validation_days) ** 0.5
    normal = NormalDist()
    return chance * (normal.inv_cdf(judge.bar(number)) + normal.inv_cdf(DETECTED))


def carry_over(old, new) -> float:
    """Measure how much one week's difference between two models says about the next week's.

    The judge treats the weeks as separate. When they are not, it is fooled by chance more often
    than its confidence level says.

    Parameters
    ----------
    old : np.ndarray
        The champion's absolute error on each day of the period, oldest day first.
    new : np.ndarray
        The other model's, on the same days.

    Returns
    -------
    float
        The correlation of each week's average difference with the next week's, from -1 to 1.
        Over 52 weeks it is rough: give or take about 0.3.
    """
    week = judge.weeks(len(old))
    averages = np.bincount(week, weights=new - old) / np.bincount(week)
    return float(np.corrcoef(averages[:-1], averages[1:])[0, 1])


def main() -> None:
    """Measure the two models on the task's practice period and print the estimates."""
    parser = argparse.ArgumentParser(
        description="Estimate the smallest improvement a task's judge can reliably detect."
    )
    parser.add_argument("champion", type=Path, help="a model file")
    parser.add_argument("other", type=Path, help="another, as different as the ideas to come")
    parser.add_argument("--task", metavar="TASK", help="the task's folder, such as tasks/tepco")
    asked = parser.parse_args()
    task = loop.Task(asked.task)  # stops here if no task was named, or it is no task
    for model in (asked.champion, asked.other):
        if not model.is_file():
            sys.exit(f"There is no model file at {model}.")
    target, unit = task.settings["target"], task.settings["unit"]
    as_of = loop.read_as_of(task)
    months = loop.periods(task, as_of)["practice"]  # never the validation or holdout period
    loop.build(["model-sandbox"])
    old, new = (
        judge.daily_misses(task.store, model, months, target, task.settings["reveal_lag"])
        for model in (asked.champion, asked.other)
    )
    if np.array_equal(old, new):
        sys.exit("The two models make the same errors every day, so there is nothing to estimate.")
    chance, mae, carried = spread(old, new), old.mean(), carry_over(old, new)
    print(f"Practice period {months[0]} to {months[-1]}, under the as-of date {as_of}. {unit}:")
    print(f"  MAE {mae:.3f} and {new.mean():.3f}, a change of {new.mean() - mae:+.3f}")
    print(f"  one week's difference and the next one's: correlation {carried:+.2f}")
    if carried > CARRY_OVER_LIMIT:
        print(
            f"  That is above {CARRY_OVER_LIMIT}. If it holds in other years, the judge keeps models that are"
            " no better\n  more often than its confidence level says, and the sizes below are too small."
        )
    print(f"Smallest improvement kept {DETECTED:.0%} of the time (% of the first model's MAE):")
    print(f"{'validation':<14}" + "".join(f"{f'try {number}':>18}" for number in NUMBERS))
    for length in sorted({12, 24, 36, task.settings["validation_months"]}):
        sizes = [
            smallest_detectable(chance, len(old), length * 365.25 / 12, number)
            for number in NUMBERS
        ]
        cells = "".join(f"{f'{size:.3f} ({size / mae:.1%})':>18}" for size in sizes)
        print(f"{f'{length} months':<14}{cells}")


if __name__ == "__main__":
    main()
