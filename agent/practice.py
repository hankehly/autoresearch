"""Measures two models' MAE on the practice period, the newest months at /data.

It measures them the way the judge measures its own period: walk forward a month at a time,
then draw 10,000 bootstrap resamples of the period's weeks.

    python practice.py challenger.py model.py

It prints both MAEs, mean absolute errors (lower is better), and the second model's win
share: the share of the resamples in which its MAE is the lower one.
After your turn the loop measures the same three numbers itself, and those go in the ledger.

It reads four of the task's settings from settings.json beside it, which the loop writes
each turn: target, the column a model predicts; unit, the unit of the MAE;
practice_months, how many of the newest months at /data are the practice period; and
reveal_lag, how many days before a predicted day a model's history ends. Changing the file
changes only what this program prints: the loop measures with the task's own settings.

It is the crash check too: a model that fails on any day of the practice period stops this
program, which prints the model's own error.
"""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.options.mode.copy_on_write = (
    True  # as in the judge's sandbox: a model gets its history without a copy being made
)

RESHUFFLES = 10_000  # how many bootstrap resamples of the weeks we draw


def read_settings() -> dict:
    """Read the settings the loop wrote beside this program.

    Returns
    -------
    dict
        "target", "unit", "practice_months" and "reveal_lag".
    """
    return json.loads(Path(__file__).with_name("settings.json").read_text())


def read_data() -> pd.DataFrame:
    """Read every month folder at /data as one table.

    Returns
    -------
    pd.DataFrame
        One row per day, oldest first, numbered from 0.
    """
    files = sorted(Path("/data").glob("month=*/part.parquet"))  # one file per month, oldest first
    return pd.concat([pd.read_parquet(file) for file in files], ignore_index=True)


def daily_misses(model_file, data, target, practice_months, reveal_lag) -> np.ndarray:
    """Walk forward one month at a time, exactly like the judge.

    When predict() is asked for a day, the history it is handed ends reveal_lag days before
    that day: under a lag of 1 the day before, under a lag of 2 the day before that. It also
    gets every column of the day itself except its target. Before each month fit() gets the
    history that the month's first day gets. A model must know at least one day when the
    practice period's first day is predicted: the judge refuses a longer lag too.
    The history a model gets is rows of data, not a copy of them. If the model writes to it,
    pandas copies what it writes to, so data itself never changes.

    Parameters
    ----------
    model_file : str
        The model's file in this folder, such as challenger.py.
    data : pd.DataFrame
        Every day at /data, oldest first: what read_data() returns.
    target : str
        The column the model predicts.
    practice_months : int
        How many of the newest months are the practice period.
    reveal_lag : int
        How many days before a predicted day the model's history ends: 1 or more.

    Returns
    -------
    np.ndarray
        The model's absolute error on each day of the practice period, oldest first.

    Raises
    ------
    ValueError
        If a guess is not a number, which the judge counts as a crash.
    SystemExit
        If the lag holds back every day before the practice period, with the judge's line.
    """
    model = importlib.import_module(Path(model_file).stem)
    held_back = reveal_lag - 1  # the newest days before a predicted day that are not known yet
    # the first day of each practice month
    starts = pd.date_range(end=data.date.max(), periods=practice_months, freq="MS")
    before = int((data.date < starts[0]).sum())  # the days before the practice period
    if before <= held_back:  # no row would be known on the first day: the judge stops here too
        sys.exit(
            f"The reveal lag of {reveal_lag} days holds back every day the data has before "
            f"{starts[0]:%Y-%m}, {before} of them, so a model would have no history to learn from."
        )
    misses = []
    for start in starts:
        month = data[(data.date >= start) & (data.date < start + pd.offsets.MonthBegin(1))]
        # the rows known when the month's first day is predicted
        state = model.fit(data.iloc[: month.index[0] - held_back])
        for i, day in zip(month.index, month.to_dict("records"), strict=True):
            today = {column: value for column, value in day.items() if column != target}
            known = data.iloc[: i - held_back]  # the rows known when day i is predicted
            guess = float(model.predict(state, known, today))
            if not np.isfinite(guess):  # the judge counts this as a crash
                raise ValueError(
                    f"{model_file}: prediction for {day['date']:%Y-%m-%d} is not a number"
                )
            misses.append(abs(day[target] - guess))
    return np.array(misses)


def weeks(days) -> np.ndarray:
    """Number each day of the period by the 7-day block it falls in, as the judge does.

    A period has as many blocks as it has whole weeks, and the last block takes the days left
    over: any 12 months are 52 blocks, the last of 8 or 9 days.

    Parameters
    ----------
    days : int
        How many days the period has: at least 7.

    Returns
    -------
    np.ndarray
        One block number per day, oldest day first: 0 for the first 7 days, 1 for the next 7,
        and so on.
    """
    return np.minimum(np.arange(days) // 7, days // 7 - 1)


def re_deals(blocks) -> np.ndarray:
    """Draw bootstrap resamples of the period's blocks: the judge's own 10,000, from its seed.

    Parameters
    ----------
    blocks : int
        How many 7-day blocks the period has.

    Returns
    -------
    np.ndarray
        One resample in each row: as many blocks as the period has, drawn from its own, some
        twice and some not at all.
    """
    return np.random.default_rng(0).integers(0, blocks, size=(RESHUFFLES, blocks))


def win_share(old, new) -> float:
    """Draw 10,000 bootstrap resamples of the period's weeks and return the new model's win share.

    A resample draws as many weeks as the period has, some twice and some not at all. The new
    model wins a resample when its MAE over the days drawn is the lower one.
    Whole weeks move together because neighbouring days share weather.
    This is the judge's own bootstrap, with the judge's seed.
    """
    week, blocks = weeks(len(old)), len(old) // 7
    picks = re_deals(blocks)
    gaps = np.bincount(week, weights=new - old, minlength=blocks)
    days = np.bincount(week, minlength=blocks)
    return float((gaps[picks].sum(axis=1) / days[picks].sum(axis=1) < 0).mean())


if __name__ == "__main__":
    challenger_file, model_file = sys.argv[1], sys.argv[2]
    found = read_settings()
    target, unit = found["target"], found["unit"]
    practice_months, reveal_lag = found["practice_months"], found["reveal_lag"]
    data = read_data()
    old = daily_misses(challenger_file, data, target, practice_months, reveal_lag)
    new = daily_misses(model_file, data, target, practice_months, reveal_lag)
    print(
        f"challenger_mae: {old.mean():.3f}   MAE of {challenger_file} on the practice period, in {unit}"
    )
    print(f"model_mae:      {new.mean():.3f}   MAE of {model_file}")
    print(
        f"wins_pct:       {100 * win_share(old, new):.2f}   win share: % of {RESHUFFLES:,} bootstrap resamples of the practice period's weeks in which {model_file} has the lower MAE"
    )
