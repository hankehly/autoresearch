"""Scores two models on the practice period, the newest months at /data.

It scores them the way the judge scores its own period: walk forward a month at a time, then
reshuffle the period's weeks 10,000 times.

    python practice.py champion.py model.py

It prints both average misses (lower is better) and how often the second model wins.
After your turn the loop measures the same three numbers itself, and those go in the ledger.

It reads three of the task's settings from settings.json beside it, which the loop writes
each turn: target, the column a model predicts; unit, the unit of its scores; and
practice_months, how many of the newest months at /data are the practice period. Changing
the file changes only what this program prints: the loop measures with the task's own settings.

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

RESHUFFLES = 10_000  # how many times we re-deal the weeks


def read_settings() -> dict:
    """Read the settings the loop wrote beside this program.

    Returns
    -------
    dict
        "target", "unit" and "practice_months".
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


def daily_misses(model_file, data, target, practice_months) -> np.ndarray:
    """Walk forward one month at a time, exactly like the judge.

    fit() learns from every day before the month. predict() sees every day before today,
    plus every column of today except its target.
    The history a model gets is the rows of data before today, not a copy of them. If the
    model writes to it, pandas copies what it writes to, so data itself never changes.

    Parameters
    ----------
    model_file : str
        The model's file in this folder, such as champion.py.
    data : pd.DataFrame
        Every day at /data, oldest first: what read_data() returns.
    target : str
        The column the model predicts.
    practice_months : int
        How many of the newest months are the practice period.

    Returns
    -------
    np.ndarray
        The model's miss on each day of the practice period, oldest first.

    Raises
    ------
    ValueError
        If a guess is not a number, which the judge counts as a crash.
    """
    model = importlib.import_module(Path(model_file).stem)
    misses = []
    for start in pd.date_range(
        end=data.date.max(), periods=practice_months, freq="MS"
    ):  # the first day of each practice month
        month = data[(data.date >= start) & (data.date < start + pd.offsets.MonthBegin(1))]
        state = model.fit(data.iloc[: month.index[0]])  # every row before the month
        for i, day in zip(month.index, month.to_dict("records"), strict=True):
            today = {column: value for column, value in day.items() if column != target}
            guess = float(model.predict(state, data.iloc[:i], today))  # every row before today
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
    """Draw the re-deals of the period's blocks: the judge's own 10,000, from its seed.

    Parameters
    ----------
    blocks : int
        How many 7-day blocks the period has.

    Returns
    -------
    np.ndarray
        One re-deal in each row: as many blocks as the period has, drawn from its own, some
        twice and some not at all.
    """
    return np.random.default_rng(0).integers(0, blocks, size=(RESHUFFLES, blocks))


def win_share(old, new) -> float:
    """Re-deal the period's weeks 10,000 times and return the share the new model wins.

    A re-deal draws as many weeks as the period has, some twice and some not at all. The new
    model wins a re-deal when its average miss is the lower one.
    Whole weeks move together because neighbouring days share weather.
    This is the judge's own reshuffle, with the judge's seed.
    """
    week, blocks = weeks(len(old)), len(old) // 7
    picks = re_deals(blocks)
    gaps = np.bincount(week, weights=new - old, minlength=blocks)
    days = np.bincount(week, minlength=blocks)
    return float((gaps[picks].sum(axis=1) / days[picks].sum(axis=1) < 0).mean())


if __name__ == "__main__":
    champion_file, model_file = sys.argv[1], sys.argv[2]
    found = read_settings()
    target, unit, practice_months = found["target"], found["unit"], found["practice_months"]
    data = read_data()
    old = daily_misses(champion_file, data, target, practice_months)
    new = daily_misses(model_file, data, target, practice_months)
    print(
        f"champion_mae: {old.mean():.3f}   average miss of {champion_file} on the practice period, in {unit}"
    )
    print(f"model_mae:    {new.mean():.3f}   average miss of {model_file}")
    print(
        f"wins_pct:     {100 * win_share(old, new):.2f}   % of {RESHUFFLES:,} reshuffles of the practice period's weeks that {model_file} wins"
    )
