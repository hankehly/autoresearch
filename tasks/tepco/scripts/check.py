"""Check the TEPCO task by hand: its store, its champion's scores, and TEPCO's own forecast beside them.

    uv run tasks/tepco/scripts/check.py --task tasks/tepco

Run it after a change to the framework, to see that the framework still works on real data.
Docker must be running. It needs no login token and reads no data from the network: the
store is built first, by fetch.py. It builds the model sandbox's image, the only one it
uses, which downloads Python's packages the first time. After that it takes about 10
seconds, uses no network and writes nothing.

It does three things:

    1. checks the store: every month from its first to its last is there, each month
       folder holds one row for each of its days, and no cell is empty but the humidity,
       sun, cloud and rain of the days before their forecasts start
    2. measures the MAE of the champion, the task's agent/model.py, on the practice period
       under the task's as-of date. The judge does the measuring, in the model sandbox, as
       it does for a turn. Until an idea is kept, the champion is the baseline
    3. prints, beside it, the MAE of TEPCO's own forecast of the peak on the same days

TEPCO's forecast is the task's reference: what a professional forecast achieves. It is read
here from data/reference/, beside the store and outside it, so no sandbox is ever shown it
and no model can use it. It is each forecast's last revision, made on the day it describes,
so it may hold up to a day more information than a model has. A model at or near its level
is doing very well (tasks/tepco/README.md).

Only the practice period is scored here. On a real task's data, only judging an idea may
score the validation period (docs/adr/0005), and the holdout period is scored once, at the
end, by `loop.py holdout`.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# This file is tasks/tepco/scripts/check.py, so the repo root is three folders up.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
# imported after the path is set: loop.py and store.py live in the repo root, not here
import fetch
import loop
import store


def check_store(folder) -> pd.DataFrame:
    """Check that a store holds one row for every day, from its first month to its last.

    The judge walks a month folder's rows in the order they are stored and scores each as
    one day of that month. So each month folder must hold its own days, once each, in order.
    Every month must have the same columns as the newest one, which store.need() checks:
    otherwise the days of a month without a column would have that cell empty.

    Parameters
    ----------
    folder : Path
        The store. It holds at least one month: store.need() stops on an empty one.

    Returns
    -------
    pd.DataFrame
        Every day the store holds, oldest first.

    Raises
    ------
    ValueError
        If a month between the first and the last is not there, a month folder does not
        hold exactly its own days in order, a month does not have the newest month's columns,
        or a cell is empty that should not be: only the columns in fetch.WEATHER may be, and
        only before fetch.WEATHER_FROM. Its text is one line that names the month or the day.
    """
    stored = store.months(folder)
    for month in pd.period_range(stored[0], stored[-1], freq="M"):
        if str(month) not in stored:
            raise ValueError(f"the store holds {stored[0]} to {stored[-1]} but no month {month}")
    columns = list(store.read(folder, [stored[-1]]).columns)
    months = []
    for month in stored:
        days = store.read(folder, [month])
        missing = [column for column in columns if column not in days.columns]
        if missing:
            raise ValueError(f"month={month} has no {missing[0]} column")
        extra = [column for column in days.columns if column not in columns]
        if extra:
            raise ValueError(
                f"month={month} has a {extra[0]} column, which month={stored[-1]} has not"
            )
        rows = days["date"].value_counts()  # how many rows each day has
        for day in fetch.days_of(month):
            count = rows.get(day, 0)
            if count == 0:
                raise ValueError(f"month={month} has no row for {day:%Y-%m-%d}")
            if count > 1:
                raise ValueError(f"month={month} has {count} rows for {day:%Y-%m-%d}, not 1")
        others = days["date"][~days["date"].isin(fetch.days_of(month))]
        if len(others):
            raise ValueError(
                f"month={month} has a row for {others.iloc[0]:%Y-%m-%d}, a day of another month"
            )
        if not days["date"].is_monotonic_increasing:
            raise ValueError(f"month={month}: its rows are not in the order of their days")
        for column in days.columns:
            # the archive of forecasts has no humidity, sun, cloud or rain for the oldest days
            may_be_empty = (column in fetch.WEATHER) & (days["date"] < fetch.WEATHER_FROM)
            without = days["date"][days[column].isna() & ~may_be_empty]
            if len(without):
                raise ValueError(f"{without.iloc[0]:%Y-%m-%d} has no {column}")
        months.append(days)
    return pd.concat(months, ignore_index=True)


def reference_miss(named, months, target) -> float | None:
    """Work out how far TEPCO's own forecast was from the actual peak, on average, over some months.

    Parameters
    ----------
    named : str or Path
        The task's folder as it was named on the command line, as store.of() takes it.
    months : list[str]
        The months, each written like "2022-04": one of the task's periods.
    target : str
        The name of the store's column that holds the actual peak, from the task's settings.

    Returns
    -------
    float or None
        The MAE in GW over every day of those months: the MAE a model would get if its
        guess were TEPCO's forecast. None if the forecast does not cover them all: it
        exists from 2022-04 only.

    Raises
    ------
    ValueError
        If a month's forecasts are not for the days the store holds for it, or a forecast
        is empty.
    """
    folder = fetch.reference(named)  # beside the store, never in it
    if not set(months) <= set(store.months(folder)):
        return None
    forecast, actual = store.read(folder, months), store.read(store.of(named), months)
    if list(forecast["date"]) != list(actual["date"]):
        raise ValueError(f"{folder} does not hold the store's days of {months[0]} to {months[-1]}")
    without = forecast["date"][forecast["tepco_forecast"].isna()]
    if len(without):  # mean() would pass over the day, and score fewer days than the champion
        raise ValueError(f"{folder} has no forecast for {without.iloc[0]:%Y-%m-%d}")
    return float((actual[target] - forecast["tepco_forecast"]).abs().mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check the TEPCO task: its store, its champion's scores and TEPCO's forecast."
    )
    parser.add_argument("--task", metavar="TASK", help="the task's folder: tasks/tepco")
    asked = parser.parse_args()
    task = loop.Task(asked.task)  # stops here if no task was named, or it is no task
    target, unit = task.settings["target"], task.settings["unit"]

    # 1. the store
    store.need(task.store, target)
    try:
        days = check_store(task.store)
    except ValueError as error:
        sys.exit(f"The store at {task.store} is not whole: {error}.")
    print(
        f"The store holds {len(days):,} days, {days['date'].iloc[0]:%Y-%m-%d} to "
        f"{days['date'].iloc[-1]:%Y-%m-%d}: one row for every day, and no empty cell "
        f"but the other weather before {fetch.WEATHER_FROM:%Y-%m-%d}.",
        flush=True,
    )

    # 2. the champion, scored by the judge in the model sandbox
    as_of = loop.read_as_of(task)
    found = loop.periods(task, as_of)
    loop.build(["model-sandbox"])  # the one image a score needs
    champion_mae = loop.practice_mae(task, task.champion, as_of, loop.judge)

    # 3. TEPCO's forecast, on the same days
    months = found["practice"]
    try:
        reference = reference_miss(task.named, months, target)
    except ValueError as error:
        sys.exit(f"TEPCO's forecast cannot be scored: {error}.")
    print(f"As-of date {as_of}. MAE in {unit}, lower is better:")
    print(f"{'period':<12}{'months':<20}{'days':>5}{'champion':>10}{'TEPCO forecast':>16}")
    days_in = days["date"].dt.strftime("%Y-%m").isin(months).sum()
    print(
        f"{'practice':<12}{months[0] + ' to ' + months[-1]:<20}{days_in:>5}"
        f"{champion_mae:>10.3f}{'-' if reference is None else format(reference, '.3f'):>16}"
    )
    print(
        "The champion is the task's agent/model.py: the baseline until an idea is kept. "
        "TEPCO's forecast is the reference, read from beside the store and never an input. "
        "A - means it does not cover every day of the period."
    )
