"""The data store: one folder per month, laid out the way Spark writes it.

    tasks/town/data/store/month=2023-01/part.parquet     columns: date, temp_forecast, load

Each task has a store of its own, in its folder: of() says where. Every function here is
handed the store's folder, so none of them works on a task it was not told about.

The loop, the judge and a task's scripts read and write a store through these functions and
nothing else, so pointing the project at a real store later changes this file, plus the
two programs that run inside a sandbox and so can't import it: each reads the month
folders at /data itself (docker/model-sandbox/runner.py, agent/practice.py).
A sandbox sees the month folders that mounts() gives it, read-only at /data, and no other month.

A task's data/ is not in git. For the town,
`uv run tasks/town/scripts/make_data.py --task tasks/town` builds it.
"""

import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

import settings


def of(named) -> Path:
    """Where a task keeps its data store.

    Parameters
    ----------
    named : str or Path or None
        The task's folder as it was named on the command line, for example tasks/town.
        None if no task was named.

    Returns
    -------
    Path
        The folder data/store in it, as a full path: the months that have arrived, which
        are all the data the research can use. Docker needs the full path to mount a month.

    Raises
    ------
    SystemExit
        If no task was named, there is no such folder, or it has no settings file: it is
        not a task (settings.folder() says which, in one line).
    """
    return settings.folder(named) / "data" / "store"


def months(folder) -> list[str]:
    """List the months a folder holds.

    Parameters
    ----------
    folder : Path
        A store: of() gives a task's. The town's pretend future is laid out the same way.

    Returns
    -------
    list[str]
        The months, oldest first, written like "2023-01". A month folder counts only once
        its file is finished, so a write that failed halfway leaves no month behind.
    """
    return sorted(
        path.parent.name.removeprefix("month=") for path in folder.glob("month=*/part.parquet")
    )


def read(folder, months) -> pd.DataFrame:
    """Read months as one table.

    Parameters
    ----------
    folder : Path
        The store to read them from.
    months : list[str]
        The months to read, written like "2023-01".

    Returns
    -------
    pd.DataFrame
        One row per day, in the order the months were given.

    Raises
    ------
    FileNotFoundError
        If the folder doesn't hold one of the months.
    """
    # pyarrow is handed each file's path and opens the file itself. pd.read_parquet() would open
    # it first and hand pyarrow a Python file, and on Linux a program that ends straight after
    # such a read is now and then stopped on its way out, with "terminate called without an
    # active exception" and a failed exit code: about 1 time in 100 for the judge's `bar`.
    tables = [pq.read_table(folder / f"month={month}" / "part.parquet") for month in months]
    return pd.concat([table.to_pandas() for table in tables], ignore_index=True)


def write(folder, month, days) -> None:
    """Write one month's days as a month folder, replacing the folder's file if it exists.

    The month appears whole or not at all: the days are written to a second file, which
    takes the real file's name only once it is finished. If the write fails, the month is
    as it was before: absent, or holding its old days.

    Parameters
    ----------
    folder : Path
        The store to write it to.
    month : str
        The month, written like "2023-01".
    days : pd.DataFrame
        The month's days, one row per day.
    """
    path = folder / f"month={month}" / "part.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    # The name starts with "_" because whoever reads a whole folder (Spark, or pandas with
    # pd.read_parquet("/data")) skips such files. One left behind by a failed write is ignored.
    unfinished = path.with_name("_part.parquet.unfinished")
    days.to_parquet(unfinished, index=False)
    unfinished.replace(path)  # one step, so no reader ever sees half a file


def mounts(folder, months) -> list[str]:
    """The `docker run` arguments that show a sandbox these months of a store.

    Parameters
    ----------
    folder : Path
        The store, as a full path.
    months : list[str]
        The months the sandbox may see. Each must be in the store.

    Returns
    -------
    list[str]
        One read-only mount per month folder, at /data/month=<month>. The sandbox sees no
        other month, because no other month folder is mounted.
    """
    arguments = []
    for month in months:
        arguments += [
            "--mount",
            f"type=bind,source={folder / f'month={month}'},target=/data/month={month},readonly",
        ]
    return arguments


def need(folder, target) -> None:
    """Stop with one line if a store has no months yet, or no column for the target.

    Parameters
    ----------
    folder : Path
        The store.
    target : str
        The column a model predicts, as the task's settings name it.

    Raises
    ------
    SystemExit
        If the store is missing or empty (the line says how the town's is built), or its
        newest month has no column of that name (the line lists the columns it has).
    """
    stored = months(folder)
    if not stored:
        sys.exit(
            f"No data store at {folder}. Build the task's data first "
            "(the town's: uv run tasks/town/scripts/make_data.py --task tasks/town)."
        )
    columns = list(read(folder, stored[-1:]).columns)
    if target not in columns:
        sys.exit(
            f"The data store at {folder} has no column {target!r}, the target the task's "
            f"settings name. Its columns are {', '.join(columns)}."
        )
