"""Let time pass: move months from the pretend future into the data store.

    uv run tasks/town/scripts/ingest.py --through 2026-06 --task tasks/town

Copies every month up to 2026-06 that the store does not have yet from the task's
data/future/ to its data/store/. It adds whole months only, never changes a month the store
already has, and touches nothing else. The task is the town, or a folder make_data.py has
filled the same way.

In a real project the job that builds the data (dbt) does this. This script exists only so
the project can let time pass.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# This file is tasks/town/scripts/ingest.py, so the repo root is three folders up.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
# imported after the path is set: settings.py and store.py live in the repo root, not here
import settings
import store


def as_month(text) -> str:
    """Read a month typed on the command line, so "2026-6" and "2026-06" mean the same.

    Parameters
    ----------
    text : str
        A month as typed.

    Returns
    -------
    str
        The month written like "2026-06".
    """
    return str(pd.Period(text, "M"))


def future(named) -> Path:
    """Where the town keeps its pretend future.

    Parameters
    ----------
    named : str or Path or None
        The task's folder as it was named on the command line, as store.of() takes it.

    Returns
    -------
    Path
        The folder data/future in it, beside the store and laid out the same way. Only this
        script reads it, and no other task has one.
    """
    return store.of(named).parent / "future"


def ingest(named, through) -> list[str]:
    """Copy the months that have arrived from the pretend future into the store.

    Parameters
    ----------
    named : str or Path or None
        The task's folder as it was named on the command line.
    through : str
        The newest month to copy, written like "2026-06".

    Returns
    -------
    list[str]
        The months added: those up to `through` that the store did not have.
    """
    store_folder, future_folder = store.of(named), future(named)
    have = store.months(store_folder)
    added = [
        month for month in store.months(future_folder) if month <= through and month not in have
    ]
    for month in added:
        store.write(store_folder, month, store.read(future_folder, [month]))
    return added


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Move months from the pretend future into the data store."
    )
    parser.add_argument(
        "--through", type=as_month, required=True, help="the newest month to add, like 2026-06"
    )
    parser.add_argument("--task", metavar="TASK", help="the task's folder: tasks/town")
    asked = parser.parse_args()
    # stops here if no task was named, it is no task, or a setting is missing or misspelt
    settings.read(asked.task)
    added = ingest(asked.task, asked.through)
    have = store.months(store.of(asked.task))
    print(
        f"Added {len(added)} months"
        + (f" ({added[0]} to {added[-1]})" if added else "")
        + ". "
        + (
            f"The store holds {have[0]} to {have[-1]}."
            if have
            else "The store is empty: run tasks/town/scripts/make_data.py on the task first."
        )
    )
