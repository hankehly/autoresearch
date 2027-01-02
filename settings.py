"""A task's settings: what it says about itself, in the file task.toml in its folder.

A folder is a task when it has this file (docs/adr/0004). The town's, tasks/town/task.toml:

    target = "load"           the column a model predicts. Every other column is an input
    unit = "MWh"              the target's unit, used in printed text only
    holdout_months = 6        how long each period is, in months: the judge counts the
    validation_months = 12    periods back from the as-of date with these. They are fixed
    practice_months = 12      once the task's ledger is started (need_same_lengths() in loop.py)
    reveal_lag = 1            how many days before a predicted day the newest day in a
                              model's history is. 1 is the day before: each day's answer is
                              known before the next day is predicted. 2 fits a prediction
                              that must be finished the day before, when that day's own
                              answer does not exist yet (daily_misses() in judge/judge.py)
    challenge_pct = 90        the win share over the practice period's bootstrap resamples,
                              in %, that a candidate needs to replace the challenger
                              (docs/adr/0005). Fixed however many turns run

Everything else is the same for every task, and not a setting: one row per day and one guess
per row, months as folders, the score (the MAE, mean absolute error) and the keep rule.

The loop, the judge and a task's scripts read the file through read(), and a missing or
misspelt setting stops each of them with one line. The practice script can't import this
file: it runs in the agent sandbox, where no code the judge runs may go (docs/adr/0003). So
each turn the loop writes the values it needs into the agent's workspace, as values only.
"""

import sys
import tomllib
from pathlib import Path

FILE = "task.toml"
# Every setting, and every one is needed.
NAMES = [
    "target",
    "unit",
    "holdout_months",
    "validation_months",
    "practice_months",
    "reveal_lag",
    "challenge_pct",
]
# The period lengths: the settings the judge counts the periods with.
LENGTHS = ["holdout_months", "validation_months", "practice_months"]


def folder(named) -> Path:
    """Find the folder of a task named on the command line.

    Parameters
    ----------
    named : str or Path or None
        The task's folder as it was named, for example tasks/town. It may sit anywhere,
        inside this repo or outside it. None if no task was named.

    Returns
    -------
    Path
        The folder, as a full path.

    Raises
    ------
    SystemExit
        If no task was named, there is no such folder, or the folder has no task.toml. There
        is no default task: every program that works on a task comes through here, so each
        stops with the same one line.
    """
    if named is None:
        sys.exit(
            "No task was named. Add --task and the task's folder, for example: --task tasks/town"
        )
    if not Path(named).is_dir():
        sys.exit(f"No task at {named}: there is no such folder.")
    if not (Path(named) / FILE).is_file():
        sys.exit(f"No task at {named}: the folder has no {FILE}, the task's settings.")
    return Path(named).resolve()


def read(named) -> dict:
    """Read a task's settings.

    Parameters
    ----------
    named : str or Path or None
        The task's folder as it was named on the command line, as folder() takes it.

    Returns
    -------
    dict
        Each setting by its name, as NAMES lists them: "target" and "unit" are text, the
        three lengths are whole numbers of months, "reveal_lag" is a whole number of days, and
        "challenge_pct" is a number of percent.

    Raises
    ------
    SystemExit
        If the folder is not a task (folder() says why), its task.toml is not TOML, or a
        setting is misspelt, missing, or holds the wrong kind of value. The line names the
        setting, so a typing mistake never produces a score.
    """
    folder(named)  # stops if it is not a task
    path = Path(named) / FILE  # as it was named, so each line below shows the path as typed
    try:
        found = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as error:
        sys.exit(f"{path} is not TOML: {error}")
    for name in found:  # a misspelt setting first: its right spelling is missing too
        if name not in NAMES:
            sys.exit(f"{path}: {name} is not a setting. The settings are {', '.join(NAMES)}.")
    for name in NAMES:
        if name not in found:
            sys.exit(f"{path} has no {name}. The settings are {', '.join(NAMES)}.")
    for name in ("target", "unit"):
        if not isinstance(found[name], str) or not found[name]:
            sys.exit(f"{path}: {name} must be text, not {found[name]!r}.")
    for name in LENGTHS:
        # type(), not isinstance(): TOML's true and false are bools, which Python counts as ints
        if type(found[name]) is not int or found[name] < 1:
            sys.exit(f"{path}: {name} must be a whole number of months, not {found[name]!r}.")
    if found["validation_months"] < 2:  # the judge cuts the period into 6 blocks of whole weeks
        sys.exit(f"{path}: validation_months must be at least 2, and 24 is the tested length.")
    if type(found["reveal_lag"]) is not int or found["reveal_lag"] < 1:
        sys.exit(
            f"{path}: reveal_lag must be a whole number of days, 1 or more, "
            f"not {found['reveal_lag']!r}."
        )
    pct = found["challenge_pct"]
    # a share of resamples: at 0 any candidate would pass, and above 100 none could
    if type(pct) not in (int, float) or not 0 < pct <= 100:
        sys.exit(
            f"{path}: challenge_pct must be a number of percent, above 0 and at most 100, not {pct!r}."
        )
    return found


def lengths(found) -> dict[str, int]:
    """Pick the three period lengths out of a task's settings.

    Parameters
    ----------
    found : dict
        A task's settings, as read() returns them.

    Returns
    -------
    dict[str, int]
        "holdout_months", "validation_months" and "practice_months", in that order: the
        judge's periods() takes them by these names.
    """
    return {name: found[name] for name in LENGTHS}
