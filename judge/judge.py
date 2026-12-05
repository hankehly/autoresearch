"""The frozen judge. The loop calls it; the agent never sees this folder.

The agent's model.py never runs in here, next to the answers. It runs in the model sandbox:
a locked container (docker/model-sandbox) with no internet, and no files from your Mac except
model.py and the month folders before the first scored month, read-only. The judge sends it
messages, one line of JSON at a time, and reveals each day's actual load only after the
model has sent back its guess for that day.

    uv run judge/judge.py score val     model.py --as-of MONTH --task TASK           # the validation period: what the agent is graded on
    uv run judge/judge.py score holdout model.py --as-of MONTH --task TASK           # the holdout period: scored once, at the end
    uv run judge/judge.py compare champion.py candidate.py 12 --as-of MONTH --task TASK  # keep or throw away the idea judged as number 12 (validation only)
    uv run judge/judge.py practice champion.py candidate.py --as-of MONTH --task TASK    # the same comparison on the practice period, with no bar
    uv run judge/judge.py periods --as-of MONTH --task TASK                          # the months of each period
    uv run judge/judge.py bar 12 --task TASK                                         # the share of reshuffles the idea judged as number 12 must win

TASK is the task's folder, for example tasks/town. Every command needs it: there is no
default task. The judge looks up one thing in it, the data store (data/store). The models it
scores are handed to it as paths, and it never reads the task's record.

MONTH is the as-of date, the last month the research may use, written as year-month. The
judge is told it with every question and never looks it up: the task's state/as_of.txt
belongs to the loop, which reads it and passes it on. So the judge can be asked about any
date the data store reaches, and `loop.py advance` measures the champion under a new date
before it writes that date anywhere.

An idea's number is the try count plus one. The loop works out the try count from the ledger
(try_count() in ledger.py), and a try counts for less as the months it was judged on leave
the validation period. So the number need not be whole: `bar 8.33` is the bar after 8 tries and a
one-month advance.

No period is written down as dates. periods() counts the holdout, validation and practice
periods back from the as-of date, and they stay put until `loop.py advance` moves it.

The practice period is the agent's own: it has those months of the data store and scores
itself there with agent/practice.py. The loop asks the judge for the same numbers, so the
ledger records a measurement the agent can't touch.

The data comes from the task's data store (store.py). For the town,
`uv run tasks/town/scripts/make_data.py --task tasks/town` builds it.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import store  # imported after the path is set: store.py lives in the repo root, not here

# How long each period is, in months. periods() counts them back from the as-of date.
HOLDOUT_MONTHS = 6  # the newest months: scored once, at the end
VALIDATION_MONTHS = 12  # the months before those: they decide what's kept
PRACTICE_MONTHS = 12  # the months before those: the agent's own, it has these answers
# Every earlier month in the store is the training period.

# A scored period in 7-day blocks. Any 12 months are 365 or 366 days, which is 51 blocks of
# 7 days and a last block of 8 or 9. Change it together with VALIDATION_MONTHS and PRACTICE_MONTHS.
WEEKS = 52
RESHUFFLES = 10_000  # how many times we re-deal the weeks
# The re-deals themselves, one in each row: the 52 weeks it draws, some twice and some not at
# all. They are drawn once, from a fixed seed, so every comparison meets the same re-deals.
PICKS = np.random.default_rng(0).integers(0, WEEKS, size=(RESHUFFLES, WEEKS))

# TODO: Where does this threshold come from? Was it used by a related project?
FALSE_POSITIVE_BUDGET = 0.05  # an idea must win at least 1 - 5% / (try count + 1) of the re-deals


CRASHED = "model.py crashed or ran out of time (its error, if any, is printed above)"


def periods(as_of, stored) -> dict[str, list[str]]:
    """Work out the four periods by counting back from an as-of date.

    It reads no file: the same two values always give the same periods.

    Parameters
    ----------
    as_of : str
        The as-of date: a month, written as year-month.
    stored : list[str]
        The months in the data store, oldest first, each written as year-month.

    Returns
    -------
    dict[str, list[str]]
        The months of "training", "practice", "val" and "holdout", oldest first, each
        written as year-month. The holdout period ends at the as-of date, the validation
        period ends where the holdout period starts, the practice period ends where the
        validation period starts, and the training period is every earlier month in the store.

    Raises
    ------
    ValueError
        If the store does not reach the as-of date, or has no month before the practice
        period. Its text is one line saying which.
    """
    as_of = pd.Period(as_of, "M")
    found, last = {}, as_of
    for name, length in [
        ("holdout", HOLDOUT_MONTHS),
        ("val", VALIDATION_MONTHS),
        ("practice", PRACTICE_MONTHS),
    ]:
        found[name] = [str(month) for month in pd.period_range(end=last, periods=length, freq="M")]
        last -= length  # the next period back ends just before this one starts
    found["training"] = [month for month in stored if month < found["practice"][0]]
    if stored[-1] < str(as_of):
        raise ValueError(f"The data store ends at {stored[-1]}, before the as-of date, {as_of}.")
    if not found["training"]:
        raise ValueError(
            f"The data store has no month before the practice period, {found['practice'][0]} to "
            f"{found['practice'][-1]}, so a model would have nothing to learn from. The as-of date is {as_of}."
        )
    # oldest period first
    return {name: found[name] for name in ("training", "practice", "val", "holdout")}


def open_model_sandbox(store_folder, model_path, first_scored) -> subprocess.Popen:
    """Start a model sandbox, ready to be scored from one month on.

    Parameters
    ----------
    store_folder : Path
        The task's data store.
    model_path : str or Path
        The model.py to run.
    first_scored : str
        The first month to be scored, written as year-month. The sandbox gets the month
        folders before it, and the runner loads them as the model's history when it starts.
        No later month is in the sandbox.

    Returns
    -------
    subprocess.Popen
        The running sandbox. The judge talks to it through stdin and stdout.
    """
    # fmt: off
    # (the formatter leaves this list alone: each line is one setting, with its reason beside it)
    command = [
        "docker", "run", "--rm", "-i", "--pull", "never",
        "--network", "none",                                         # no internet
        "--read-only", "--tmpfs", "/tmp",                            # can't change any file; /tmp vanishes afterwards
        "--user", "65534:65534",                                     # runs as "nobody", not as you
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",  # can't give itself extra powers
        "--cpus", "2", "--pids-limit", "64",                         # can't hog your Mac's processors (no memory cap: real data is big)
        "-v", f"{Path(model_path).resolve()}:/sandbox/model.py:ro",  # its one file of code, read-only
        *store.mounts(store_folder, [month for month in store.months(store_folder) if month < first_scored]),  # its history, read-only at /data
        "autoresearch-model-sandbox",
    ]
    # fmt: on
    return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def send(sandbox, message) -> None:
    """Send the sandbox a message; don't wait for a reply."""
    try:
        sandbox.stdin.write(json.dumps(message) + "\n")
        sandbox.stdin.flush()
    except BrokenPipeError:  # the sandbox has already closed
        raise RuntimeError(CRASHED) from None


def request(sandbox, message) -> dict:
    """Send the sandbox a message and return its reply."""
    send(sandbox, message)
    reply = sandbox.stdout.readline()
    if not reply:  # the sandbox closed without replying
        raise RuntimeError(CRASHED)
    return json.loads(reply)


def as_rows(days) -> list[dict]:
    """Days as plain rows that a message can carry: date, temp_forecast, load and any other column."""
    return days.assign(date=days.date.dt.strftime("%Y-%m-%d")).to_dict("records")


def daily_misses(store_folder, model_path, months) -> np.ndarray:
    """Score a model on the months it is given, walking forward one month at a time, like real life.

    fit() learns from every day before the month. predict() sees every day before today,
    plus every column of today except its load. Each day's load is revealed only after the
    model has guessed it.
    The sandbox starts with the months before the first scored one already in it, so the
    judge reads only the scored months, one at a time.

    Parameters
    ----------
    store_folder : Path
        The task's data store.
    model_path : str or Path
        The model.py to score.
    months : list[str]
        The months to score, oldest first, each written as year-month: one of the periods
        that periods() found. This function knows nothing of periods or the as-of date.

    Returns
    -------
    np.ndarray
        The model's miss on each day of those months, in MWh, oldest day first.
    """
    sandbox = open_model_sandbox(store_folder, model_path, months[0])
    misses = []
    for month in months:
        request(sandbox, {"op": "fit"})
        for day in as_rows(store.read(store_folder, [month])):
            today = {column: value for column, value in day.items() if column != "load"}
            guess = float(request(sandbox, {"op": "predict", "today": today})["guess"])
            if not np.isfinite(guess):
                raise ValueError(f"prediction for {day['date']} is not a number")
            misses.append(abs(day["load"] - guess))
            send(sandbox, {"op": "reveal", "days": [day]})  # only now is today the past
    assert sandbox.stdin is not None  # open_model_sandbox() opens it as a pipe
    sandbox.stdin.close()  # no more messages: the runner finishes and Docker removes the container
    sandbox.wait()
    return np.array(misses)


def win_share(old, new) -> float:
    """Re-deal the period's 52 weeks 10,000 times and return the share the new model wins.

    A re-deal draws 52 weeks, some twice and some not at all. The new model wins a re-deal
    when its average miss is the lower one.
    Whole weeks move together because neighbouring days share weather.
    agent/practice.py carries a copy of this function and of PICKS. Change them together.
    The town's simulation (tasks/town/scripts/loop_sim.py) calls this function itself.
    """
    week = np.minimum(np.arange(len(old)) // 7, WEEKS - 1)
    gaps = np.bincount(week, weights=new - old, minlength=WEEKS)
    days = np.bincount(week, minlength=WEEKS)
    return float((gaps[PICKS].sum(axis=1) / days[PICKS].sum(axis=1) < 0).mean())


def bar(number) -> float:
    """Work out the share of re-deals an idea must win to be kept: 1 - 5% / number.

    That is 95% for the 1st idea judged, 99.5% for the 10th and 99.95% for the 100th. Over
    a batch of 300 ideas, it keeps the expected number of false positives under one.

    Parameters
    ----------
    number : float
        The number the idea is judged as: the try count plus one. It is not a whole number
        once an advance has made old tries count for less: 8.33 after 8 tries and a
        one-month advance.

    Returns
    -------
    float
        The share, from 0.95 up to almost 1. For the number 8.33 it is 0.994.
    """
    return 1 - FALSE_POSITIVE_BUDGET / number


def compare(store_folder, champion_path, candidate_path, number, months) -> dict:
    """Give the verdict on the validation period.

    An idea is kept only if its average miss is the lower one in at least bar(number) of the
    re-deals.

    Parameters
    ----------
    store_folder : Path
        The task's data store.
    champion_path : str or Path
        The champion's model.py.
    candidate_path : str or Path
        The idea's model.py.
    number : float
        The number the idea is judged as: the try count plus one (see bar()).
    months : list[str]
        The months of the validation period, oldest first.

    Returns
    -------
    dict
        "champion_mae" and "candidate_mae", the two average misses in MWh. "win_pct", the
        share of re-deals the idea won, and "bar_pct", the share it needed, both in %.
        "keep", the verdict.
    """
    old = daily_misses(store_folder, champion_path, months)
    new = daily_misses(store_folder, candidate_path, months)
    share = win_share(old, new)
    return {
        "champion_mae": round(float(old.mean()), 3),
        "candidate_mae": round(float(new.mean()), 3),
        "win_pct": round(100 * share, 2),
        "bar_pct": round(100 * bar(number), 2),
        "keep": share >= bar(number),
    }


def practice(store_folder, champion_path, candidate_path, months) -> dict:
    """The same comparison on the practice period, with no bar and no verdict.

    The loop logs these numbers, so the ledger never depends on the ones the agent reports.

    Parameters
    ----------
    store_folder : Path
        The task's data store.
    champion_path : str or Path
        The champion's model.py.
    candidate_path : str or Path
        The idea's model.py.
    months : list[str]
        The months of the practice period, oldest first.

    Returns
    -------
    dict
        "champion_mae" and "candidate_mae", the two average misses in MWh, and "win_pct",
        the share of re-deals the idea won, in %.
    """
    old = daily_misses(store_folder, champion_path, months)
    new = daily_misses(store_folder, candidate_path, months)
    return {
        "champion_mae": round(float(old.mean()), 3),
        "candidate_mae": round(float(new.mean()), 3),
        "win_pct": round(100 * win_share(old, new), 2),
    }


def arguments() -> argparse.Namespace:
    """Read the command line: one of the six commands at the top of this file.

    Returns
    -------
    argparse.Namespace
        "command", and what that command takes: "period" and "path" for score, "champion",
        "candidate" and "number" for compare, "champion" and "candidate" for practice,
        "number" for bar. "as_of" for every command but bar. "task" for every command: None
        if it was left out, which store.of() stops on with one line.

    Raises
    ------
    SystemExit
        If the command line is not one of those: for example, a score with no --as-of.
    """
    parser = argparse.ArgumentParser(description="The frozen judge.")
    commands = parser.add_subparsers(dest="command", required=True)
    # every command works on one task
    tasked = argparse.ArgumentParser(add_help=False)
    tasked.add_argument("--task", metavar="TASK", help="the task's folder, for example tasks/town")
    # every command but bar needs the as-of date, and the judge never looks it up itself
    dated = argparse.ArgumentParser(add_help=False, parents=[tasked])
    dated.add_argument(
        "--as-of", required=True, metavar="MONTH", help="the as-of date, written as year-month"
    )
    score = commands.add_parser("score", parents=[dated], help="score a model on one period")
    score.add_argument("period", help="practice, val or holdout")
    score.add_argument("path", help="the model.py to score")
    compare_ = commands.add_parser(
        "compare", parents=[dated], help="keep or throw away an idea, on the validation period"
    )
    practice_ = commands.add_parser(
        "practice", parents=[dated], help="the same comparison on the practice period, with no bar"
    )
    for command in (compare_, practice_):
        command.add_argument("champion", help="the champion's model.py")
        command.add_argument("candidate", help="the idea's model.py")
    compare_.add_argument("number", type=float, help="the try count plus one")
    commands.add_parser("periods", parents=[dated], help="print the months of each period")
    bar_ = commands.add_parser(
        "bar", parents=[tasked], help="print the share of reshuffles an idea must win"
    )
    bar_.add_argument("number", type=float, help="the try count plus one")
    return parser.parse_args()


if __name__ == "__main__":
    asked = arguments()
    # the task's data store: the one part of a task the judge looks up itself
    store_folder = store.of(asked.task)
    store.need(store_folder)
    if asked.command == "bar":  # the one command that needs no period
        print(json.dumps({"bar_pct": round(100 * bar(asked.number), 2)}))
        sys.exit()
    try:  # the periods are worked out once, here, and each command is handed the months it scores
        found = periods(asked.as_of, store.months(store_folder))
    except ValueError as stop:
        sys.exit(str(stop))  # one line, as store.need() gives
    if asked.command == "score":
        mae = round(float(daily_misses(store_folder, asked.path, found[asked.period]).mean()), 3)
        print(json.dumps({"period": asked.period, "mae": mae}))
    elif asked.command == "compare":
        judged = compare(store_folder, asked.champion, asked.candidate, asked.number, found["val"])
        print(json.dumps(judged))
    elif asked.command == "practice":
        print(
            json.dumps(practice(store_folder, asked.champion, asked.candidate, found["practice"]))
        )
    elif asked.command == "periods":
        print(json.dumps({"as_of": asked.as_of, **found}))
