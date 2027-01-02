"""The frozen judge. The loop calls it; the agent never sees this folder.

The agent's model.py never runs in here, next to the answers. It runs in the model sandbox:
a locked container (docker/model-sandbox) with no internet, and no files from your Mac except
model.py and the month folders before the first scored month, read-only. The judge sends it
messages, one line of JSON at a time, and reveals each day's answer (its target: the column
the model predicts, the town's load) only after the model has sent back its guess for that day.
A task whose answers are known later says so with its reveal lag. The judge then holds each
day back for longer, and keeps the newest months before the scored one out of the sandbox
too (daily_misses() below). A day a model may not know yet is never in its sandbox.

    uv run judge/judge.py score val     model.py --as-of MONTH --task TASK           # the validation period: what the agent is graded on
    uv run judge/judge.py score holdout model.py --as-of MONTH --task TASK           # the holdout period: scored once, at the end
    uv run judge/judge.py compare champion.py candidate.py 12 --as-of MONTH --task TASK  # keep or throw away the idea judged as number 12 (validation only)
    uv run judge/judge.py practice champion.py candidate.py --as-of MONTH --task TASK    # the same comparison on the practice period, with no confidence level
    uv run judge/judge.py periods --as-of MONTH --task TASK                          # the months of each period
    uv run judge/judge.py ready --as-of MONTH --task TASK                            # whether a comparison could run now: it scores nothing
    uv run judge/judge.py bar 12 --task TASK                                         # the confidence level the idea judged as number 12 must reach

TASK is the task's folder, for example tasks/town. Every command needs it: there is no
default task. The judge looks up two things in it: its settings (task.toml, read by
settings.py), which name the target column and give the lengths of the periods and the
reveal lag, and its data store (data/store). The models it scores are handed to it as paths,
and it never reads the task's record.

MONTH is the as-of date, the last month the research may use, written as year-month. The
judge is told it with every question and never looks it up: the task's state/as_of.txt
belongs to the loop, which reads it and passes it on. So the judge can be asked about any
date the data store reaches, and `loop.py advance` measures the champion under a new date
before it writes that date anywhere.

An idea's number is the try count plus one. The loop works out the try count from the ledger
(try_count() in ledger.py), and a try counts for less as the months it was judged on leave
the validation period. So the number need not be whole: `bar 8.33` is the confidence level after
8 tries and a one-month advance.

No period is written down as dates. periods() counts the holdout, validation and practice
periods back from the as-of date, with the lengths in the task's settings, and they stay put
until `loop.py advance` moves it.

The practice period is the agent's own: it has those months of the data store and scores
itself there with agent/practice.py. The loop asks the judge for the same numbers, so the
ledger records a measurement the agent can't touch.

The data comes from the task's data store (store.py). For the town,
`uv run tasks/town/scripts/make_data.py --task tasks/town` builds it.
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import stdtrit  # Student's t value at a confidence level

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# imported after the path is set: settings.py and store.py live in the repo root, not here
import settings
import store

RESHUFFLES = 10_000  # how many bootstrap resamples of the practice period's weeks we draw
BLOCKS = 6  # how many blocks of weeks the verdict cuts the validation period into (docs/adr/0006)

# TODO: Where does this threshold come from? Was it used by a related project?
FALSE_POSITIVE_BUDGET = 0.05  # confidence level: 1 - 5% / (try count + 1)


SANDBOX_IMAGE = "autoresearch-model-sandbox"  # the model sandbox's image, built by loop.py build

CRASHED = "model.py crashed or ran out of time (its error, if any, is printed above)"


def periods(
    as_of, stored, *, holdout_months, validation_months, practice_months
) -> dict[str, list[str]]:
    """Work out the four periods by counting back from an as-of date.

    It reads no file: the same values always give the same periods. The judge's command line
    hands it the three lengths in the task's settings (settings.py).

    Parameters
    ----------
    as_of : str
        The as-of date: a month, written as year-month.
    stored : list[str]
        The months in the data store, oldest first, each written as year-month.
    holdout_months : int
        How many months the holdout period has: the newest, scored once, at the end.
    validation_months : int
        How many months the validation period has: the months before those, which decide
        what is kept.
    practice_months : int
        How many months the practice period has: the months before those, the agent's own.
        Every earlier month in the store is the training period, and there must be one.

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
        ("holdout", holdout_months),
        ("val", validation_months),
        ("practice", practice_months),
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


def open_model_sandbox(store_folder, model_path, before) -> subprocess.Popen:
    """Start a model sandbox with the months before one month, and no others.

    Parameters
    ----------
    store_folder : Path
        The task's data store.
    model_path : str or Path
        The model.py to run.
    before : str
        A month, written as year-month. The sandbox gets the month folders before it, and
        the runner loads them as the model's history when it starts. That month and every
        later one are not in the sandbox. Under a reveal lag of 1 it is the first month to
        be scored. Under a longer lag it is earlier (daily_misses() below).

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
        "--pids-limit", "256",                                       # can't start processes without end (no cap on processors, memory or time)
        "-v", f"{Path(model_path).resolve()}:/sandbox/model.py:ro",  # its one file of code, read-only
        *store.mounts(store_folder, [month for month in store.months(store_folder) if month < before]),  # its history, read-only at /data
        SANDBOX_IMAGE,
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
    """Days as plain rows that a message can carry: the date and every other column."""
    return days.assign(date=days.date.dt.strftime("%Y-%m-%d")).to_dict("records")


def daily_misses(store_folder, model_path, months, target, reveal_lag) -> np.ndarray:
    """Score a model on the months it is given, walking forward one month at a time, like real life.

    When predict() is asked for a day, the history it is handed ends `reveal_lag` days
    before that day. It also gets every column of the day itself except its target. Before
    each month fit() gets the history that the month's first day gets.

    Under a lag of 1, the town's, the history ends the day before: each day's answer is
    revealed as soon as the model has guessed it. Under a lag of 2 it is revealed one guess
    later. Take a model that predicts a Wednesday. It was sent Monday's row after it guessed
    Tuesday, and it is sent Tuesday's only after it has guessed Wednesday. A day is held back
    as a whole row, not only its answer.

    The days held back wait here, in the judge. The sandbox is sent each one when its turn
    comes, and until then the day is not in the sandbox at all: not in a message, and not in
    a file. So a model cannot find it sooner, whatever its code tries.

    That is why, under a lag above 1, the sandbox does not start with every month before the
    first scored one. The newest of those months hold the days that are held back when the
    period's first day is predicted, so they are not mounted. The judge reads them instead.
    It sends the sandbox their known days in one message before the walk starts, and keeps
    the rest waiting with the others. Under a lag of 2 that is the one month before the
    period: all of it is sent but its last day.

    A model must know at least one day when the period's first day is predicted, as it must
    have a month before the practice period (periods() above). A lag that holds back every
    day the store has before the period is refused.

    Parameters
    ----------
    store_folder : Path
        The task's data store.
    model_path : str or Path
        The model.py to score.
    months : list[str]
        The months to score, oldest first, each written as year-month: one of the periods
        that periods() found. This function knows nothing of periods or the as-of date.
    target : str
        The name of the column the model predicts, from the task's settings: the town's is load.
    reveal_lag : int
        The task's reveal lag, in days, from its settings: 1 or more. The town's is 1.

    Returns
    -------
    np.ndarray
        The model's absolute error on each day of those months, in the task's unit, oldest day
        first.

    Raises
    ------
    ValueError
        If the lag holds back every day the store has before the period, so a model would
        have no history, or if a guess is not a number. Its text is one line saying which.
    """
    held_back = reveal_lag - 1  # the newest days before a predicted day that are not known yet
    earlier = [month for month in store.months(store_folder) if month < months[0]]
    # The months before the period that are kept out of the sandbox: enough of the newest to
    # hold every day held back when the period's first day is predicted. A month has at least
    # 28 days. Under a lag of 1 there are none.
    mounted = max(len(earlier) - math.ceil(held_back / 28), 0)  # how many months it starts with
    kept_out = earlier[mounted:]
    recent = as_rows(store.read(store_folder, kept_out)) if kept_out else []
    known = len(recent) - held_back  # how many of those days a model may know already
    if not mounted and known < 1:
        raise ValueError(
            f"The reveal lag of {reveal_lag} days holds back every day the data store has "
            f"before {months[0]}, {len(recent)} of them, so a model would have no history "
            "to learn from."
        )
    sandbox = open_model_sandbox(store_folder, model_path, (kept_out + months)[0])
    if known:
        send(sandbox, {"op": "reveal", "days": recent[:known]})
    waiting = recent[known:]  # the days not known yet, oldest first: `held_back` of them
    misses = []
    for month in months:
        request(sandbox, {"op": "fit"})
        for day in as_rows(store.read(store_folder, [month])):
            today = {column: value for column, value in day.items() if column != target}
            guess = float(request(sandbox, {"op": "predict", "today": today})["guess"])
            if not np.isfinite(guess):
                raise ValueError(f"prediction for {day['date']} is not a number")
            misses.append(abs(day[target] - guess))
            waiting.append(day)
            # One day more than the lag holds back, so the oldest is known when the next day
            # is predicted. Under a lag of 1 it is the day just guessed.
            send(sandbox, {"op": "reveal", "days": [waiting.pop(0)]})
    assert sandbox.stdin is not None  # open_model_sandbox() opens it as a pipe
    sandbox.stdin.close()  # no more messages: the runner finishes and Docker removes the container
    sandbox.wait()
    return np.array(misses)


def weeks(days) -> np.ndarray:
    """Number each day of a scored period by the 7-day block it falls in.

    A period has as many blocks as it has whole weeks, and the last block takes the days left
    over. Any 12 months are 365 or 366 days: 52 blocks, the last of 8 or 9 days. 18 months of
    548 days are 78 blocks, the last of 9.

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
    """Draw bootstrap resamples of a period's blocks: 10,000 of them, the same every time.

    They come from a fixed seed, so every comparison of a period that long meets the same
    resamples. For 52 blocks they are the ones the judge drew when every period it scored was
    12 months long.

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


def resampled_mae_changes(old, new) -> np.ndarray:
    """Draw 10,000 bootstrap resamples of the period's weeks and return the MAE change in each.

    A resample draws as many weeks as the period has (weeks() above), some twice and some not
    at all. The MAE change in a resample is the new model's MAE over the days drawn, minus the
    old model's: below zero where the new model is the better one.
    Whole weeks move together because neighbouring days share weather.
    Only the practice period is measured this way. The verdict on the validation period is a
    t-test on longer blocks (margin_of_error() below).
    win_share() in agent/practice.py is a copy of this function and win_share() below, in
    one, and it carries copies of weeks() and re_deals() too. Change them together.

    Parameters
    ----------
    old : np.ndarray
        The old model's absolute error on each day of the period, oldest day first.
    new : np.ndarray
        The new model's, on the same days.

    Returns
    -------
    np.ndarray
        One MAE change per resample, in the task's unit.
    """
    week, blocks = weeks(len(old)), len(old) // 7
    picks = re_deals(blocks)
    gaps = np.bincount(week, weights=new - old, minlength=blocks)
    days = np.bincount(week, minlength=blocks)
    return gaps[picks].sum(axis=1) / days[picks].sum(axis=1)


def win_share(old, new) -> float:
    """Draw 10,000 bootstrap resamples of the period's weeks and return the new model's win share.

    The new model wins a resample when its MAE is the lower one: when the MAE change there
    (resampled_mae_changes() above) is below zero.
    It was the verdict too until issue #86, and the town's simulations of that time
    (tasks/town/scripts/loop_sim.py and research_sim.py) still judge with it.

    Parameters
    ----------
    old : np.ndarray
        The old model's absolute error on each day of the period, oldest day first.
    new : np.ndarray
        The new model's, on the same days.

    Returns
    -------
    float
        The win share, from 0 to 1.
    """
    return float((resampled_mae_changes(old, new) < 0).mean())


def block_changes(old, new) -> np.ndarray:
    """Cut a period into 6 blocks of neighbouring weeks and give the MAE change in each.

    The blocks hold the same number of weeks, or one more. 24 months are 104 weeks: two
    blocks of 18 weeks and four of 17.

    Parameters
    ----------
    old : np.ndarray
        The old model's absolute error on each day of the period, oldest day first: at least
        6 weeks of days.
    new : np.ndarray
        The new model's, on the same days.

    Returns
    -------
    np.ndarray
        The new model's MAE minus the old one's in each block, oldest block first.
    """
    week = weeks(len(old))
    parts = np.array_split(np.arange(week[-1] + 1), BLOCKS)
    block = np.repeat(np.arange(BLOCKS), [len(part) for part in parts])[week]
    return np.bincount(block, weights=new - old) / np.bincount(block)


def margin_of_error(old, new, bar) -> float:
    """Work out how much of an idea's measured MAE change could be chance, at a confidence level.

    It is a one-sided t-test on the MAE changes of 6 blocks (block_changes() above). How much
    the 6 differ from one another says how much chance moves their average: the standard error
    is their standard deviation over the square root of 6. The margin is the standard error
    times Student's t value at the confidence level, for 6 - 1 = 5 degrees of freedom: 2.015 at
    95%, 4.032 at 99.5% and 4.773 at 99.75%.

    Why blocks, and not single weeks: on real data a model that is better this week tends to
    be better next week too, so weeks are not separate pieces of evidence. Blocks much longer
    than such a spell nearly are (docs/adr/0006, finding 14).

    Example: the 6 blocks change the MAE by -0.3, -0.1, -0.2, -0.4, -0.2 and 0.0. Their standard
    deviation is 0.141, so the standard error is 0.058. As the 1st idea the margin is
    2.015 x 0.058 = 0.116. The MAE change is -0.2, so the idea is kept. As the 10th the margin is
    0.233, and it is not.

    Parameters
    ----------
    old : np.ndarray
        The champion's absolute error on each day of the period, oldest day first.
    new : np.ndarray
        The idea's, on the same days.
    bar : float
        The confidence level, from 0.95 up to almost 1 (bar() below).

    Returns
    -------
    float
        The margin of error, in the task's unit. It grows with the confidence level.
    """
    standard_error = block_changes(old, new).std(ddof=1) / BLOCKS**0.5
    return float(stdtrit(BLOCKS - 1, bar) * standard_error)


def bar(number) -> float:
    """Work out the confidence level an idea must reach to be kept: 1 - 5% / number.

    That is 95% for the 1st idea judged, 99.5% for the 10th and 99.95% for the 100th: a
    multiple-testing correction. Over a batch of 300 ideas, it keeps the expected number of
    false positives under one.

    The test behind it assumes the blocks are separate. With weeks linked as on TEPCO, and 24
    months of validation, false positives were up to 1.4 times what the level says (finding 14).

    Parameters
    ----------
    number : float
        The number the idea is judged as: the try count plus one. It is not a whole number
        once an advance has made old tries count for less: 8.33 after 8 tries and a
        one-month advance.

    Returns
    -------
    float
        The confidence level, from 0.95 up to almost 1. For the number 8.33 it is 0.994.
    """
    return 1 - FALSE_POSITIVE_BUDGET / number


def compare(
    store_folder, champion_path, candidate_path, number, months, target, reveal_lag
) -> dict:
    """Give the verdict on the validation period.

    An idea is kept exactly when its MAE change plus its margin of error is below zero, at the
    confidence level bar(number) (margin_of_error() above). Both are reported, so a person can
    see how close the idea came.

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
    target : str
        The name of the column the models predict.
    reveal_lag : int
        The task's reveal lag, in days (daily_misses() above).

    Returns
    -------
    dict
        "champion_mae" and "candidate_mae", the two MAEs in the task's unit. "mae_change",
        the idea's MAE minus the champion's (below zero when the idea is better), and
        "margin", its margin of error at the idea's confidence level, in the same unit. Each
        of the four is rounded to three decimals by itself. So a call closer than that can
        show an MAE change and a margin that add up to 0, and the MAE change can be 0.001 off
        the two MAEs shown.
        "bar_pct", the confidence level, in %. "keep", the verdict.
    """
    old = daily_misses(store_folder, champion_path, months, target, reveal_lag)
    new = daily_misses(store_folder, candidate_path, months, target, reveal_lag)
    change, level = float(new.mean() - old.mean()), bar(number)
    margin = margin_of_error(old, new, level)
    return {
        "champion_mae": round(float(old.mean()), 3),
        "candidate_mae": round(float(new.mean()), 3),
        "mae_change": round(change, 3),
        "margin": round(margin, 3),
        "bar_pct": round(100 * level, 2),
        "keep": change + margin < 0,
    }


def ready() -> dict:
    """Say whether the model sandbox can run now: Docker is running and its image is there.

    It scores nothing. `loop.py confirm` asks it before it writes a confirmation's `started`
    row, so a broken setup costs no try. By the time this is asked, the judge has already
    checked the store: it has the target column and reaches the as-of date.

    Returns
    -------
    dict
        {"ready": True}, or {"ready": False, "why": ...} with what is missing, in a few words.
    """
    try:
        if subprocess.run(["docker", "info"], capture_output=True, timeout=60).returncode != 0:
            return {"ready": False, "why": "Docker is not running"}
        image = subprocess.run(["docker", "image", "inspect", SANDBOX_IMAGE], capture_output=True)
    except (OSError, subprocess.TimeoutExpired):  # no docker command, or it does not answer
        return {"ready": False, "why": "Docker is not running"}
    if image.returncode != 0:
        return {
            "ready": False,
            "why": f"the image {SANDBOX_IMAGE} is missing: uv run loop.py build",
        }
    return {"ready": True}


def practice(store_folder, champion_path, candidate_path, months, target, reveal_lag) -> dict:
    """The same comparison on the practice period, with no confidence level and no verdict.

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
    target : str
        The name of the column the models predict.
    reveal_lag : int
        The task's reveal lag, in days (daily_misses() above).

    Returns
    -------
    dict
        "champion_mae" and "candidate_mae", the two MAEs in the task's unit, and "win_pct",
        the idea's win share, in %.
    """
    old = daily_misses(store_folder, champion_path, months, target, reveal_lag)
    new = daily_misses(store_folder, candidate_path, months, target, reveal_lag)
    return {
        "champion_mae": round(float(old.mean()), 3),
        "candidate_mae": round(float(new.mean()), 3),
        "win_pct": round(100 * win_share(old, new), 2),
    }


def arguments() -> argparse.Namespace:
    """Read the command line: one of the seven commands at the top of this file.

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
        "practice",
        parents=[dated],
        help="the same comparison on the practice period, with no confidence level",
    )
    for command in (compare_, practice_):
        command.add_argument("champion", help="the champion's model.py")
        command.add_argument("candidate", help="the idea's model.py")
    compare_.add_argument("number", type=float, help="the try count plus one")
    commands.add_parser("periods", parents=[dated], help="print the months of each period")
    commands.add_parser(
        "ready", parents=[dated], help="say whether a comparison could run now, scoring nothing"
    )
    bar_ = commands.add_parser(
        "bar", parents=[tasked], help="print the confidence level an idea must reach"
    )
    bar_.add_argument("number", type=float, help="the try count plus one")
    return parser.parse_args()


if __name__ == "__main__":
    asked = arguments()
    # the two parts of a task the judge looks up itself: its data store and its settings
    store_folder = store.of(asked.task)
    task_settings = settings.read(asked.task)  # stops here if a setting is missing or misspelt
    store.need(store_folder, task_settings["target"])
    if asked.command == "bar":  # the one command that needs no period
        print(json.dumps({"bar_pct": round(100 * bar(asked.number), 2)}))
        sys.exit()
    try:  # the periods are worked out once, here, and each command is handed the months it scores
        found = periods(asked.as_of, store.months(store_folder), **settings.lengths(task_settings))
    except ValueError as stop:
        sys.exit(str(stop))  # one line, as store.need() gives
    if asked.command == "periods":
        print(json.dumps({"as_of": asked.as_of, **found}))
        sys.exit()
    if asked.command == "ready":  # the store reaches the as-of date: the periods were found
        print(json.dumps(ready()))
        sys.exit()
    target, reveal_lag = task_settings["target"], task_settings["reveal_lag"]
    try:  # the three commands that walk a period
        if asked.command == "score":
            misses = daily_misses(store_folder, asked.path, found[asked.period], target, reveal_lag)
            answer = {"period": asked.period, "mae": round(float(misses.mean()), 3)}
        elif asked.command == "compare":
            answer = compare(
                store_folder,
                asked.champion,
                asked.candidate,
                asked.number,
                found["val"],
                target,
                reveal_lag,
            )
        else:  # practice
            answer = practice(
                store_folder,
                asked.champion,
                asked.candidate,
                found["practice"],
                target,
                reveal_lag,
            )
    except ValueError as stop:  # a walk that cannot be made: daily_misses() says why
        sys.exit(str(stop))  # in one line, as above
    print(json.dumps(answer))
