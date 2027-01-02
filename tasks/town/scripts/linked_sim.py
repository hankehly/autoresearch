"""Compare ways of judging when one week's difference between two models is linked to the next's.

    uv run tasks/town/scripts/linked_sim.py --out FOLDER [--series 100000]
    uv run tasks/town/scripts/linked_sim.py --out FOLDER --check METHOD MONTHS [--towns 1000]

The judge until issue #86 treated the weeks of the validation period as separate. On real data
they can be linked: a model that is better this week tends to be better next week too (finding
13). Then that judge kept models that were no better more often than its confidence level said.
This simulation chose the judge's method of today, "t-6-blocks" (finding 14, docs/adr/0006).
"today's" below means the judge of that time, "weeks".

It answers issue #84. The first command judges made-up weekly differences between two equally
good models with seven methods, and applies the issue's decision rule. The second is the final
check: one method and length, on new series, and on the towns and model pairs of detect_sim.py.

FOLDER gets config.json, results.csv (a row per method, link, length and try number) and, from
the final check, towns.csv. Two runs of the same command write the same files.
"""

import argparse
import functools
import json
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# This file is tasks/town/scripts/linked_sim.py, so the repo root is three folders up.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "judge"))
# imported after the path is set
import detect
import detect_sim
import judge
import research_sim as R

LENGTHS, NUMBERS = detect_sim.LENGTHS, detect_sim.NUMBERS
WEEKS = {months: 52 * months // 12 for months in LENGTHS}
BARS = [judge.bar(number) for number in NUMBERS]
SPELL = 8  # weeks: how long a spell of the long link lasts
SPELL_SHARE = 0.6  # the share of the variation that comes from the spells
LAGS = 8  # "widened" reads the correlations at 1 to this many weeks apart

# The links between weeks, and how many times the nominal false-positive rate each may reach.
# None: reported only. Hank fixed the limits in issue #84 before any run.
LINKS = {
    "none": 1.5,
    "short 0.1": 1.5,
    "short 0.2": 1.5,
    "short 0.3": 1.5,
    "long": 2.0,
    "short 0.5": None,
}
TIE = 0.02  # a method this near the best counts as equal, and the first listed is chosen
PER_JOB = 1000  # series judged together


def series(link, count, weeks, rng) -> np.ndarray:
    """Draw made-up weekly differences between two equally good models.

    Parameters
    ----------
    link : str
        One of LINKS.
    count : int
        How many series.
    weeks : int
        How many weeks each has.
    rng : np.random.Generator
        Where the random numbers come from.

    Returns
    -------
    np.ndarray
        A series in each row, with a true average of 0 and a standard deviation of 1.
    """
    if link == "long":
        # A spell is the average of the last SPELL fresh numbers, so two weeks share some of it
        # until they are SPELL weeks apart
        fresh = rng.normal(size=(count, weeks + SPELL - 1))
        total = np.cumsum(np.pad(fresh, ((0, 0), (1, 0))), axis=1)
        spells = (total[:, SPELL:] - total[:, :-SPELL]) / SPELL**0.5
        alone = rng.normal(size=(count, weeks))
        return SPELL_SHARE**0.5 * spells + (1 - SPELL_SHARE) ** 0.5 * alone
    correlation = 0.0 if link == "none" else float(link.split()[1])
    found = rng.normal(size=(count, weeks))
    for k in range(1, weeks):
        found[:, k] = correlation * found[:, k - 1] + (1 - correlation**2) ** 0.5 * found[:, k]
    return found


def cut(weeks, blocks) -> tuple[np.ndarray, np.ndarray]:
    """Cut a period into blocks of neighbouring weeks, whose lengths differ by at most one week.

    Parameters
    ----------
    weeks : int
        How many weeks the period has.
    blocks : int
        How many blocks to cut it into.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The first week of each block, and how many weeks each has.
    """
    sizes = np.array([len(part) for part in np.array_split(np.arange(weeks), blocks)])
    return np.cumsum(sizes) - sizes, sizes


@functools.cache
def times_drawn(blocks) -> np.ndarray:
    """Count how often each of the judge's bootstrap resamples draws each block.

    Parameters
    ----------
    blocks : int
        How many blocks the period has.

    Returns
    -------
    np.ndarray
        A row per resample and a column per block.
    """
    picks = judge.re_deals(blocks)
    return np.array([(picks == block).sum(axis=1) for block in range(blocks)], dtype=float).T


def by_bootstrap(weekly, blocks) -> np.ndarray:
    """Judge series with a bootstrap of blocks. With a block per week it is the judge until issue #86.

    Parameters
    ----------
    weekly : np.ndarray
        A series of weekly differences in each row.
    blocks : int
        How many blocks to cut each into.

    Returns
    -------
    np.ndarray
        A row per series and a column per try of NUMBERS: the measured MAE change plus its
        margin of error. The new model is kept when it is below zero.
    """
    starts, sizes = cut(weekly.shape[1], blocks)
    drawn = times_drawn(blocks)
    changes = drawn @ np.add.reduceat(weekly, starts, axis=1).T / (drawn @ sizes)[:, None]
    # The fewest resamples that reach the confidence level, as the judge until issue #86 counted
    shares = np.arange(len(changes) + 1) / len(changes)
    needed = [int(np.argmax(shares >= bar)) - 1 for bar in BARS]
    return np.partition(changes, needed, axis=0)[needed].T


def by_t_test(weekly, blocks) -> np.ndarray:
    """Judge series with a one-sided t-test on the averages of blocks.

    Parameters
    ----------
    weekly : np.ndarray
        A series of weekly differences in each row.
    blocks : int
        How many blocks to cut each into.

    Returns
    -------
    np.ndarray
        As by_bootstrap() gives.
    """
    starts, sizes = cut(weekly.shape[1], blocks)
    averages = np.add.reduceat(weekly, starts, axis=1) / sizes
    chance = averages.std(axis=1, ddof=1) / blocks**0.5
    return weekly.mean(axis=1)[:, None] + chance[:, None] * stats.t.ppf(BARS, blocks - 1)


def widening(weekly) -> np.ndarray:
    """Work out how much wider the link between weeks makes the margin of error.

    Parameters
    ----------
    weekly : np.ndarray
        A series of weekly differences in each row.

    Returns
    -------
    np.ndarray
        A factor per series, never below 1: the square root of 1 plus twice the correlations
        at 1 to LAGS weeks apart, where those further apart count for less (Bartlett weights).
    """
    off = weekly - weekly.mean(axis=1, keepdims=True)
    linked = sum(
        (1 - k / (LAGS + 1)) * (off[:, :-k] * off[:, k:]).sum(axis=1) for k in range(1, LAGS + 1)
    )
    return np.sqrt(np.maximum(1, 1 + 2 * linked / (off**2).sum(axis=1)))


def by_widening(weekly) -> np.ndarray:
    """Judge series as today, with the margin of error multiplied by widening().

    Parameters
    ----------
    weekly : np.ndarray
        A series of weekly differences in each row.

    Returns
    -------
    np.ndarray
        As by_bootstrap() gives.
    """
    change = weekly.mean(axis=1)[:, None]
    margin = by_bootstrap(weekly, weekly.shape[1]) - change
    return change + margin * widening(weekly)[:, None]


# In the order that settles a tie
METHODS = {
    "weeks": lambda weekly: by_bootstrap(weekly, weekly.shape[1]),
    "blocks-4": lambda weekly: by_bootstrap(weekly, weekly.shape[1] // 4),
    "blocks-8": lambda weekly: by_bootstrap(weekly, weekly.shape[1] // 8),
    "t-4": lambda weekly: by_t_test(weekly, weekly.shape[1] // 4),
    "t-8": lambda weekly: by_t_test(weekly, weekly.shape[1] // 8),
    "widened": by_widening,
    "t-6-blocks": lambda weekly: by_t_test(weekly, 6),
}


def judge_series(job) -> np.ndarray:
    """Judge one batch of made-up series.

    Parameters
    ----------
    job : tuple[int, int, int, int, tuple[str, ...], tuple[int, ...]]
        Which set of series (0 to choose, 1 for the final check), which of LINKS, the batch,
        how many series it has, and the methods and the months of validation to judge with.
        The first three seed the draw.

    Returns
    -------
    np.ndarray
        The upper bounds by method, length, series and try number.
    """
    which_set, which, batch, count, methods, lengths = job
    rng = np.random.default_rng([84, which_set, which, batch])
    weekly = series(list(LINKS)[which], count, max(WEEKS.values()), rng)
    return np.array(
        [[METHODS[name](weekly[:, : WEEKS[n]]) for n in lengths] for name in methods],
        dtype=np.float32,
    )


def judge_town(job) -> np.ndarray:
    """Judge every pair of detect_sim.py in one of its towns.

    Parameters
    ----------
    job : tuple[int, tuple[str, ...], int]
        The town from 0, the methods, and the months of validation.

    Returns
    -------
    np.ndarray
        By method and pair: the measured MAE change, then the upper bound at each try number.
        Every week counts equally here, also the last one, which has 8 or 9 days.
    """
    town, methods, months = job
    split = sum(month.days_in_month for month in detect_sim.PRACTICE)
    days = sum(month.days_in_month for month in detect_sim.VALIDATION[:months])
    week = judge.weeks(days)
    weekly = np.array(
        [
            np.bincount(week, weights=(new - old)[split : split + days]) / np.bincount(week)
            for old, new in detect_sim.town_misses(town)
        ]
    )
    change = weekly.mean(axis=1)[:, None]
    return np.array([np.hstack([change, METHODS[name](weekly)]) for name in methods])


def summarize(upper, number) -> dict:
    """Turn one cell's upper bounds, with no true change, into its two answers.

    Parameters
    ----------
    upper : np.ndarray
        The measured MAE change plus its margin of error, one per series.
    number : int
        The try number.

    Returns
    -------
    dict
        "false_positives", the share kept, "times_nominal", that share over the rate the
        confidence level allows, and "detectable", the smallest detectable improvement.
    """
    nominal = 1 - judge.bar(number)
    fooled = float((upper < 0).mean())
    return {
        "nominal": nominal,
        "false_positives": fooled,
        "times_nominal": fooled / nominal,
        "detectable": float(np.quantile(upper, detect.DETECTED)),
    }


def safe(rows) -> bool:
    """Apply the limits of LINKS to one method with one length of validation.

    Parameters
    ----------
    rows : pd.DataFrame
        Its rows of the results: "link" and "times_nominal".

    Returns
    -------
    bool
        Whether every link that counts is within its limit on every try.
    """
    limits = rows["link"].map(LINKS).astype(float)
    return bool((rows["times_nominal"] <= limits + 1e-9)[limits.notna()].all())


def cost(results, method, months) -> float:
    """Compare a method's smallest detectable improvement with today's.

    Parameters
    ----------
    results : pd.DataFrame
        The results of every method.
    method : str
        One of METHODS.
    months : int
        The length of validation.

    Returns
    -------
    float
        The method's over today's, averaged over the links that count and the tries.
    """
    counted = [link for link, limit in LINKS.items() if limit is not None]
    here = results[(results["months"] == months) & results["link"].isin(counted)]
    sizes = here.pivot_table(index=["link", "try_number"], columns="method", values="detectable")
    return float((sizes[method] / sizes["weeks"]).mean())


def decide(results) -> tuple[str, int] | None:
    """Apply issue #84's decision rule.

    Parameters
    ----------
    results : pd.DataFrame
        The results of every method.

    Returns
    -------
    tuple[str, int] | None
        The chosen method and the shortest length of validation any method is safe with, or
        None when none is safe with any.
    """
    for months in LENGTHS:
        costs = {
            method: cost(results, method, months)
            for method in METHODS
            if safe(results[(results["months"] == months) & (results["method"] == method)])
        }
        if costs:
            best = min(costs.values())
            return next(m for m in costs if costs[m] <= best * (1 + TIE)), months
    return None


def main() -> None:
    """Judge the series, write the files and print the decision."""
    parser = argparse.ArgumentParser(description="Compare ways of judging linked weeks.")
    parser.add_argument("--out", type=Path, required=True, help="the folder for the results")
    parser.add_argument("--series", type=int, default=100_000, help="per link")
    parser.add_argument("--check", nargs=2, metavar=("METHOD", "MONTHS"), help="the final check")
    parser.add_argument("--towns", type=int, default=1000, help="of the final check")
    parser.add_argument("--processes", type=int, default=multiprocessing.cpu_count())
    asked = parser.parse_args()
    if asked.series < 2 or not 2 <= asked.towns <= 1000 or asked.processes < 1:
        parser.error("--series must be at least 2, --towns 2 to 1000, --processes at least 1")
    methods, lengths = tuple(METHODS), LENGTHS
    if asked.check:
        method, months = asked.check
        if method not in METHODS or months not in map(str, LENGTHS):
            parser.error(f"--check takes one of {', '.join(METHODS)}, and one of {LENGTHS}")
        methods, lengths = (method,), (int(months),)
    if asked.out.exists() and any(asked.out.iterdir()):
        sys.exit(f"{asked.out} is not empty: name another folder.")
    asked.out.mkdir(parents=True, exist_ok=True)

    which_set = 1 if asked.check else 0
    batches = [
        (batch, min(PER_JOB, asked.series - start))
        for batch, start in enumerate(range(0, asked.series, PER_JOB))
    ]
    jobs = [
        (which_set, which, batch, count, methods, lengths)
        for which in range(len(LINKS))
        for batch, count in batches
    ]
    # Each process uses one core: the processes are what runs side by side
    for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    towns = None
    with multiprocessing.get_context("spawn").Pool(asked.processes) as pool:
        judged = pool.map(judge_series, jobs, chunksize=1)
        if asked.check:
            town_jobs = [(town, methods, lengths[0]) for town in range(asked.towns)]
            towns = np.array(pool.map(judge_town, town_jobs, chunksize=5))

    rows = []
    for which, link in enumerate(LINKS):
        mine = judged[which * len(batches) : (which + 1) * len(batches)]
        upper = np.concatenate(mine, axis=2)
        for m, method in enumerate(methods):
            for n, months in enumerate(lengths):
                for t, number in enumerate(NUMBERS):
                    cell = {"method": method, "months": months, "link": link, "try_number": number}
                    rows.append({**cell, **summarize(upper[m, n, :, t], number)})
    results = pd.DataFrame(rows)
    results.to_csv(asked.out / "results.csv", index=False)
    config = {"series": asked.series, "check": asked.check, "git": R.git_state()}
    (asked.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    for months in lengths:
        here = results[results["months"] == months]
        print(f"\n{months} months: times the nominal false-positive rate, by link and try")
        shown = here.pivot_table(
            index="method", columns=["link", "try_number"], values="times_nominal"
        )
        print(shown.loc[list(methods), list(LINKS)].round(2).to_string())
        for method in methods:
            verdict = "safe" if safe(here[here["method"] == method]) else "not safe"
            size = (
                "" if asked.check else f", detectable {cost(results, method, months):.2f} x today's"
            )
            print(f"  {method}: {verdict}{size}")
    if not asked.check:
        print("\nChosen:", decide(results) or "none is safe with any length")
    if towns is not None:
        rows = []
        for p, pair in enumerate(detect_sim.PAIRS):
            truth = towns[:, 0, p, 0].mean()
            for t, number in enumerate(NUMBERS):
                found = summarize(towns[:, 0, p, t + 1] - truth, number)
                rows.append({"pair": pair, "try_number": number, "true_change": truth, **found})
        by_pair = pd.DataFrame(rows)
        by_pair.to_csv(asked.out / "towns.csv", index=False)
        print("\nThe 12 pairs in the towns, averaged:")
        numbers = ["nominal", "false_positives", "times_nominal", "detectable"]
        print(by_pair.groupby("try_number")[numbers].mean().round(4).to_string())


if __name__ == "__main__":
    main()
