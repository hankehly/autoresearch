"""Measure the smallest improvement the judge reliably detects, and check detect.py's estimate of it.

    uv run tasks/town/scripts/detect_sim.py --out FOLDER [--towns 1000] [--series 10000]

It answers issue #75 in two parts, each judged with the judge's own bootstrap, with 12, 24 and
36 months of validation, as the 1st, 10th and 20th try:

- towns: 12 pairs of models on 1,000 made-up towns. Each town is one chance for the judge to
  keep the better model of the pair.
- carry-over: made-up differences between two models that carry over from one week to the next,
  as real data's can. The town's hardly do.

Adding the same amount to every day's difference gives a pair any true change we like, with its
own noise. So the smallest detectable improvement is read off the towns: the true change that
80% of them keep. With no true change, the share kept is the false-positive rate. Beside it
stands detect.py's estimate, made from that town's 12 months of practice alone.

FOLDER gets config.json, pairs.csv (a row per pair and cell), checks.csv (a row per cell) and
carry_over.csv (a row per
amount of carry-over and cell). A cell is one validation length and one try number. Two runs of
the same command write the same files. It takes about 2 minutes on 10 cores.
"""

import argparse
import functools
import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# This file is tasks/town/scripts/detect_sim.py, so the repo root is three folders up.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "judge"))
# imported after the path is set
import detect
import judge
import loop_sim as S
import research_sim as R

LENGTHS = (12, 24, 36)  # months of validation
NUMBERS = (1, 10, 20)  # judged as the 1st, 10th and 20th try
CELLS = [(months, number) for months in LENGTHS for number in NUMBERS]
SIZES = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30)  # true improvements (MWh) to give the share kept for
CARRY_OVER = (0.0, 0.1, 0.2, 0.3, 0.5)  # the correlation of one week's average with the next one's

# The town's months: 24 of training, 12 of practice, then up to 36 of validation. A shorter
# validation period is the first 12 or 24 of them.
FIRST = pd.Period("2020-01", "M")
PRACTICE = list(pd.period_range("2022-01", "2022-12", freq="M"))
VALIDATION = list(pd.period_range("2023-01", "2025-12", freq="M"))

WEAK, STRONG = R.WEAK, R.STRONG
NO_LAG = dict(STRONG, lags=())
# The champion and the better model of each pair. Their true changes run from about 0.02 to 0.32.
PAIRS = {
    "weak, add lag 1": (WEAK, dict(WEAK, lags=(1,))),
    "weak, window 7 to 14": (WEAK, dict(WEAK, win=14)),
    "weak, cooling from 22": (WEAK, dict(WEAK, tc=22.0)),
    "weak to absolute": (WEAK, dict(WEAK, mode="absolute")),
    "weak to strong": (WEAK, STRONG),
    "strong without lags, add lag 3": (NO_LAG, dict(NO_LAG, lags=(3,))),
    "strong without lags, add lag 1": (NO_LAG, STRONG),
    "strong, history 12 months to all": (dict(STRONG, hist=12), STRONG),
    "strong, shrinkage 0.95 to none": (dict(STRONG, shrink=0.95), STRONG),
    "strong, heating from 18 to 16": (dict(STRONG, th=18.0), STRONG),
    "strong, heating from 19 to 16": (dict(STRONG, th=19.0), STRONG),
    "strong, cooling from 19 to 22": (dict(STRONG, tc=19.0), STRONG),
}

# The checks, fixed in issue #75 before any run
MIDDLE = (0.8, 1.25)  # the median of estimate / measured answer must lie in here
NEAR, NEAR_SHARE = 1 / 3, 0.80  # this share of single estimates must be this near the answer
FOOLED = 1.5  # the false-positive rate may be this many times the nominal one


def upper_bound(changes, bar) -> float:
    """Read off the MAE change plus its margin of error: the idea is kept when it is below zero.

    Parameters
    ----------
    changes : np.ndarray
        The resampled MAE changes, smallest first.
    bar : float
        The confidence level.

    Returns
    -------
    float
        The same number as the measured MAE change plus judge.margin_of_error(). The judge's
        function draws the resamples again for each confidence level, which is too slow here.
    """
    needed = int(np.argmax(np.arange(len(changes) + 1) / len(changes) >= bar))
    return float(changes[needed - 1])


def judged(practice, validation, lengths) -> np.ndarray:
    """Judge one pair in one town in every cell, and estimate the answer from practice.

    Parameters
    ----------
    practice : tuple[np.ndarray, np.ndarray]
        The champion's and the other model's daily errors on the practice period.
    validation : tuple[np.ndarray, np.ndarray]
        The same on the longest validation period.
    lengths : list[int]
        The days of each validation length of LENGTHS.

    Returns
    -------
    np.ndarray
        A row per cell, in the order of CELLS: the measured MAE change, its upper bound, and
        the estimated smallest detectable improvement.
    """
    spread = detect.spread(*practice)
    rows = []
    for days in lengths:
        old, new = (errors[:days] for errors in validation)
        changes = np.sort(judge.resampled_mae_changes(old, new))
        for number in NUMBERS:
            estimate = detect.smallest_detectable(spread, len(practice[0]), days, number)
            rows.append(
                [new.mean() - old.mean(), upper_bound(changes, judge.bar(number)), estimate]
            )
    return np.array(rows)


def town_misses(u) -> list[tuple[np.ndarray, np.ndarray]]:
    """Measure every pair in development town u, on its practice and validation months.

    Parameters
    ----------
    u : int
        The town, from 0.

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray]]
        The champion's and the better model's daily errors, for each pair in the order of PAIRS.
    """
    first, later = R.BANKS["development"]
    days = R.days_of("The towns", FIRST, VALIDATION[-1])
    town = S.Town(first + u, later + u, days=days, began=R.ORIGIN)
    misses = {}
    for p in (model for pair in PAIRS.values() for model in pair):
        if R.model_id(p) not in misses:
            misses[R.model_id(p)] = S.errors(p, town, PRACTICE + VALIDATION)
    return [(misses[R.model_id(old)], misses[R.model_id(new)]) for old, new in PAIRS.values()]


def judge_town(u) -> np.ndarray:
    """Judge every pair in development town u.

    Parameters
    ----------
    u : int
        The town, from 0.

    Returns
    -------
    np.ndarray
        judged() for each pair, in the order of PAIRS.
    """
    split = sum(month.days_in_month for month in PRACTICE)
    lengths = [sum(month.days_in_month for month in VALIDATION[:n]) for n in LENGTHS]
    return np.array(
        [
            judged((old[:split], new[:split]), (old[split:], new[split:]), lengths)
            for old, new in town_misses(u)
        ]
    )


def weekly(correlation, weeks, rng) -> np.ndarray:
    """Draw made-up weekly differences between two models, with an average of 0 and a spread of 1.

    Parameters
    ----------
    correlation : float
        The correlation of one week's difference with the next one's, from 0 to below 1.
    weeks : int
        How many.
    rng : np.random.Generator
        Where the random numbers come from.

    Returns
    -------
    np.ndarray
        One difference per week.
    """
    fresh = rng.normal(size=weeks)
    found = np.empty(weeks)
    found[0] = fresh[0]
    for k in range(1, weeks):
        found[k] = correlation * found[k - 1] + (1 - correlation**2) ** 0.5 * fresh[k]
    return found


def judge_series(job) -> np.ndarray:
    """Judge one made-up series of differences with no true change.

    The judge resamples whole weeks, so only each week's average matters to it, and every day
    of a week gets the same difference.

    Parameters
    ----------
    job : tuple[int, int]
        Which of CARRY_OVER, and the series, from 0. Together they seed the draw.

    Returns
    -------
    np.ndarray
        judged() for the series: 52 weeks of practice, then up to 156 of validation.
    """
    which, number = job
    rng = np.random.default_rng([75, which, number])
    new = np.repeat(weekly(CARRY_OVER[which], 52 * 4, rng), 7)
    old = np.zeros(len(new))
    practice, validation = (old[:364], new[:364]), (old[364:], new[364:])
    return judged(practice, validation, [364 * n // 12 for n in LENGTHS])


def summarize(found, true_change) -> dict:
    """Turn one cell's judgements of one pair into the answer and the estimate's error.

    Parameters
    ----------
    found : np.ndarray
        A row per town: the measured MAE change, its upper bound and the estimate.
    true_change : float
        The pair's true MAE change: below zero when the new model is better.

    Returns
    -------
    dict
        "measured", the smallest detectable improvement, and "measured_se", its standard error
        over 200 bootstrap resamples of the towns. "false_positives", the share kept with no
        true change. "ratio", the median of estimate / measured, and "near", the share of the
        estimates within NEAR of it. "ratios" holds every one of them. "kept", the share kept
        at the pair's own true change, and "kept_<size>" at each of SIZES.
    """
    # With the true change taken off, a town keeps an improvement of any size above this
    needed = found[:, 1] - true_change
    measured = float(np.quantile(needed, detect.DETECTED))
    picks = np.random.default_rng(0).integers(0, len(needed), size=(200, len(needed)))
    ratios = found[:, 2] / measured
    return {
        "true_change": true_change,
        "kept": float((found[:, 1] < 0).mean()),
        "measured": measured,
        "measured_se": float(np.quantile(needed[picks], detect.DETECTED, axis=1).std()),
        "false_positives": float((needed < 0).mean()),
        "ratio": float(np.median(ratios)),
        "near": float((np.abs(ratios - 1) <= NEAR).mean()),
        "ratios": ratios,
        **{f"kept_{size:.2f}": float((needed < size).mean()) for size in SIZES},
    }


def check(rows) -> dict:
    """Apply issue #75's three checks to one cell, with every pair counting equally.

    Parameters
    ----------
    rows : list[dict]
        summarize() of each pair, all in the same cell and over the same number of towns, and
        each with "nominal", the false-positive rate the confidence level allows.

    Returns
    -------
    dict
        "ratio", "near" and "false_positives" over all the pairs, and whether each passes:
        "right_on_average", "trusted" and "not_fooled".
    """
    ratios = np.concatenate([row["ratios"] for row in rows])
    ratio, near = float(np.median(ratios)), float((np.abs(ratios - 1) <= NEAR).mean())
    fooled = float(np.mean([row["false_positives"] for row in rows]))
    return {
        "ratio": ratio,
        "near": near,
        "false_positives": fooled,
        "right_on_average": MIDDLE[0] <= ratio <= MIDDLE[1],
        "trusted": near >= NEAR_SHARE,
        "not_fooled": fooled <= FOOLED * rows[0]["nominal"],
    }


def table(found, names, column, truths=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize every group in every cell, and check every cell.

    Parameters
    ----------
    found : np.ndarray
        Judgements by town, group, cell and judged()'s three numbers.
    names : list
        The groups' names: the pairs, or one amount of carry-over.
    column : str
        What to call them.
    truths : float, optional
        Every group's true change. Left out, it is the average measured change over the towns.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        A row per group and cell, and a row per cell with the checks.
    """
    rows, checks = [], []
    for c, (months, number) in enumerate(CELLS):
        cell = {"validation_months": months, "try_number": number}
        group = []
        for g, name in enumerate(names):
            here = found[:, g, c]
            truth = float(here[:, 0].mean()) if truths is None else truths
            nominal = 1 - judge.bar(number)
            group.append({column: name, **cell, "nominal": nominal, **summarize(here, truth)})
        rows += group
        checks.append({**cell, "nominal": group[0]["nominal"], **check(group)})
    return pd.DataFrame(rows).drop(columns="ratios"), pd.DataFrame(checks)


def keep_resamples() -> None:
    """Let this process draw the judge's resamples once per period length, not once per judgement.

    They come from a fixed seed, so they are the same every time. Only the processes of the
    pool do this.
    """
    judge.re_deals = functools.cache(judge.re_deals)


def main() -> None:
    """Run both parts, write the files and print the checks."""
    parser = argparse.ArgumentParser(description="Measure the smallest detectable improvement.")
    parser.add_argument("--out", type=Path, required=True, help="the folder for the results")
    parser.add_argument("--towns", type=int, default=1000)
    parser.add_argument("--series", type=int, default=10_000, help="per amount of carry-over")
    parser.add_argument("--processes", type=int, default=multiprocessing.cpu_count())
    asked = parser.parse_args()
    if not 2 <= asked.towns <= 1000 or asked.series < 2 or asked.processes < 1:
        parser.error("--towns must be 2 to 1000, --series at least 2, and --processes at least 1")
    if asked.out.exists() and any(asked.out.iterdir()):
        sys.exit(f"{asked.out} is not empty: name another folder.")
    asked.out.mkdir(parents=True, exist_ok=True)

    jobs = [(which, n) for which in range(len(CARRY_OVER)) for n in range(asked.series)]
    with multiprocessing.get_context("spawn").Pool(
        asked.processes, initializer=keep_resamples
    ) as pool:
        towns = np.array(pool.map(judge_town, range(asked.towns), chunksize=5))
        series = np.array(pool.map(judge_series, jobs, chunksize=100))

    pairs, checks = table(towns, list(PAIRS), "pair")
    pairs.to_csv(asked.out / "pairs.csv", index=False)
    checks.to_csv(asked.out / "checks.csv", index=False)
    by_carry_over = series.reshape(len(CARRY_OVER), asked.series, 1, len(CELLS), 3)
    tables = [
        table(found, [correlation], "carry_over", truths=0.0)
        for correlation, found in zip(CARRY_OVER, by_carry_over, strict=True)
    ]
    carried = pd.concat(
        [cells.assign(carry_over=c) for c, (_, cells) in zip(CARRY_OVER, tables, strict=True)]
    )
    carried.to_csv(asked.out / "carry_over.csv", index=False)
    config = {"towns": asked.towns, "series": asked.series, "git": R.git_state()}
    (asked.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    print("The checks of issue #75, over the 12 pairs:")
    print(checks.round(4).to_string(index=False))
    print("\nThe same with differences that carry over from week to week:")
    print(carried.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
