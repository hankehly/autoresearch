"""Test whether ten changes that are each inside the margin of error add up to a provable one.

    uv run tasks/town/scripts/bundle_sim.py      # about 30 seconds

Case A: ten REAL small effects. A copy of the town gets ten kinds of local event, each adding
        1.4 MWh on about 10% of days, and the model can add each event calendar as an input.
Case B: ten pure-noise inputs, each the best of 7 on the scored year, that look better there
        but don't clear the 95% bar: near-misses picked on the same year that tests the bundle.
Case C: the same, but the pieces are picked on the practice year.

First run (MWh; "MAE change" = the new MAE minus the old, below zero is better; "margin" =
its margin of error at a 95% bar, which is 1.645 standard deviations of the MAE change):
    A  one real change         MAE change -0.018  margin 0.035  clears the bar 20% of the time
    A  ten real, bundled       MAE change -0.181  margin 0.109  clears the bar 89%
    B  ten noise near-misses   MAE change -0.048  margin 0.049  clears the bar 45%, truly 0.025 worse
    C  picked on practice      MAE change +0.059  margin 0.054  clears the bar  0%, truly 0.024 worse
Real drops in MAE add up while the margin of error grows only with the square root of the
number of pieces. But drops that were picked on the scored year add up too, though they are not real, so
pick the pieces on data the test doesn't use.
"""

import numpy as np
import pandas as pd

import loop_sim as S

BETA = 1.4  # MWh added on each event day
EVENTS = tuple(range(2, 22, 2))  # even ids are event calendars (10% of days) in loop_sim.junk
# A margin of error at a 95% bar is this many standard deviations of the MAE change: when an
# idea is truly no better, its MAE change comes out below minus that 5% of the time.
STANDARD_DEVIATIONS_AT_95 = 1.645


class EventTown(S.Town):
    """The made-up town, plus ten real event effects in the load."""

    def __init__(self, seed) -> None:
        self.seed = seed
        t, y = S.make_town(seed)
        for jid in EVENTS:
            y = np.round(y + BETA * S.junk(jid, self), 1)
        self.t, self.y = t, y
        onehot = np.eye(7)[S.DOW]
        self.cy = np.concatenate([[0.0], np.cumsum(y)])
        self.cD = np.vstack([np.zeros(7), np.cumsum(onehot, axis=0)])
        centered = pd.Series(y).rolling(7, center=True, min_periods=7).mean().to_numpy()
        gap = np.nan_to_num(y - centered)
        ok = ~np.isnan(centered)
        self.cGap = np.vstack([np.zeros(7), np.cumsum(onehot * (gap * ok)[:, None], axis=0)])
        self.cCnt = np.vstack([np.zeros(7), np.cumsum(onehot * ok[:, None], axis=0)])


def compare(old, new) -> tuple[float, float, bool]:
    """Measure a change: its MAE change, its margin of error, and whether it clears the old 95% bar.

    Parameters
    ----------
    old : numpy.ndarray
        The miss on each scored day before the change.
    new : numpy.ndarray
        The miss on the same days after it.

    Returns
    -------
    tuple[float, float, bool]
        The MAE change (the new MAE minus the old: below zero is better), its margin of
        error at a 95% bar (1.645 standard deviations of the MAE change), and whether it
        clears the old 95% bar: whether the MAE change plus its margin is below zero. A
        change that moves no day's miss has an MAE change of 0 and a margin of 0, and does
        not clear the bar.
    """
    d = new - old
    change = d.mean()
    margin = STANDARD_DEVIATIONS_AT_95 * d.std() / np.sqrt(len(d))
    return change, margin, change + margin < 0


def case_a(worlds=100) -> pd.DataFrame:
    """Case A: ten real small effects, each added alone and then all ten as one bundle.

    Parameters
    ----------
    worlds : int
        How many towns to average over. Each is scored on its own validation year.

    Returns
    -------
    pandas.DataFrame
        Two rows, "one real change" and "ten real, bundled", with the average MAE change,
        the average margin of error, and the share of times it cleared the bar.
    """
    rows = []
    for u in range(worlds):
        w = EventTown(1000 + u)
        base = S.errors(S.BEST, w, S.VAL)
        for jid in EVENTS:
            rows.append(
                ("one real change", *compare(base, S.errors(dict(S.BEST, junk=(jid,)), w, S.VAL)))
            )
        rows.append(
            ("ten real, bundled", *compare(base, S.errors(dict(S.BEST, junk=EVENTS), w, S.VAL)))
        )
    df = pd.DataFrame(rows, columns=["what", "MAE change", "margin of error", "clears"])
    return df.groupby("what", sort=False).mean()


def near_miss_bundle(world, pick_on, first_id, truth_towns) -> tuple[float, float, bool, float]:
    """Collect 10 near-misses, then score the bundle of all 10.

    A near-miss is the best of 7 noise inputs versus the best model, chosen on `pick_on`.
    When picking on the scored year, keep only ones that look better there but don't clear
    the bar. The bundle is scored on the scored year and in truth.
    """
    base_val = S.errors(S.BEST, world, S.VAL)
    base_pick = S.errors(S.BEST, world, pick_on).mean()
    chosen, next_id = [], first_id
    while len(chosen) < 10:
        ids = list(range(next_id, next_id + 7))
        next_id += 7
        scores = [S.errors(dict(S.BEST, junk=(j,)), world, pick_on).mean() for j in ids]
        if min(scores) >= base_pick:
            continue  # nothing looked better: nothing submitted
        j = ids[int(np.argmin(scores))]
        change, margin, clears = compare(base_val, S.errors(dict(S.BEST, junk=(j,)), world, S.VAL))
        if pick_on is S.VAL and (clears or change >= 0):
            continue  # only near-misses: better, but not provably
        chosen.append(j)
    bundle = dict(S.BEST, junk=tuple(chosen))
    change, margin, clears = compare(base_val, S.errors(bundle, world, S.VAL))
    true_change = np.mean(
        [
            S.errors(bundle, t, S.VAL + S.HOLDOUT).mean()
            - S.errors(S.BEST, t, S.VAL + S.HOLDOUT).mean()
            for t in truth_towns
        ]
    )
    return change, margin, clears, float(true_change)


def case_bc(pick_on, worlds=40) -> pd.Series:
    """Cases B and C: ten pure-noise near-misses, bundled.

    Parameters
    ----------
    pick_on : list[pandas.Timestamp]
        The months the pieces are picked on: the scored year (case B) or the practice year
        (case C).
    worlds : int
        How many towns to average over.

    Returns
    -------
    pandas.Series
        The bundle's average MAE change on the scored year, its average margin of error,
        the share of times it cleared the bar, and its average true MAE change.
    """
    truth_towns = [S.Town(3000 + u) for u in range(20)]
    rows = [
        near_miss_bundle(S.Town(2000 + i), pick_on, 10_001 + 1000 * i, truth_towns)
        for i in range(worlds)
    ]
    return pd.DataFrame(
        rows, columns=["MAE change", "margin of error", "clears", "true MAE change"]
    ).mean()


if __name__ == "__main__":
    print("Case A: ten REAL small effects (100 towns, each scored on its own year)")
    print(case_a().round(3).to_string())
    print("\nCase B: ten noise near-misses picked on the scored year, bundled (40 towns)")
    print(case_bc(S.VAL).round(3).to_string())
    print("\nCase C: ten noise inputs picked on the practice year, bundled (40 towns)")
    print(case_bc(S.PRACTICE).round(3).to_string())
    print(
        "\nMWh per day. 'margin of error' = at a 95% bar: "
        f"{STANDARD_DEVIATIONS_AT_95} standard deviations of the MAE change."
    )
    print("'MAE change' = the new MAE minus the old: below zero is better.")
    print("'clears' = the share of towns where the MAE change plus its margin was below zero.")
