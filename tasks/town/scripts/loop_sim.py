"""A simulated batch: 300 research turns, with a random agent standing in for the agent.

The town is made up, so we can measure each model's TRUE error: re-live the same years in
100 parallel towns (same recipe, fresh weather and noise) and average the misses.
That lets us check every "kept" decision against the truth.

    uv run tasks/town/scripts/loop_sim.py            # about 5 minutes
    uv run tasks/town/scripts/loop_sim.py advance    # about 16 minutes

Each prints its summary and saves every turn in the folder it is run from: loop_sim.csv, and
loop_sim_advance.csv for `advance`.

The random agent is dumber than Claude, but the trap is statistical, so it catches any researcher.
Each turn it has one idea and tries 7 versions of it privately, then submits the best
(turn 3 of the real run did exactly this with 7 temperature thresholds). Half its ideas
tweak a setting; half add a new input that sounds useful but is pure noise in this town:
a made-up events calendar or a humidity-like series.

With no argument, every batch is judged on the real town under one as-of date, and four
systems are compared: the old loop, each of its two fixes alone, and both together.

`advance` asks what a try should still count once the as-of date has advanced
(docs/adr/0002). It spends the same 300 ideas in two ways: in one batch, and in 12 batches
of 25 with a one-month advance between them. The 12 batches are run under three rules for
the try count: keep it, reset it, or let old tries fade, which is the loop's rule. They are
then run again with retries: some turns try again an idea that was thrown away under an
older as-of date, which the brief allows. Every seed is judged on a town of its own, so
that no two seeds are judged on the same validation months.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

# This file is tasks/town/scripts/loop_sim.py, so the repo root is three folders up.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "judge"))
# Imported after the path is set: ledger.py lives in the repo root and judge.py in judge/.
# A task's scripts may import the framework. The framework imports nothing from a task.
# The period rule, the reshuffle and the bar are the judge's own functions, not copies of them.
import judge
import ledger
import make_data  # its town() is the recipe: the simulated towns use it, not a copy of it

START_AS_OF = pd.Period("2025-12", "M")  # the as-of date every run starts under: a fresh checkout's
# The town's period lengths until issue #86, which the findings were measured with. Since then
# the town's settings say 24 months of validation, and the judge is a t-test (docs/adr/0006).
LENGTHS = {"holdout_months": 6, "validation_months": 12, "practice_months": 12}


def first_days(days) -> dict[pd.Period, int]:
    """Find where each month starts in a run of days.

    Parameters
    ----------
    days : pd.DatetimeIndex
        A run of days, one after another, starting on the 1st of a month.

    Returns
    -------
    dict[pd.Period, int]
        Each month's first day, as a position in `days`. The month after the last one is here
        too: it is where the last one ends.
    """
    months = pd.period_range(days[0], days[-1], freq="M")
    return {
        month: int(days.searchsorted(month.start_time))
        for month in pd.period_range(months[0], months[-1] + 1, freq="M")
    }


# The first day the real town's generator draws: make_data.py's own first day. A town drawn
# from an earlier day (research_sim.py's) is a town of its own, not the real town stretched back.
BEGAN = "2023-01-01"
# The three years the town began with, and one year of its pretend future: enough months
# for 12 batches with a one-month advance between them.
DAYS = pd.date_range(BEGAN, "2026-12-31", freq="D")
N = len(DAYS)
DOW = DAYS.dayofweek.to_numpy()
MOY = DAYS.month.to_numpy() - 1
FIRST = first_days(DAYS)  # where each month starts in DAYS
# The months of DAYS, written as the data store lists its months: what the judge's periods() is handed.
STORED = [str(month) for month in pd.period_range(DAYS[0], DAYS[-1], freq="M")]


def periods(as_of) -> dict[str, list[pd.Period]]:
    """Ask the judge's periods() for the periods of an as-of date.

    Parameters
    ----------
    as_of : pd.Period
        The as-of date: a month.

    Returns
    -------
    dict[str, list[pd.Period]]
        The months of "training", "practice", "val" and "holdout", oldest first, as the
        judge counts them back from the as-of date. They are months to count with, where
        the judge gives text: a town's `first` is looked up by them.
    """
    found = judge.periods(str(as_of), STORED, **LENGTHS)
    return {name: [pd.Period(month, "M") for month in months] for name, months in found.items()}


# The periods of the as-of date a run starts under. bundle_sim.py scores on them.
PRACTICE, VAL, HOLDOUT = (periods(START_AS_OF)[name] for name in ("practice", "val", "holdout"))


def make_town(seed, later_seed=None, days=DAYS, began=BEGAN) -> tuple[np.ndarray, np.ndarray]:
    """Make a town with make_data.py's recipe, drawn the way make_data.py draws the real one.

    The days from `began` to 2025-12-31 come from one generator, and the days after them
    from a second, as one run to the end of the pretend future. Seeds 7 and 8 make the real
    town, from the default `began`.

    Parameters
    ----------
    seed : int
        The generator for the days up to 2025-12-31.
    later_seed : int, optional
        The generator for the days after them. Left out, it is seed + 1. It is not used
        when `days` ends by 2025-12-31.
    days : pd.DatetimeIndex
        The days to give back, one after another: DAYS, or another run of them.
    began : str
        The first day drawn, as year-month-day: BEGAN, or an earlier day. The same seed
        from another first day is another town. It must be no later than days[0].

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The temperature forecast (C) and the load (MWh) of each day in `days`.
    """
    # the same two runs of days as make() in make_data.py draws
    began_with = pd.date_range(began, "2025-12-31", freq="D")
    first, spell = make_data.town(began_with, np.random.default_rng(seed))
    drawn = [first]
    if days[-1] > began_with[-1]:  # the pretend future is drawn only when it is needed
        future = pd.date_range("2026-01-01", "2042-12-31", freq="D")
        later, _ = make_data.town(
            future, np.random.default_rng(seed + 1 if later_seed is None else later_seed), spell
        )
        drawn.append(later)
    skip = (days[0] - began_with[0]).days  # the days drawn before the first one wanted
    wanted = pd.concat(drawn).iloc[skip : skip + len(days)]
    return wanted.temp_forecast.to_numpy(), wanted.load.to_numpy()


class Town:
    """One town's days: its forecast temperatures (t) and loads (y), by default over DAYS.

    The other fields are its calendar and running totals of the loads, kept so that a model
    can be scored on any stretch of days without adding them up again.
    """

    def __init__(self, seed, later_seed=None, days=DAYS, began=BEGAN) -> None:
        self.seed = seed
        self.set_calendar(days, began)
        self.set_weather_and_load(*make_town(seed, later_seed, days, began))

    def set_calendar(self, days, began=BEGAN) -> None:
        """Set the town's days: the weekday and month of each, and where each month starts.

        Parameters
        ----------
        days : pd.DatetimeIndex
            The town's days, one after another, starting on the 1st of a month.
        began : str
            The first day drawn, as in make_town(). The made-up inputs are drawn from it too.
        """
        self.days, self.n = days, len(days)
        self.skip = (days[0] - pd.Timestamp(began)).days  # the days drawn before the first
        self.dow = days.dayofweek.to_numpy()
        self.moy = days.month.to_numpy() - 1
        self.first = first_days(days)

    def set_weather_and_load(self, t, y) -> None:
        """Set the forecast temperatures and the loads, and the running totals of the loads.

        Parameters
        ----------
        t : np.ndarray
            The temperature forecast of each of the town's days (C).
        y : np.ndarray
            The load of each day (MWh).
        """
        self.t, self.y = t, y
        onehot = np.eye(7)[self.dow]
        self.cy = np.concatenate([[0.0], np.cumsum(self.y)])
        self.cD = np.vstack([np.zeros(7), np.cumsum(onehot, axis=0)])
        centered = pd.Series(self.y).rolling(7, center=True, min_periods=7).mean().to_numpy()
        gap = np.nan_to_num(self.y - centered)
        ok = ~np.isnan(centered)
        self.cGap = np.vstack([np.zeros(7), np.cumsum(onehot * (gap * ok)[:, None], axis=0)])
        self.cCnt = np.vstack([np.zeros(7), np.cumsum(onehot * ok[:, None], axis=0)])


JUNK = {}


def junk(jid, town) -> np.ndarray:
    """A made-up input with no link to the load.

    Even ids: an events calendar (10% of days). Odd ids: a slow, humidity-like series.
    Every parallel town gets its own fresh draw, one value for each of its days. Like the
    weather, it is drawn from the town's first drawn day, so a day's value does not depend
    on which of the days a town keeps.
    """
    key = (jid, town.seed, town.skip, town.n)
    if key not in JUNK:
        rng = np.random.default_rng([jid, town.seed])
        drawn = town.skip + town.n
        if jid % 2 == 0:
            values = (rng.random(drawn) < 0.1).astype(float)
        else:
            values = lfilter([np.sqrt(1 - 0.95**2)], [1, -0.95], rng.normal(size=drawn))
        JUNK[key] = values[town.skip :]
    return JUNK[key]


def dow_offsets(town, h0, s) -> np.ndarray:
    """How far each weekday sits from its centred week, averaged over the history (as in turn 2)."""
    a, b = h0 + 3, s - 3
    sums, cnts = town.cGap[b] - town.cGap[a], town.cCnt[b] - town.cCnt[a]
    return np.where(cnts > 0, sums / np.maximum(cnts, 1), 0.0)


def month_effects(resid, idx, moy) -> np.ndarray:
    """The average leftover miss in each of the 12 calendar months (0 for a month with no days).

    Parameters
    ----------
    resid : numpy.ndarray
        What the fitted model still missed on each training day.
    idx : numpy.ndarray
        Which day each of those misses belongs to.
    moy : numpy.ndarray
        The calendar month of each of the town's days, 0 for January.
    """
    sums = np.bincount(moy[idx], weights=resid, minlength=12)
    cnts = np.bincount(moy[idx], minlength=12)
    return np.where(cnts > 0, sums / np.maximum(cnts, 1), 0.0)


def run_month(p, town, F, cF, h0, s, e) -> np.ndarray:
    """Fit a model on the days before one month and guess that month's loads.

    Parameters
    ----------
    p : dict
        The model's settings, such as TODAY or BEST.
    town : Town
        The town to fit and guess in.
    F : numpy.ndarray
        The model's inputs, one row per day: heating, cooling and any extra inputs.
    cF : numpy.ndarray
        The running totals of F.
    h0 : int
        The first day of the history the model may fit on.
    s : int
        The first day of the month.
    e : int
        The day after the month's last.

    Returns
    -------
    numpy.ndarray
        The guessed load for each day of the month.
    """
    j = np.arange(s, e)
    if p["mode"] == "anchored":  # last week's level + weekday + change in inputs (turn 2's model)
        w = p["win"]
        off = dow_offsets(town, h0, s) if p["dow"] else np.zeros(7)
        i = np.arange(h0 + w, s)

        def level(k: np.ndarray) -> np.ndarray:
            return (town.cy[k] - town.cy[k - w]) / w - ((town.cD[k] - town.cD[k - w]) / w) @ off

        def change(k: np.ndarray) -> np.ndarray:
            return F[k] - (cF[k] - cF[k - w]) / w

        X, target = change(i), town.y[i] - off[town.dow[i]] - level(i)
        coef = np.linalg.lstsq(X, target, rcond=None)[0] if len(i) > 30 else np.zeros(F.shape[1])
        used = coef.copy()
        used[:2] *= p["shrink"]
        pred = level(j) + off[town.dow[j]] + change(j) @ used
        resid = target - X @ coef
    else:  # absolute: load straight from temperature, weekday and any extra inputs
        i = np.arange(h0, s)

        def design(k: np.ndarray) -> np.ndarray:
            return np.column_stack(
                [np.ones(len(k)), F[k]] + ([np.eye(7)[town.dow[k]][:, 1:]] if p["dow"] else [])
            )

        Z = design(i)
        coef = np.linalg.lstsq(Z, town.y[i], rcond=None)[0]
        used = coef.copy()
        used[1:3] *= p["shrink"]
        pred = design(j) @ used
        resid = town.y[i] - Z @ coef
    if p["moy"]:
        pred = pred + month_effects(resid, i, town.moy)[town.moy[j]]
    return pred


def lagged(x, k) -> np.ndarray:
    """Shift a daily series k days later: each day gets the value of k days before.

    The first k days, which have no day that far back, get the first day's value.

    Parameters
    ----------
    x : numpy.ndarray
        One value per day.
    k : int
        How many days back, at least 1.

    Returns
    -------
    numpy.ndarray
        As long as x.
    """
    return np.concatenate([np.full(k, x[0]), x[:-k]])


def inputs(p, town) -> np.ndarray:
    """Work out a model's inputs on each of a town's days.

    They are the heating and cooling degrees of the day's forecast (how far it is below the
    model's th and above its tc), then the same degrees of the forecast k days back for each
    k in the model's "lags", if it has any, then its made-up inputs. A forecast k days back
    was known before the day was predicted.

    Parameters
    ----------
    p : dict
        The model's settings.
    town : Town
        The town.

    Returns
    -------
    numpy.ndarray
        One row per day and one column per input.
    """
    columns = [np.maximum(p["th"] - town.t, 0), np.maximum(town.t - p["tc"], 0)]
    for k in p.get("lags", ()):
        before = lagged(town.t, k)
        columns += [np.maximum(p["th"] - before, 0), np.maximum(before - p["tc"], 0)]
    return np.column_stack(columns + [junk(jid, town) for jid in p["junk"]])


def predictions(p, town, month_list) -> np.ndarray:
    """Walk forward a month at a time, exactly like the judge, and guess each day's load.

    It walks under the town's reveal lag of 1 and no other: each day's load is known before
    the next day is guessed.

    Parameters
    ----------
    p : dict
        The model's settings.
    town : Town
        The town.
    month_list : list[pd.Period]
        The months to guess, oldest first.

    Returns
    -------
    np.ndarray
        The guessed load (MWh) of each of their days, oldest first.
    """
    F = inputs(p, town)
    cF = np.vstack([np.zeros(F.shape[1]), np.cumsum(F, axis=0)])
    out = []
    for m in month_list:
        s, e = town.first[m], town.first[m + 1]
        h0 = 0 if p["hist"] >= 99 else town.first.get(m - p["hist"], 0)
        out.append(run_month(p, town, F, cF, h0, s, e))
    return np.concatenate(out)


def month_days(town, month_list) -> np.ndarray:
    """Find these months' days in a town's days.

    Parameters
    ----------
    town : Town
        The town.
    month_list : list[pd.Period]
        The months, oldest first.

    Returns
    -------
    np.ndarray
        The position of each of their days in the town's days, oldest first.
    """
    return np.concatenate([np.arange(town.first[m], town.first[m + 1]) for m in month_list])


def errors(p, town, month_list) -> np.ndarray:
    """Walk forward a month at a time, exactly like the judge, and measure each day's miss.

    Parameters
    ----------
    p : dict
        The model's settings.
    town : Town
        The town.
    month_list : list[pd.Period]
        The months to score, oldest first.

    Returns
    -------
    np.ndarray
        The absolute error (MWh) of each of their days, oldest first.
    """
    return np.abs(town.y[month_days(town, month_list)] - predictions(p, town, month_list))


def answer_key_errors(town, month_list) -> np.ndarray:
    """Each day's miss, over these months, of the recipe that made the data."""
    idx = month_days(town, month_list)
    t = town.t[idx]
    weekend = np.select([town.dow[idx] == 5, town.dow[idx] == 6], [-8.0, -12.0], 0.0)
    return np.abs(
        town.y[idx] - (100 + 1.8 * np.maximum(0, 16 - t) + 2.5 * np.maximum(0, t - 22) + weekend)
    )


# ---------------- the judge's keep rules ----------------
DAY_PICKS = np.random.default_rng(0).integers(0, 365, size=(1000, 365))  # the old judge.py


def keep_by_days(old, new, number) -> tuple[bool, float]:
    """The old rule: re-deal single days 1,000 times; keep if the candidate wins 95%.

    The bar is the same whatever number the idea is judged as.
    """
    share = float((new[DAY_PICKS].mean(1) < old[DAY_PICKS].mean(1)).mean())
    return share >= 0.95, share


def keep_by_weeks(old, new, number) -> tuple[bool, float]:
    """The judge's rule until issue #86: re-deal whole weeks; keep if the idea wins bar(number).

    Both the re-deal and the bar are the judge's own functions. Today's judge uses the re-deal
    on the practice period only, and a t-test for the verdict (docs/adr/0006).

    Parameters
    ----------
    old : np.ndarray
        The champion's daily misses on the validation period.
    new : np.ndarray
        The idea's daily misses on the same days.
    number : float
        The number the idea is judged as: the try count plus one.

    Returns
    -------
    tuple[bool, float]
        Whether the idea is kept, and the share of re-deals it won.
    """
    share = judge.win_share(old, new)
    return share >= judge.bar(number), share


# Three rules for what a try still counts once the as-of date has advanced.
COUNT_RULES = ["keep the count", "reset the count", "tries fade"]


def try_count(judged, advanced, count_rule) -> float:
    """Count the tries so far, under one of the three rules.

    Parameters
    ----------
    judged : list[int]
        One number per try: how many months the as-of date had advanced when it was judged.
    advanced : int
        How many months the as-of date has advanced by now.
    count_rule : str
        One of COUNT_RULES.

    Returns
    -------
    float
        The try count. The next idea is judged as number try count + 1.
    """
    months_since = [advanced - then for then in judged]
    counts = {
        "keep the count": len(judged),  # a try counts 1 for good
        # only the tries judged under the current as-of date count
        "reset the count": months_since.count(0),
        # a try counts for the share of the months it was judged on that are still in the
        # validation period: the loop's rule, and the loop's own function for it
        "tries fade": ledger.faded_count(months_since, LENGTHS["validation_months"]),
    }
    return counts[count_rule]


# ---------------- the random agent ----------------
# turn 2
TODAY = dict(
    mode="anchored", th=18.0, tc=18.0, win=7, hist=99, shrink=1.0, dow=True, moy=False, junk=()
)
BEST = dict(TODAY, mode="absolute", th=16.0, tc=22.0)  # about as good as this kind of model gets
SETTINGS = ["mode", "th", "tc", "win", "hist", "shrink", "dow", "moy"]


def propose(p, idea, rng, fresh_ids) -> list[dict]:
    """The versions of one idea that the random agent tries privately: up to 7.

    Parameters
    ----------
    p : dict
        The champion's settings.
    idea : str
        "new input", or the name of the setting to change (one of SETTINGS).
    rng : numpy.random.Generator
        Where the random tweaks come from.
    fresh_ids : Iterator[int]
        Ids for noise inputs no earlier turn has used.

    Returns
    -------
    list[dict]
        One settings dict per version.
    """
    if idea == "new input":
        return [dict(p, junk=p["junk"] + (next(fresh_ids),)) for _ in range(7)]
    if idea == "mode":
        flipped = dict(p, mode="absolute" if p["mode"] == "anchored" else "anchored")
        out = [flipped]
        for _ in range(6):
            th = rng.uniform(8, 24)
            out.append(dict(flipped, th=round(th, 1), tc=round(rng.uniform(max(th, 12), 30), 1)))
        return out
    if idea == "th":
        return [
            dict(p, th=round(float(np.clip(p["th"] + rng.normal(0, 2.5), 8, p["tc"])), 1))
            for _ in range(7)
        ]
    if idea == "tc":
        return [
            dict(p, tc=round(float(np.clip(p["tc"] + rng.normal(0, 2.5), p["th"], 30)), 1))
            for _ in range(7)
        ]
    if idea == "shrink":
        return [
            dict(p, shrink=round(float(np.clip(p["shrink"] + rng.normal(0, 0.1), 0.5, 1.5)), 2))
            for _ in range(7)
        ]
    if idea == "win":
        return [
            dict(p, win=int(w))
            for w in rng.choice([w for w in range(3, 29) if w != p["win"]], 7, replace=False)
        ]
    if idea == "hist":
        return [dict(p, hist=h) for h in [6, 9, 12, 18, 99] if h != p["hist"]]
    return [dict(p, **{idea: not p[idea]})]  # dow, moy: flip


def what_changed(old, new) -> dict:
    """Work out what an idea changed in the champion, so the idea can be tried again later.

    Parameters
    ----------
    old : dict
        The champion the idea was tried on.
    new : dict
        The idea: the champion with its change made.

    Returns
    -------
    dict
        The settings the idea set, by name, and under "junk" the made-up inputs it added.
    """
    return {
        **{s: new[s] for s in SETTINGS if new[s] != old[s]},
        "junk": new["junk"][len(old["junk"]) :],
    }


def with_change(p, changed) -> dict:
    """Make an earlier idea's change again, to today's champion.

    Parameters
    ----------
    p : dict
        Today's champion.
    changed : dict
        What the idea changed, as what_changed() gives it.

    Returns
    -------
    dict
        The champion with those settings set, and those made-up inputs added if it lacks them.
    """
    return {
        **p,
        **changed,
        "junk": p["junk"] + tuple(jid for jid in changed["junk"] if jid not in p["junk"]),
    }


class Simulation:
    """The made-up town, the parallel towns that give the truth, and every score measured so far."""

    def __init__(self, universes=100) -> None:
        # the real town: the one a run is judged on, unless judge_on() names another
        self.town = Town(7)
        # The parallel towns, where truth is measured. Each gets a second generator that no other
        # town uses: left to seed + 1, it would be the generator of the next town's first days.
        self.multiverse = [Town(1000 + u, 2000 + u) for u in range(universes)]
        self.cache = {}

    def score(self, p, period, as_of=START_AS_OF) -> np.ndarray:
        """Score a model on one period of the town the run is judged on.

        Each score is worked out once and remembered.

        Parameters
        ----------
        p : dict
            The model.
        period : str
            "practice", "val" or "holdout".
        as_of : pd.Period
            The as-of date the periods are counted back from.

        Returns
        -------
        np.ndarray
            The model's miss on each day of the period.
        """
        key = (tuple(sorted(p.items())), period, as_of)
        if key not in self.cache:
            self.cache[key] = errors(p, self.town, periods(as_of)[period])
        return self.cache[key]

    def truth(self, p, as_of=START_AS_OF) -> float:
        """Measure a model's true error. Each truth is worked out once and remembered.

        Parameters
        ----------
        p : dict
            The model.
        as_of : pd.Period
            The as-of date the periods are counted back from.

        Returns
        -------
        float
            The model's average miss over the validation and holdout periods together, in the
            parallel towns.
        """
        key = (tuple(sorted(p.items())), "truth", as_of)
        if key not in self.cache:
            months = periods(as_of)
            self.cache[key] = float(
                np.mean(
                    [
                        errors(p, t, months["val"] + months["holdout"]).mean()
                        for t in self.multiverse
                    ]
                )
            )
        return self.cache[key]

    def judge_on(self, town) -> None:
        """Judge the runs that follow on another town.

        The scores so far were the last town's, so they are forgotten. The truths stay,
        because the parallel towns stay.

        Parameters
        ----------
        town : Town
            The town whose practice, validation and holdout periods the next runs are scored on.
        """
        self.town = town
        self.cache = {
            (model, what, as_of): score
            for (model, what, as_of), score in self.cache.items()
            if what == "truth"
        }

    def run(
        self,
        start,
        private,
        rule,
        seed,
        new_input_share=0.5,
        turns=300,
        batches=1,
        count_rule="tries fade",
        retry_share=0.0,
        first_id=0,
    ) -> pd.DataFrame:
        """Simulate a run of ideas: one batch, or several batches with a one-month advance between them.

        Parameters
        ----------
        start : dict
            The model the run starts from.
        private : str
            The period the random agent tests on before submitting: "val" (the old loop) or "practice".
        rule : Callable
            keep_by_days (the old loop) or keep_by_weeks (the judge's rule).
        seed : int
            The seed of the random agent's choices.
        new_input_share : float
            The share of new ideas that add a made-up input. The rest tweak a setting.
        turns : int
            How many ideas the run has.
        batches : int
            The turns are split evenly over this many batches. The as-of date advances one
            month between two batches, so every period moves on a month.
        count_rule : str
            What a try from an earlier batch still counts: one of COUNT_RULES. With one
            batch the three rules agree.
        retry_share : float
            After an advance, the share of turns that are retries: they try again, as it
            was, an idea thrown away under an older as-of date. Such an idea is tried once
            per as-of date.
        first_id : int
            The id of the run's first made-up input. Runs with different ids get different inputs.

        Returns
        -------
        pd.DataFrame
            One row per turn. Every "truth" in it is measured under the run's last as-of
            date, so a run's truths can be compared with each other.
        """
        JUNK.clear()
        # Forget the scores of models with a made-up input (the next run makes its own), and
        # every list of daily misses under a later as-of date (few models come up there twice).
        self.cache = {
            (model, what, as_of): score
            for (model, what, as_of), score in self.cache.items()
            if not dict(model)["junk"] and (what == "truth" or as_of == START_AS_OF)
        }
        rng = np.random.default_rng(seed)
        fresh_ids = itertools.count(first_id)
        last = START_AS_OF + batches - 1  # the as-of date of the last batch
        champ, judged, thrown, rows = start, [], [], []
        for turn in range(1, turns + 1):
            # how many months the as-of date has advanced so far
            advanced = (turn - 1) // (turns // batches)
            as_of = START_AS_OF + advanced

            # the turn's idea: a retry of a thrown-away idea, or a new idea in up to 7 versions
            again = None  # the thrown-away idea this turn tries again, if it is a retry
            # not tried yet under this as-of date
            waiting = [old for old in thrown if old["tried"] < advanced]
            if retry_share and waiting and rng.random() < retry_share:
                idea, again = "retry", waiting[rng.integers(len(waiting))]
                again["tried"] = advanced
                variants = [with_change(champ, again["change"])]
            else:
                if rng.random() < new_input_share:
                    idea = "new input"
                else:
                    idea = str(
                        rng.choice(
                            [
                                s
                                for s in SETTINGS
                                if not (s == "win" and champ["mode"] == "absolute")
                            ]
                        )
                    )
                variants = propose(champ, idea, rng, fresh_ids)

            # the random agent tests the versions privately, and submits the best if it beats the champion there
            private_maes = [self.score(v, private, as_of).mean() for v in variants]
            best = variants[int(np.argmin(private_maes))]
            submitted = kept = False
            share = truth_change = val_change = np.nan
            if min(private_maes) < self.score(champ, private, as_of).mean():
                # the judge: the idea is judged as number try count + 1, and its bar follows from that
                submitted = True
                number = try_count(judged, advanced, count_rule) + 1
                judged.append(advanced)
                kept, share = rule(
                    self.score(champ, "val", as_of), self.score(best, "val", as_of), number
                )
                if kept:
                    truth_change = self.truth(best, last) - self.truth(champ, last)
                    val_change = (
                        self.score(best, "val", as_of).mean()
                        - self.score(champ, "val", as_of).mean()
                    )
                    champ = best
                    if again:
                        thrown.remove(again)
                elif not again:
                    thrown.append({"change": what_changed(champ, best), "tried": advanced})
            rows.append(
                dict(
                    turn=turn,
                    idea=idea,
                    submitted=submitted,
                    kept=kept,
                    win_share=share,
                    truth_change=truth_change,
                    val=self.score(champ, "val", as_of).mean(),
                    holdout=self.score(champ, "holdout", as_of).mean(),
                    truth=self.truth(champ, last),
                    inputs=len(champ["junk"]),
                    champion=str(champ),
                    as_of=str(as_of),
                    val_change=val_change,
                    tries=try_count(judged, advanced, count_rule),
                )
            )
        return pd.DataFrame(rows)


SYSTEMS = {
    "old loop": ("val", keep_by_days),
    "hide answers only": ("practice", keep_by_days),
    "stricter judge only": ("val", keep_by_weeks),
    "both fixes": ("practice", keep_by_weeks),
}
SCENARIOS = {
    "from today's model": TODAY,
    "from the best model": BEST,
}

SEEDS = 30  # in `advance`, each kind of run is simulated this many times, each time on a town of its own
BATCHES = 12  # there, the 300 ideas are spread over this many batches, a one-month advance apart
RETRY_SHARE = (
    0.3  # in the runs with retries: after an advance, 3 turns in 10 try a thrown-away idea again
)
# The runs `advance` compares, each of 300 ideas, and the settings Simulation.run() gets for them.
RUNS = {"one batch of 300, no advance": dict()}
RUNS |= {
    f"12 batches of 25, {rule}": dict(batches=BATCHES, count_rule=rule) for rule in COUNT_RULES
}
RUNS |= {
    f"with retries, {rule}": dict(batches=BATCHES, count_rule=rule, retry_share=RETRY_SHARE)
    for rule in COUNT_RULES
}


def compare_systems(sim) -> None:
    """Simulate every batch on the real town, under one as-of date, and print what was kept.

    The batches are run for the old loop, each of its two fixes alone, and both together.
    Every turn is saved in loop_sim.csv.

    Parameters
    ----------
    sim : Simulation
        The simulation the batches are run in.
    """
    key_truth = float(np.mean([answer_key_errors(t, VAL + HOLDOUT).mean() for t in sim.multiverse]))
    print(
        f"answer key: validation {answer_key_errors(sim.town, VAL).mean():.3f}  "
        f"holdout {answer_key_errors(sim.town, HOLDOUT).mean():.3f}  truth {key_truth:.3f}"
    )
    batches = []
    for scenario, start in SCENARIOS.items():
        start_val, start_truth = sim.score(start, "val").mean(), sim.truth(start)
        print(
            f"\n{scenario}: start validation {start_val:.3f}  "
            f"holdout {sim.score(start, 'holdout').mean():.3f}  truth {start_truth:.3f}"
        )
        for name, (private, rule) in SYSTEMS.items():
            for seed in range(10):
                df = sim.run(start, private, rule, seed)
                df["scenario"], df["system"], df["seed"] = scenario, name, seed
                df["ledger_change"] = df.val - start_val
                df["true_change"] = df.truth - start_truth
                batches.append(df)
        part = pd.concat([n for n in batches if n.scenario.iloc[0] == scenario])
        end, keeps = part[part.turn == 300], part[part.kept]
        print(
            pd.DataFrame(
                {
                    "kept": keeps.groupby("system").size().reindex(list(SYSTEMS), fill_value=0)
                    / 10,
                    "noise inputs kept": end.groupby("system").inputs.mean(),
                    "false positives": keeps[keeps.truth_change >= 0]
                    .groupby("system")
                    .size()
                    .reindex(list(SYSTEMS), fill_value=0)
                    / 10,
                    "ledger change": end.groupby("system").ledger_change.mean(),
                    "true change": end.groupby("system").true_change.mean(),
                    "final holdout": end.groupby("system").holdout.mean(),
                }
            )
            .reindex(list(SYSTEMS))
            .round(3)
            .to_string()
        )
    pd.concat(batches).to_csv("loop_sim.csv", index=False)
    print(
        "\nAverages over 10 batches of 300 turns each. MWh per day; change = the MAE change"
        " (the new MAE minus the starting one): below zero is better."
    )
    print("'false positives' = kept changes that did not make the true error smaller.")


def compare_counts(sim) -> None:
    """Spend the same 300 ideas in one batch and in 12 batches with advances, and print what was kept.

    The 12 batches are run under the three rules for the try count, without and with retries.
    Both of the random agent's fixes are on. Every turn is saved in loop_sim_advance.csv.

    Parameters
    ----------
    sim : Simulation
        The simulation the runs are made in.
    """
    runs = []
    for scenario, start in SCENARIOS.items():
        summary = []
        for seed in range(SEEDS):
            # Every seed gets a town of its own to be judged on, and made-up inputs of its own,
            # so the seeds are separate experiments: none is judged on another's months.
            sim.judge_on(Town(4000 + seed, 5000 + seed))
            for name, run in RUNS.items():
                df = sim.run(start, "practice", keep_by_weeks, seed, first_id=10_000 * seed, **run)
                df["scenario"], df["run"], df["seed"] = scenario, name, seed
                runs.append(df)
                keeps = df[df.kept]
                summary.append(
                    {
                        "run": name,
                        "judged": df.submitted.sum(),
                        "kept": len(keeps),
                        "false positives": (keeps.truth_change >= 0).sum(),
                        "ledger change": keeps.val_change.sum(),
                        "true change": keeps.truth_change.sum(),
                        "bar at the end": 100 * judge.bar(df.tries.iloc[-1] + 1),
                    }
                )
        print(f"\n{scenario}")
        print(pd.DataFrame(summary).groupby("run", sort=False).mean().round(3).to_string())
    pd.concat(runs).to_csv("loop_sim_advance.csv", index=False)
    print(f"\nAverages over {SEEDS} runs of 300 ideas each, every run judged on a town of its own.")
    print("MWh per day; change = an MAE change (the new MAE minus the old): below zero is better.")
    print(
        "'judged' = ideas that reached the judge. 'false positives' = kept changes that did not make the true error smaller."
    )
    print(
        "From the best model, read 'kept': it is taken to be as good as this kind of model gets, so every keep is a false positive."
    )
    print(
        "'ledger change' = the MAE changes of the kept ideas on the validation period they were judged on, added up."
    )
    print(
        "'true change' = the same ideas' MAE changes in the 100 parallel towns, on the months of the run's last as-of date."
    )
    print("'bar at the end' = the share of reshuffles (%) the 301st idea would have to win.")


if __name__ == "__main__":
    if not sys.argv[1:]:
        compare_systems(Simulation())
    elif sys.argv[1:] == ["advance"]:
        compare_counts(Simulation())
    else:
        sys.exit("Run it with no argument, or with `advance`: see the top of this file.")
