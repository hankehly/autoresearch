"""Simulate the research loop over thousands of turns, and check every decision against the truth.

loop_sim.py simulates the loop as it was before #60. This file simulates three research
strategies on a made-up town, with loop_sim.py's random agent standing in for the agent:

- accumulation (today's loop, docs/adr/0005): each turn starts from the challenger. The
  random agent's best version on practice, the candidate, replaces the challenger when its practice
  win share against the challenger reaches challenge_pct. Every confirm_every turns the
  challenger is confirmed against the champion on validation, by production's rules.
- accumulation-with-reset: the same, except that a challenger thrown away at a confirmation
  is replaced by a copy of the champion. A refused confirmation leaves it as it is.
- direct (the real loop before #60): each turn starts from the champion. A candidate whose
  practice win share against the champion reaches DIRECT_GATE_PCT (90%, whatever
  challenge_pct is) is judged on validation at once, and each judgement is a try. A candidate identical to one already judged is refused,
  using no try: the old brief's rule 2, which the agent obeyed and the framework never
  enforced.

Every turn's candidate is measured against the model it was compared with in parallel towns
(the same recipe, fresh weather and noise), and so is every confirmation, so each decision
can be called a true or false positive or negative. The simulator chooses no settings.

    uv run tasks/town/scripts/research_sim.py run --out FOLDER [options]   # a batch of runs
    uv run tasks/town/scripts/research_sim.py lags                         # the lags' true effects

`run --help` lists the options. A batch writes config.json, turns.csv, checkpoints.csv and
confirmations.csv into FOLDER, which must not hold results already, and runtime.csv, the
one file that differs between two runs of the same command. docs/how-it-works.md has the
columns, the seeds and the limits.
"""

import argparse
import hashlib
import itertools
import json
import multiprocessing
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# This file is tasks/town/scripts/research_sim.py, so the repo root is three folders up.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "judge"))
# Imported after the path is set. The gate, the bar, the periods and the try count are the
# framework's own functions, and the town, the walk and the random agent are loop_sim.py's.
import judge
import ledger
import loop_sim as S
import settings

ROOT = Path(__file__).resolve().parents[3]
TASK = Path(__file__).resolve().parents[1]  # the town's folder, whose task.toml gives the defaults
ACCUMULATION, DIRECT = "accumulation", "direct"
ACCUMULATION_WITH_RESET = "accumulation-with-reset"
STRATEGIES = [ACCUMULATION, ACCUMULATION_WITH_RESET, DIRECT]

# The gate's verdicts, in turns.csv
NEW_CHALLENGER = "new challenger"  # the candidate replaced the challenger
TO_JUDGE = "to the judge"  # direct: the candidate went to the judge
DROPPED = "dropped on practice"
NO_CHANGE = "no change"  # the candidate is the model the turn started from

# Confirmations, in confirmations.csv
STARTED, SKIPPED = "started", "skipped"
KEPT, THROWN = "KEPT", "thrown away"
REFUSE_SAME = "the challenger is the champion"
REFUSE_PAIR = "this pair was already confirmed"
REFUSE_JUDGED = "this candidate was already judged"

# True verdicts on a paired true MAE change, and the outcomes of a decision
BETTER, WORSE = "truly better", "truly worse"
CLOSE, EQUIVALENT = "too close to call", "equivalent"
TRUE_POSITIVE, FALSE_NEGATIVE = "true positive", "false negative"
FALSE_POSITIVE, TRUE_NEGATIVE = "false positive", "true negative"
# What checkpoints.csv counts, for the gate and for confirmations: the four outcomes, too
# close to call, and equivalent (which is counted again within false positive or true negative)
COUNTED = [TRUE_POSITIVE, FALSE_NEGATIVE, FALSE_POSITIVE, TRUE_NEGATIVE, CLOSE, EQUIVALENT]
# Their columns in checkpoints.csv, by stage and what is counted: "gate_true_positive", ...
COUNT_COLUMNS = {
    (stage, kind): f"{stage}_{kind.replace(' ', '_')}"
    for stage in ("gate", "confirmation")
    for kind in COUNTED
}

# The truth is measured on two periods (truth_periods()), and on both together
PERIODS = ["val", "holdout", "both"]
DIRECT_GATE_PCT = 90  # the direct strategy's practice gate: fixed, as in the loop before #60
STANDARD_ERRORS = 2  # a true verdict's rule of thumb: beyond 2 paired standard errors
# The columns of a row from compared(), and of confirmations.csv after the run's key, written
# out so that a batch with no confirmation still writes the file's header
TRUE_COLUMNS = [f"{kind}_{period}" for period in PERIODS for kind in ("true_change", "se")]
CONFIRMATION_COLUMNS = [
    *["turn", "challenger", "champion", "status", "refusal"],
    *["try_number", "bar_pct", "win_pct", "verdict"],
    *TRUE_COLUMNS,
    *["true_verdict", "practice_change", "generalization_gap", "true_outcome"],
]
KEY_COLUMNS = ["strategy", "baseline", "seed"]  # a run's key, the first columns of each table

AS_OF = S.START_AS_OF  # one as-of date per run
ORIGIN = "2016-01-01"  # every town is drawn from this day on, so a day's weather never depends on the period lengths
# The truth is measured on the same months in every run, whatever the run's own lengths: the
# default validation and holdout lengths, counted back from the as-of date. So a longer
# validation period cannot change a model's true MAE by itself.
TRUTH_LENGTHS = {"val": 12, "holdout": 6}
# The parallel towns start this long before those months (the default training and practice
# lengths, 24 + 12), for the same reason: a model is measured with the same history in every run.
TRUTH_HISTORY_MONTHS = 36
TRAINING_MONTHS = 24  # the default length of the training period: the months before practice
RESEARCH_TOWN = 3000  # the research town of the run with seed s is drawn from generator 3000 + s
# The banks of parallel towns: town u is drawn from generator first + u (the days after
# 2025-12, should a run ever need them, from later + u). A verification bank checks one choice,
# once: the first was used for issue #71, on 2026-12-31, and the second for issue #74, on
# 2027-01-01. They are kept so that their checks can be run again. A later choice needs a new one.
BANKS = {
    "development": (1000, 2000),
    "verification": (5000, 6000),
    "verification-2": (7000, 8000),
}
# Tells the random agent's generators apart from any other drawn from the same seed
RANDOM_AGENT = 1
NEW_INPUT_SHARE = 0.5  # half the random agent's ideas add a made-up input, as in loop_sim.py
LAGS = (1, 2, 3)  # the lagged heating and cooling degrees the random agent can add or take away
IDEAS = [*S.SETTINGS, *(f"lag {k}" for k in LAGS)]  # each picked as often as any other

WEAK = dict(S.TODAY, lags=())  # improvement-rich: turn 2's model
# Improvement-scarce: about as good as this kind of model gets, plus lag 1. `lags` measured
# each lag as truly better from BEST on the development bank, but once lag 1 is in, lag 2 or
# 3 is too close to call, and both together truly worse (docs/how-it-works.md).
STRONG = dict(S.BEST, lags=(1,))
BASELINES = {"weak": WEAK, "strong": STRONG}

RESULTS = ["config.json", "turns.csv", "checkpoints.csv", "confirmations.csv", "runtime.csv"]


# ---------------- the decisions: plain functions of loss arrays and names ----------------


def gate(old, new, challenge_pct) -> tuple[bool, float]:
    """Decide the practice gate: whether the candidate's practice win share reaches challenge_pct.

    It is the loop's own test: the judge's win_share(), in % rounded to two decimals as the
    judge reports it, against the task's challenge_pct.

    Parameters
    ----------
    old : np.ndarray
        The daily errors, on practice, of the model the candidate is compared with.
    new : np.ndarray
        The candidate's, on the same days.
    challenge_pct : float
        The win share, in %, the candidate must reach.

    Returns
    -------
    tuple[bool, float]
        Whether it passed, and its win share in %.
    """
    win_pct = round(100 * judge.win_share(old, new), 2)
    return win_pct >= challenge_pct, win_pct


def judge_validation(old, new, number) -> tuple[bool, float, float]:
    """Give the verdict of the judge until issue #86: whether the win share reaches the level.

    Today's judge is a t-test on 6 blocks (docs/adr/0006). Findings 11 and 12 were measured
    with this one.

    Parameters
    ----------
    old : np.ndarray
        The champion's daily errors on the research town's validation period.
    new : np.ndarray
        The challenger's (direct: the candidate's), on the same days.
    number : float
        The number it is judged as: the try count, this try included (judge.bar()).

    Returns
    -------
    tuple[bool, float, float]
        Whether it is kept, its win share in %, and the confidence level in %.
    """
    share, must_win = judge.win_share(old, new), judge.bar(number)
    return share >= must_win, round(100 * share, 2), round(100 * must_win, 2)


def confirmation_due(turn, confirm_every) -> bool:
    """Say whether a confirmation is due after a turn.

    Parameters
    ----------
    turn : int
        The turn, from 1.
    confirm_every : int
        The turns between two confirmations. 0 turns confirmations off.

    Returns
    -------
    bool
        True after every confirm_every-th turn, and never when confirm_every is 0.
    """
    return bool(confirm_every) and turn % confirm_every == 0


def confirmation_refusal(challenger, champion, confirmed) -> str | None:
    """Production's refusals of a confirmation, which use no try.

    Parameters
    ----------
    challenger : str
        The challenger's model ID.
    champion : str
        The champion's.
    confirmed : set[tuple[str, str]]
        Every (challenger, champion) pair already confirmed under this as-of date.

    Returns
    -------
    str | None
        Why it is refused, or None if it goes ahead.
    """
    if challenger == champion:
        return REFUSE_SAME
    if (challenger, champion) in confirmed:
        return REFUSE_PAIR
    return None


def judged_refusal(candidate, judged) -> str | None:
    """The direct strategy's refusal, which uses no try: a candidate already judged under this as-of date.

    Parameters
    ----------
    candidate : str
        The candidate's model ID.
    judged : set[str]
        The model IDs already judged under this as-of date.

    Returns
    -------
    str | None
        Why it is refused, or None if it goes to the judge.
    """
    return REFUSE_JUDGED if candidate in judged else None


def after_confirmation(kept, challenger, champion, resets) -> tuple[str, str]:
    """Apply a confirmation that was not refused.

    A keep makes the challenger the champion. A throw-away changes nothing, unless the
    strategy resets: then the challenger goes back to the champion.

    Parameters
    ----------
    kept : bool
        Whether the judge kept the challenger.
    challenger : model
        The challenger.
    champion : model
        The champion.
    resets : bool
        Whether the strategy is accumulation with reset.

    Returns
    -------
    tuple[str, str]
        The challenger and the champion after it.
    """
    if kept:
        return challenger, challenger
    return (champion if resets else challenger), champion


def paired_change(old, new) -> tuple[float, float]:
    """A true MAE change, paired on the same towns, and its standard error.

    Parameters
    ----------
    old : np.ndarray
        One true MAE per parallel town for the model compared with.
    new : np.ndarray
        The new model's, on the same towns.

    Returns
    -------
    tuple[float, float]
        The mean of the town-by-town differences (new minus old: below zero is better), and
        their standard deviation divided by the square root of the number of towns.
    """
    differences = new - old
    return float(differences.mean()), standard_error(differences)


def standard_error(values) -> float:
    """The standard error of a mean across towns: the standard deviation over the square root of the count."""
    return float(values.std(ddof=1) / np.sqrt(len(values)))


def true_verdict(change, se, equivalent) -> str:
    """Read a paired true MAE change: truly better, truly worse, too close to call, or equivalent.

    Parameters
    ----------
    change : float
        The paired true MAE change.
    se : float
        Its standard error.
    equivalent : bool
        Whether the two models make the same predictions on every day in every parallel town.

    Returns
    -------
    str
        EQUIVALENT if so; otherwise BETTER below -2 standard errors, WORSE above +2, and
        CLOSE in between. The 2 is a rule of thumb, not a proof.
    """
    if equivalent:
        return EQUIVALENT
    if change < -STANDARD_ERRORS * se:
        return BETTER
    if change > STANDARD_ERRORS * se:
        return WORSE
    return CLOSE


def outcome(verdict, accepted) -> str:
    """Name the outcome of a decision, from the true verdict and whether the decision accepted.

    Parameters
    ----------
    verdict : str
        The true verdict (true_verdict()).
    accepted : bool
        Whether the decision accepted: the gate passed, or the judge kept.

    Returns
    -------
    str
        Truly better: TRUE_POSITIVE if accepted, FALSE_NEGATIVE if not. Truly worse or
        equivalent: FALSE_POSITIVE if accepted, TRUE_NEGATIVE if not. Too close to call:
        CLOSE, reported on its own.
    """
    if verdict == CLOSE:
        return CLOSE
    if verdict == BETTER:
        return TRUE_POSITIVE if accepted else FALSE_NEGATIVE
    return FALSE_POSITIVE if accepted else TRUE_NEGATIVE


def checkpoint_turns(turns, every) -> list[int]:
    """List the turns after which a checkpoint is taken.

    Parameters
    ----------
    turns : int
        The run's turns.
    every : int
        The turns between two regular checkpoints. 0: only the named ones.

    Returns
    -------
    list[int]
        Every `every`-th turn, and turns 0, 100, 1,000, 5,000 and the last, those the run
        has, in order.
    """
    named = {0, 100, 1000, 5000, turns}
    regular = set(range(every, turns + 1, every)) if every else set()
    return sorted(t for t in named | regular if t <= turns)


# ---------------- the engine: one run, against any lab ----------------


@dataclass
class Truth:
    """A model's true MAEs: one per parallel town for each of PERIODS, and a digest of its predictions."""

    maes: dict[str, np.ndarray]
    digest: str


@dataclass
class Rules:
    """The settings of one run that the engine reads."""

    turns: int
    confirm_every: int  # 0: never. Not used by the direct strategy
    checkpoint_every: int  # 0: only at the named turns
    challenge_pct: float
    validation_months: int  # what a try's fading would be counted against, after an advance


@dataclass
class Progress:
    """A run's tries and the outcomes counted so far."""

    validation_months: int  # what a try's weight fades against, once the as-of date advances
    # One entry per try: the months the as-of date has advanced since it, always 0 under one
    # as-of date. Kept so a run with advances can count its tries as production does.
    tries: list[int] = field(default_factory=list)
    counts: dict[str, Counter] = field(
        default_factory=lambda: {"gate": Counter(), "confirmation": Counter()}
    )

    def try_count(self) -> float:
        """The try count, as production counts it (ledger.faded_count())."""
        return ledger.faded_count(self.tries, self.validation_months)


@dataclass
class Result:
    """What one run records: a row per turn, per confirmation, and per checkpoint."""

    turns: list[dict] = field(default_factory=list)
    confirmations: list[dict] = field(default_factory=list)
    checkpoints: list[dict] = field(default_factory=list)


def compared(lab, old, new) -> dict:
    """Measure a new model against an old one in the lab's parallel towns.

    Parameters
    ----------
    lab : TownLab or a stand-in
        The lab (simulate()).
    old : model
        The model compared with.
    new : model
        The new model.

    Returns
    -------
    dict
        true_change_<period> and se_<period> for each of PERIODS, and true_verdict, read
        off the two periods of truth_periods() together.
    """
    a, b = lab.truth(old), lab.truth(new)
    row = {}
    for period in PERIODS:
        row[f"true_change_{period}"], row[f"se_{period}"] = paired_change(
            a.maes[period], b.maes[period]
        )
    row["true_verdict"] = true_verdict(
        row["true_change_both"], row["se_both"], a.digest == b.digest
    )
    return row


def overstated(lab, champion, challenger, true_change) -> dict:
    """Measure how much practice overstates what the challenger gained on the champion.

    Neither model's practice score is counted as a model evaluation.

    Parameters
    ----------
    lab : TownLab or a stand-in
        The lab.
    champion, challenger : model
        The two models compared.
    true_change : float
        The challenger's true MAE change on both truth periods together.

    Returns
    -------
    dict
        practice_change, its MAE change on practice, and generalization_gap, that minus
        true_change.
    """
    practice = lab.peek(challenger, "practice").mean() - lab.peek(champion, "practice").mean()
    return {
        "practice_change": float(practice),
        "generalization_gap": float(practice - true_change),
    }


def count(counts, verdict, accepted) -> str:
    """Count a decision's outcome, and its verdict too if it is EQUIVALENT.

    Parameters
    ----------
    counts : Counter
        The counts of one kind of decision (the gate's or the confirmations'), added to.
    verdict : str
        The true verdict.
    accepted : bool
        Whether the decision accepted.

    Returns
    -------
    str
        The outcome (outcome()).
    """
    result = outcome(verdict, accepted)
    counts[result] += 1
    if verdict == EQUIVALENT:
        counts[EQUIVALENT] += 1
    return result


def confirm(lab, turn, challenger, champion, refusal, run) -> tuple[dict, bool]:
    """Judge the challenger against the champion on validation, or record why not.

    A confirmation that goes ahead adds its try to the run's tries, and its outcome to the
    run's counts of confirmations.

    Parameters
    ----------
    lab : TownLab or a stand-in
        The lab.
    turn : int
        The turn it follows.
    challenger, champion : model
        The two models compared.
    refusal : str | None
        Why it is refused, if it is.
    run : Progress
        The run's tries and counts so far.

    Returns
    -------
    tuple[dict, bool]
        Its row for confirmations.csv, and whether the challenger was kept.
    """
    row = {
        "turn": turn,
        "challenger": lab.name(challenger),
        "champion": lab.name(champion),
        "status": SKIPPED if refusal else STARTED,
        "refusal": refusal or "",
        "try_number": np.nan,
        "bar_pct": np.nan,
        "win_pct": np.nan,
        "verdict": "",
    }
    if refusal:
        return row, False
    run.tries.append(0)  # the started row is the try, before the judge is asked
    number = run.try_count()
    kept, win_pct, bar_pct = judge_validation(
        lab.score(champion, "val"), lab.score(challenger, "val"), number
    )
    row |= {
        "try_number": number,
        "bar_pct": bar_pct,
        "win_pct": win_pct,
        "verdict": KEPT if kept else THROWN,
    }
    row |= compared(lab, champion, challenger)
    row |= overstated(lab, champion, challenger, row["true_change_both"])
    row["true_outcome"] = count(run.counts["confirmation"], row["true_verdict"], kept)
    return row, kept


def checkpoint(lab, turn, champion, challenger, run) -> dict:
    """Record where a run stands after a turn.

    Parameters
    ----------
    lab : TownLab or a stand-in
        The lab.
    turn : int
        The turn.
    champion : model
        The champion.
    challenger : model or None
        The challenger, or None in the direct strategy, which has none.
    run : Progress
        The run's tries and counts so far.

    Returns
    -------
    dict
        Its row for checkpoints.csv.
    """
    row = {
        "turn": turn,
        "champion": lab.name(champion),
        "challenger": "" if challenger is None else lab.name(challenger),
    }
    models = {"champion": champion} | ({} if challenger is None else {"challenger": challenger})
    for role, model in models.items():
        maes = lab.truth(model).maes
        for period in PERIODS:
            row[f"{role}_mae_{period}"] = float(maes[period].mean())
            row[f"{role}_se_{period}"] = standard_error(maes[period])
    if challenger is None:
        row |= {
            f"{key}_{period}": np.nan
            for key in ("challenger_mae", "challenger_se", "true_change", "se")
            for period in PERIODS
        }
        row |= {"true_verdict": "", "practice_change": np.nan, "generalization_gap": np.nan}
    else:
        row |= compared(lab, champion, challenger)
        row |= overstated(lab, champion, challenger, row["true_change_both"])
    for (stage, kind), column in COUNT_COLUMNS.items():
        row[column] = run.counts[stage][kind]
    row |= {
        "tries": run.try_count(),
        "model_evaluations": lab.evaluations,
        "months_scored": lab.months_scored,
        "actual_computations": lab.computations,
    }
    return row


def simulate(strategy, baseline, lab, rules) -> Result:
    """Run one research strategy from a baseline, recording every decision and its truth.

    Parameters
    ----------
    strategy : str
        One of STRATEGIES.
    baseline : model
        The baseline: the first champion, and the first challenger unless the strategy is direct.
    lab : TownLab or a stand-in
        Where models are proposed, scored and measured. It has name(model),
        propose(parent, turn), score(model, period) (counted), peek(model, period) (not
        counted), truth(model), end_turn(models), and the counts `evaluations`,
        `months_scored` and `computations`.
    rules : Rules
        The run's settings.

    Returns
    -------
    Result
        The run's rows. Model columns hold model IDs; challenger is empty in the direct strategy.
    """
    accumulating = strategy != DIRECT
    resets = strategy == ACCUMULATION_WITH_RESET
    champion = challenger = baseline
    confirmed, judged = set(), set()
    run = Progress(rules.validation_months)
    result = Result()
    checkpoints = set(checkpoint_turns(rules.turns, rules.checkpoint_every))

    def take_checkpoint(turn: int) -> None:
        result.checkpoints.append(
            checkpoint(lab, turn, champion, challenger if accumulating else None, run)
        )

    if 0 in checkpoints:
        take_checkpoint(0)
    for turn in range(1, rules.turns + 1):
        # the random agent tries its versions on practice, and the best is the candidate
        parent = challenger if accumulating else champion
        idea, versions = lab.propose(parent, turn)
        practice = [lab.score(version, "practice") for version in versions]
        against = lab.score(parent, "practice")
        best = int(np.argmin([errors.mean() for errors in practice]))
        candidate = versions[best]
        pct = rules.challenge_pct if accumulating else DIRECT_GATE_PCT
        passed, win_pct = gate(against, practice[best], pct)
        unchanged = lab.name(candidate) == lab.name(parent)
        passed = passed and not unchanged
        row = {
            "turn": turn,
            "idea": idea,
            "versions": len(versions),
            "parent": lab.name(parent),
            "candidate": lab.name(candidate),
            "practice_win_pct": win_pct,
        }
        truth = compared(lab, parent, candidate)
        practice_change = float(practice[best].mean() - against.mean())
        if unchanged:
            row["gate"] = NO_CHANGE
        elif passed:
            row["gate"] = NEW_CHALLENGER if accumulating else TO_JUDGE
        else:
            row["gate"] = DROPPED
        gate_outcome = count(run.counts["gate"], truth["true_verdict"], passed)

        if accumulating:
            if passed:
                challenger = candidate
            if confirmation_due(turn, rules.confirm_every):
                pair = (lab.name(challenger), lab.name(champion))
                refusal = confirmation_refusal(*pair, confirmed)
                confirmation, kept = confirm(lab, turn, challenger, champion, refusal, run)
                result.confirmations.append(confirmation)
                if not refusal:
                    confirmed.add(pair)
                    challenger, champion = after_confirmation(kept, challenger, champion, resets)
        elif passed:
            refusal = judged_refusal(lab.name(candidate), judged)
            confirmation, kept = confirm(lab, turn, candidate, champion, refusal, run)
            result.confirmations.append(confirmation)
            if not refusal:
                judged.add(lab.name(candidate))
                _, champion = after_confirmation(kept, candidate, champion, resets)

        row |= {
            "challenger": lab.name(challenger) if accumulating else "",
            "champion": lab.name(champion),
            "practice_change": practice_change,
            **truth,
            "outcome": gate_outcome,
            "generalization_gap": practice_change - truth["true_change_both"],
        }
        result.turns.append(row)
        lab.end_turn([champion, challenger])
        if turn in checkpoints:
            take_checkpoint(turn)
    return result


# ---------------- the town lab: the research town, the random agent and the parallel towns ----------------


def model_id(p) -> str:
    """Name a model by its settings, so the same model always has the same ID.

    Parameters
    ----------
    p : dict
        The model's settings.

    Returns
    -------
    str
        Every setting, written out: for example "anchored th=18 tc=18 win=7 hist=99 shrink=1
        dow=1 moy=0 lags=none junk=none". A parent's ID and its candidate's differ in what
        the idea changed.
    """
    lags = "+".join(str(k) for k in p["lags"]) or "none"
    junk = "+".join(str(jid) for jid in p["junk"]) or "none"
    return (
        f"{p['mode']} th={p['th']:g} tc={p['tc']:g} win={p['win']} hist={p['hist']}"
        f" shrink={p['shrink']:g} dow={int(p['dow'])} moy={int(p['moy'])}"
        f" lags={lags} junk={junk}"
    )


def propose(p, turn, seed) -> tuple[str, list[dict]]:
    """The random agent's idea for a turn, and the versions of it that it tries on practice.

    Turn t of a run with seed s draws from a generator of its own, made from (s, t), so two
    strategies on the same seed get the same draws on the same turn, whatever came before.
    Half the ideas add a made-up input (loop_sim.py's junk), and the rest pick one of IDEAS:
    a setting, tweaked by loop_sim.py's propose(), or a lag, added if the model lacks it and
    taken away if it has it.

    Parameters
    ----------
    p : dict
        The model the turn starts from.
    turn : int
        The turn, from 1.
    seed : int
        The run's seed.

    Returns
    -------
    tuple[str, list[dict]]
        The idea, and up to 7 versions of the model with it.
    """
    rng = np.random.default_rng([seed, turn, RANDOM_AGENT])
    if rng.random() < NEW_INPUT_SHARE:
        idea = "new input"
    else:
        # the window is a setting of the anchored model only
        idea = str(rng.choice([i for i in IDEAS if not (i == "win" and p["mode"] == "absolute")]))
    if idea.startswith("lag "):
        k = int(idea.removeprefix("lag "))
        return idea, [dict(p, lags=tuple(sorted(set(p["lags"]) ^ {k})))]
    # the made-up inputs of turn t get ids 7t to 7t + 6: no other turn uses them
    return idea, S.propose(p, idea, rng, itertools.count(7 * turn))


@dataclass
class Layout:
    """The run's days and periods, under its one as-of date."""

    days: pd.DatetimeIndex
    periods: dict[str, list[pd.Period]]  # "training", "practice", "val", "holdout"


def days_of(what, first, last) -> pd.DatetimeIndex:
    """List the days from one month to another.

    Parameters
    ----------
    what : str
        What the days are for, to name in the error.
    first : pd.Period
        The first month.
    last : pd.Period
        The last month.

    Returns
    -------
    pd.DatetimeIndex
        Every day from the first of `first` to the end of `last`.

    Raises
    ------
    ValueError
        If they would start before ORIGIN, the first day a town is drawn.
    """
    days = pd.date_range(first.start_time, last.end_time.normalize(), freq="D")
    if days[0] < pd.Timestamp(ORIGIN):
        raise ValueError(f"{what} would start in {first}, but towns are drawn from {ORIGIN} on.")
    return days


def layout(months, as_of=AS_OF) -> Layout:
    """Lay out a run's days: training, practice, validation and holdout, ending at the as-of date.

    Parameters
    ----------
    months : dict[str, int]
        The lengths, in months: "training_months", "practice_months", "validation_months"
        and "holdout_months".
    as_of : pd.Period
        The as-of date.

    Returns
    -------
    Layout
        The days, from the first training month to the as-of date, and the periods, as the
        judge's periods() counts them back from the as-of date.

    Raises
    ------
    ValueError
        If the days would start before ORIGIN.
    """
    first = as_of - sum(months.values()) + 1
    days = days_of("The periods", first, as_of)
    stored = [str(month) for month in pd.period_range(first, as_of, freq="M")]
    found = judge.periods(
        str(as_of),
        stored,
        holdout_months=months["holdout_months"],
        validation_months=months["validation_months"],
        practice_months=months["practice_months"],
    )
    return Layout(days, {name: [pd.Period(m, "M") for m in found[name]] for name in found})


def truth_periods(as_of=AS_OF) -> dict[str, list[pd.Period]]:
    """List the months the truth is measured on: the same in every run (TRUTH_LENGTHS).

    Parameters
    ----------
    as_of : pd.Period
        The as-of date.

    Returns
    -------
    dict[str, list[pd.Period]]
        "holdout", the last 6 months to the as-of date, and "val", the 12 before them. They
        are the run's own validation and holdout periods when it has the default lengths.
    """
    val, holdout = TRUTH_LENGTHS["val"], TRUTH_LENGTHS["holdout"]
    months = list(pd.period_range(as_of - (val + holdout) + 1, as_of, freq="M"))
    return {"val": months[:val], "holdout": months[val:]}


def truth_days(as_of=AS_OF) -> pd.DatetimeIndex:
    """List the parallel towns' days: from TRUTH_HISTORY_MONTHS before the truth's first month.

    Parameters
    ----------
    as_of : pd.Period
        The as-of date, the last month.

    Returns
    -------
    pd.DatetimeIndex
        The days, the same whatever the run's period lengths.
    """
    first = truth_periods(as_of)["val"][0] - TRUTH_HISTORY_MONTHS
    return days_of("The parallel towns", first, as_of)


def make_bank(bank, towns, days) -> list[S.Town]:
    """Draw a bank's parallel towns.

    Parameters
    ----------
    bank : str
        A name in BANKS.
    towns : int
        How many.
    days : pd.DatetimeIndex
        Their days (truth_days()).

    Returns
    -------
    list[S.Town]
        The towns, drawn from ORIGIN on, so a town's weather on a day is the same whatever
        the period lengths.
    """
    first, later = BANKS[bank]
    return [S.Town(first + u, later + u, days=days, began=ORIGIN) for u in range(towns)]


class TownLab:
    """The research town a run is scored on, the random agent, and the parallel towns that give the truth.

    Every score and every truth is worked out once per model and remembered. `evaluations`
    counts the scores the strategy asks for, and `months_scored` adds up the months each of
    them covers; `computations` counts those worked out, so after the remembering.
    """

    def __init__(self, seed, bank_towns, layout) -> None:
        self.seed, self.bank, self.layout = seed, bank_towns, layout
        self.town = S.Town(RESEARCH_TOWN + seed, days=layout.days, began=ORIGIN)
        self.scores, self.truths = {}, {}
        self.evaluations = self.months_scored = self.computations = 0
        self.truth_seconds = 0.0
        measured = truth_periods()
        self.truth_months = measured["val"] + measured["holdout"]
        self.val_days = sum(month.days_in_month for month in measured["val"])

    def name(self, p) -> str:
        """The model's ID (model_id())."""
        return model_id(p)

    def propose(self, parent, turn) -> tuple[str, list[dict]]:
        """The random agent's idea and versions for the turn (propose())."""
        return propose(parent, turn, self.seed)

    def score(self, p, period) -> np.ndarray:
        """A model's daily errors on a period of the research town, counted as a model evaluation."""
        self.evaluations += 1
        self.months_scored += len(self.layout.periods[period])
        key = (model_id(p), period)
        if key not in self.scores:
            self.computations += 1
            self.scores[key] = S.errors(p, self.town, self.layout.periods[period])
        return self.scores[key]

    def peek(self, p, period) -> np.ndarray:
        """The same daily errors for a measurement, not the strategy: neither counted nor remembered."""
        key = (model_id(p), period)
        if key in self.scores:
            return self.scores[key]
        return S.errors(p, self.town, self.layout.periods[period])

    def truth(self, p) -> Truth:
        """A model's true MAEs in the parallel towns, on the months of truth_periods()."""
        key = model_id(p)
        if key not in self.truths:
            began = time.perf_counter()
            digest = hashlib.sha256()
            maes = {period: [] for period in PERIODS}
            for town in self.bank:
                guessed = S.predictions(p, town, self.truth_months)
                digest.update(guessed.tobytes())
                misses = np.abs(town.y[S.month_days(town, self.truth_months)] - guessed)
                maes["val"].append(misses[: self.val_days].mean())
                maes["holdout"].append(misses[self.val_days :].mean())
                maes["both"].append(misses.mean())
            self.truths[key] = Truth(
                {period: np.array(values) for period, values in maes.items()}, digest.hexdigest()
            )
            self.truth_seconds += time.perf_counter() - began
        return self.truths[key]

    def end_turn(self, models) -> None:
        """Forget the made-up inputs no model still in play has: they take room in every town."""
        live = {jid for p in models for jid in p["junk"]}
        for key in [key for key in S.JUNK if key[0] not in live]:
            del S.JUNK[key]


# ---------------- a batch: runs spread over the machine's cores ----------------

BANK_TOWNS = []  # the parallel towns of the process's batch, drawn once per process


def draw_bank(bank, towns) -> None:
    """Draw the batch's parallel towns once, for every run the process makes.

    Parameters
    ----------
    bank : str
        A name in BANKS.
    towns : int
        How many.
    """
    BANK_TOWNS[:] = make_bank(bank, towns, truth_days())


def run_one(job) -> tuple[dict, Result, float, float]:
    """Make one run of a batch.

    Parameters
    ----------
    job : dict
        "strategy", "baseline", "seed", "months" (the lengths), and the Rules' fields.

    Returns
    -------
    tuple[dict, Result, float, float]
        The run's key (strategy, baseline, seed), its rows, its seconds, and its seconds spent
        measuring the truth.
    """
    began = time.perf_counter()
    S.JUNK.clear()
    lab = TownLab(job["seed"], BANK_TOWNS, layout(job["months"]))
    rules = Rules(**{name: job[name] for name in Rules.__dataclass_fields__})
    result = simulate(job["strategy"], BASELINES[job["baseline"]], lab, rules)
    key = {column: job[column] for column in KEY_COLUMNS}
    return key, result, time.perf_counter() - began, lab.truth_seconds


def git_state() -> dict:
    """Find the commit the batch runs from, and whether the worktree has changes not committed.

    Returns
    -------
    dict
        "commit", the commit's hash, and "dirty", True if `git status` lists any change.
    """
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True
    ).stdout
    return {"commit": commit, "dirty": bool(status.strip())}


def need_empty(out) -> None:
    """Stop if a folder already holds a batch's results, writing nothing.

    Parameters
    ----------
    out : Path
        The folder asked for. It need not exist.

    Raises
    ------
    SystemExit
        If it holds any of RESULTS, with one line naming them.
    """
    held = [name for name in RESULTS if (out / name).exists()]
    if held:
        sys.exit(f"{out} already holds results ({', '.join(held)}): name another folder.")


def run_batch(asked) -> None:
    """Make every run of a batch, one process per core, and write the results.

    Parameters
    ----------
    asked : argparse.Namespace
        The command line's `run` options (arguments()).

    Raises
    ------
    SystemExit
        If the folder already holds results (need_empty()).
    """
    out = Path(asked.out)
    need_empty(out)
    months = {
        "training_months": asked.training_months,
        "practice_months": asked.practice_months,
        "validation_months": asked.validation_months,
        "holdout_months": asked.holdout_months,
    }
    run_layout = layout(months)  # stops here if the periods do not fit
    bank_days = truth_days()
    rules = {
        "turns": asked.turns,
        "confirm_every": asked.confirm_every,
        "checkpoint_every": asked.checkpoint_every,
        "challenge_pct": asked.challenge_pct,
        "direct_gate_pct": DIRECT_GATE_PCT,
        "validation_months": asked.validation_months,
    }
    seeds = list(range(asked.first_seed, asked.first_seed + asked.seeds))
    jobs = [
        {"strategy": strategy, "baseline": baseline, "seed": seed, "months": months, **rules}
        for strategy in asked.strategies
        for baseline in asked.baselines
        for seed in seeds
    ]
    first, later = BANKS[asked.bank]
    config = {
        "strategies": asked.strategies,
        "baselines": {name: model_id(BASELINES[name]) for name in asked.baselines},
        "seeds": seeds,
        "research_town_seeds": [RESEARCH_TOWN + seed for seed in seeds],
        "random_agent": f"turn t of seed s draws from numpy's default_rng([s, t, {RANDOM_AGENT}])",
        **rules,
        "towns": asked.towns,
        "bank": {
            "name": asked.bank,
            "seeds": [first + u for u in range(asked.towns)],
            "later_seeds": [later + u for u in range(asked.towns)],
            "days": [str(bank_days[0].date()), str(bank_days[-1].date())],
        },
        "as_of": str(AS_OF),
        "origin": ORIGIN,
        **months,
        "periods": {name: [str(m[0]), str(m[-1])] for name, m in run_layout.periods.items()},
        "truth_history_months": TRUTH_HISTORY_MONTHS,
        "truth_periods": {name: [str(m[0]), str(m[-1])] for name, m in truth_periods().items()},
        "generalization_gap": "practice MAE change on the research town minus the true MAE"
        " change on both truth periods together",
        "git": git_state(),
    }

    began = time.perf_counter()
    if asked.processes == 1:
        draw_bank(asked.bank, asked.towns)
        done = [run_one(job) for job in jobs]
    else:
        context = multiprocessing.get_context("spawn")
        with context.Pool(
            asked.processes, initializer=draw_bank, initargs=(asked.bank, asked.towns)
        ) as pool:
            done = pool.map(run_one, jobs, chunksize=1)
    seconds = time.perf_counter() - began

    tables = {"turns": [], "checkpoints": [], "confirmations": []}
    runtime = []
    for key, result, run_seconds, truth_seconds in done:
        for name in tables:
            tables[name] += [key | row for row in getattr(result, name)]
        last = result.checkpoints[-1]
        runtime.append(
            key
            | {
                "seconds": round(run_seconds, 2),
                "truth_seconds": round(truth_seconds, 2),
                "model_evaluations": last["model_evaluations"],
                "months_scored": last["months_scored"],
                "actual_computations": last["actual_computations"],
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name, rows in tables.items():
        columns = [*KEY_COLUMNS, *CONFIRMATION_COLUMNS] if name == "confirmations" else None
        pd.DataFrame(rows, columns=columns).to_csv(out / f"{name}.csv", index=False)
    runtime.append({"strategy": "batch", "seconds": round(seconds, 2)})  # every run, start to end
    whole = ["seed", "model_evaluations", "months_scored", "actual_computations"]
    pd.DataFrame(runtime).astype(dict.fromkeys(whole, "Int64")).to_csv(
        out / "runtime.csv", index=False
    )
    summarize(pd.DataFrame(tables["checkpoints"]), seconds, out)


def summarize(checkpoints, seconds, out) -> None:
    """Print each strategy's counts at the last turn, averaged over seeds.

    Parameters
    ----------
    checkpoints : pd.DataFrame
        The batch's checkpoints.csv.
    seconds : float
        The batch's runtime.
    out : Path
        The folder written.
    """
    last = checkpoints[checkpoints.turn == checkpoints.turn.max()]
    columns = list(COUNT_COLUMNS.values())
    columns += ["tries", "champion_mae_both", "model_evaluations"]
    columns += ["months_scored", "actual_computations"]
    print(last.groupby(["baseline", "strategy"])[columns].mean().round(3).T.to_string())
    print(f"\nWrote {out}/ in {seconds:.1f} s.")


def measure_lags(asked) -> None:
    """Print the true effect of each lag: added alone to TODAY and to BEST, and added to lag 1.

    Each row compares a model with the same model plus one more lag, on both truth periods
    together, in the bank's parallel towns.

    Parameters
    ----------
    asked : argparse.Namespace
        The command line's `lags` options (arguments()).
    """
    months = {
        "training_months": TRAINING_MONTHS,
        **S.LENGTHS,
    }
    run_layout = layout(months)
    lab = TownLab(0, make_bank(asked.bank, asked.towns, truth_days()), run_layout)
    print(f"{asked.towns} towns of the {asked.bank} bank; both truth periods together")
    steps = [((), 1), ((), 2), ((), 3), ((1,), 2), ((1,), 3), ((1, 2), 3)]
    for name, start in [("TODAY", dict(S.TODAY, lags=())), ("BEST", dict(S.BEST, lags=()))]:
        for before, k in steps:
            old = dict(start, lags=before)
            row = compared(lab, old, dict(start, lags=(*before, k)))
            had = f" with lags {'+'.join(map(str, before))}" if before else ""
            print(
                f"{name}{had}, adding lag {k}: {row['true_change_both']:+.4f}"
                f"  SE {row['se_both']:.4f}  {row['true_verdict']}"
            )


def arguments() -> argparse.Namespace:
    """Read the command line.

    Returns
    -------
    argparse.Namespace
        The command, "run" or "lags", and its options.
    """
    task = settings.read(TASK)
    lengths = S.LENGTHS  # those of the findings, not the town's settings of today
    parser = argparse.ArgumentParser(
        description="Simulate the research loop over thousands of turns."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="make a batch of runs and write its results")
    run.add_argument(
        "--out", required=True, help="the folder for the results; it must not hold any"
    )
    run.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=STRATEGIES)
    run.add_argument("--baselines", nargs="+", choices=list(BASELINES), default=list(BASELINES))
    run.add_argument("--seeds", type=int, default=2, help="how many seeds (default 2)")
    run.add_argument("--first-seed", type=int, default=0, help="the first seed (default 0)")
    run.add_argument("--turns", type=int, default=100, help="turns per run (default 100)")
    run.add_argument("--towns", type=int, default=100, help="parallel towns (default 100)")
    run.add_argument("--bank", choices=list(BANKS), default="development")
    run.add_argument(
        "--confirm-every",
        type=int,
        default=50,
        help="turns between confirmations; 0 = never (default 50)",
    )
    run.add_argument(
        "--checkpoint-every",
        type=int,
        default=50,
        help="turns between checkpoints; 0 = only turns 0, 100, 1000, 5000 and the last (default 50)",
    )
    run.add_argument(
        "--challenge-pct",
        type=float,
        default=task["challenge_pct"],
        help=f"the practice gate, in %% (default the town's, {task['challenge_pct']});"
        f" the direct strategy's is {DIRECT_GATE_PCT}",
    )
    for name, default in [("training_months", TRAINING_MONTHS), *lengths.items()]:
        run.add_argument(
            f"--{name.replace('_', '-')}", type=int, default=default, help=f"(default {default})"
        )
    run.add_argument(
        "--processes",
        type=int,
        default=multiprocessing.cpu_count(),
        help="runs at once (default: one per core)",
    )
    lags = commands.add_parser("lags", help="measure the true effect of each lag")
    lags.add_argument("--towns", type=int, default=100)
    lags.add_argument("--bank", choices=list(BANKS), default="development")
    asked = parser.parse_args()
    if asked.towns < 2 or (asked.command == "run" and (asked.turns < 1 or asked.seeds < 1)):
        parser.error("--towns must be at least 2, and --turns and --seeds at least 1")
    # Research towns are drawn from 3000 + s and parallel towns from the thousands in BANKS:
    # within these limits no two towns share a generator.
    if asked.towns > 1000 or (
        asked.command == "run"
        and not 0 <= asked.first_seed <= asked.first_seed + asked.seeds <= 1000
    ):
        parser.error("the seeds must lie within 0 to 999 and --towns be at most 1000")
    if asked.command == "run":
        months = [asked.training_months, *(getattr(asked, name) for name in lengths)]
        if min(months) < 1 or asked.processes < 1:
            parser.error("each period length and --processes must be at least 1")
        if asked.confirm_every < 0 or asked.checkpoint_every < 0:
            parser.error("--confirm-every and --checkpoint-every must be at least 0")
        if not 0 < asked.challenge_pct <= 100:  # also refuses nan
            parser.error("--challenge-pct must be above 0 and at most 100")
    return asked


if __name__ == "__main__":
    asked = arguments()
    if asked.command == "run":
        run_batch(asked)
    else:
        measure_lags(asked)
