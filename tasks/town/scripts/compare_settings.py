"""Apply a study's decision rule: find the settings of the research loop that beat a reference.

It reads the folders research_sim.py's batches wrote, puts their runs together, and compares
each setting with the study's reference. Runs are paired by seed: the same seed is the same
research town and the same random draws. Each rule was fixed before any of its study's
results were read. A setting wins only if all three hold:

- weak baseline: its champion's true MAE is lower by more than 2 standard errors;
- strong baseline: its champion's true MAE is not higher by more than the rule's limit;
- false positives at confirmation, added up over both baselines' runs: if each were a coin
  flip between the two settings, the chance of this one getting at least its count is 5% or more.

| | --rule 71 (issue #71) | --rule 74 (issue #74) |
|---|---|---|
| Reference | Today's loop: accumulation, 12 months of practice | #71's choice: with reset, 36 months of practice |
| Limit from the strong baseline | 2 standard errors | 0.005 MWh |
| Seeds a verdict needs | 20 | 40 |
| Which winner goes forward | The lowest true MAE from the weak baseline | Of those within 1 standard error of it, the shortest validation period, then the fewest confirmations |

Both references have a 90% practice gate, 24 months of training, 12 of validation and a
confirmation every 50 turns. The direct strategy, and a training period of another length,
are shown for information and never win: neither is a setting production could take up.

    uv run tasks/town/scripts/compare_settings.py FOLDER [FOLDER ...] [--rule 71] [--turn 1000]

A final check is the same command on a verification bank's folders. It writes nothing.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

import research_sim as R

SETTING = [
    *["strategy", "challenge_pct", "practice_months", "training_months"],
    *["validation_months", "confirm_every"],
]
WEAK, STRONG = "weak", "strong"
CHANCE = 0.05  # an excess of false positives less likely than this is not put down to chance


@dataclass(frozen=True)
class Rule:
    """What differs between the studies' decision rules."""

    reference: tuple  # the setting (SETTING) every other is compared with
    called: str  # its name in the printed text
    seeds: int  # how many a verdict needs
    # How much higher the champion's true MAE from the strong baseline may be, in MWh. None:
    # 2 standard errors
    strong_limit: float | None
    # Whether the winner that goes forward is the cheapest of those about as good as the
    # best (forward()), and not simply the best
    prefer_cheaper: bool


RULES = {
    71: Rule((R.ACCUMULATION, 90.0, 12, 24, 12, 50), "today's loop", 20, None, False),
    74: Rule((R.ACCUMULATION_WITH_RESET, 90.0, 36, 24, 12, 50), "#71's choice", 40, 0.005, True),
}

# What two batches must share for their runs to be compared, beside the truth's months
SHARED = ["direct_gate_pct", "towns", "bank", "as_of", "holdout_months", "truth_history_months"]

WINS, LOSES = "wins", "does not win"
INFORMATION, INCOMPLETE = "for information only", "too few seeds"


def chance_of_excess(old, new) -> float:
    """The chance of the new setting getting at least its false positives, if the two were equally good.

    Each false positive is a fair coin flip between the two settings. Example: with 3 for
    the reference and 10 for the new setting, it is the chance of 10 or more heads in 13
    flips, 4.6%.

    Parameters
    ----------
    old, new : int
        The reference's and the new setting's false positives at confirmation, over the same
        number of runs.

    Returns
    -------
    float
        The one-sided chance, from 0 to 1. It is 1 when neither has any.
    """
    flips = old + new
    return sum(comb(flips, heads) for heads in range(new, flips + 1)) / 2**flips


def decide(weak, strong, chance, strong_limit=None) -> list[str]:
    """Which of the rule's three conditions a setting fails.

    Parameters
    ----------
    weak, strong : tuple[float, float]
        From each baseline, the new setting's champion's true MAE minus the reference's, on
        average over the seeds, and its standard error. Below zero, the new setting is better.
    chance : float
        chance_of_excess() of the two settings' false positives.
    strong_limit : float | None
        How much higher the true MAE from the strong baseline may be, in MWh. None: 2
        standard errors.

    Returns
    -------
    list[str]
        The conditions it fails, in words. None: it wins.
    """
    failed = []
    if not weak[0] < -R.STANDARD_ERRORS * weak[1]:
        failed.append("not clearly better from the weak baseline")
    if strong[0] > (R.STANDARD_ERRORS * strong[1] if strong_limit is None else strong_limit):
        failed.append("worse from the strong baseline than the rule allows")
    if chance < CHANCE:
        failed.append("too many false positives")
    return failed


def truth_periods(config) -> dict:
    """The months a batch measured the truth on.

    A batch from before 2027-01-01 does not name them: it measured the truth on its own
    validation and holdout periods.

    Parameters
    ----------
    config : dict
        The batch's config.json.

    Returns
    -------
    dict
        "val" and "holdout", each the first and the last month.
    """
    return config.get("truth_periods") or {k: config["periods"][k] for k in ("val", "holdout")}


def read_runs(folders, turn) -> pd.DataFrame:
    """Read where every run of the batches stood after a turn.

    Parameters
    ----------
    folders : list[str]
        The batches' folders.
    turn : int
        The turn, which must have a checkpoint.

    Returns
    -------
    pd.DataFrame
        A row per run: its checkpoints.csv row, and the batch's settings (SETTING).

    Raises
    ------
    SystemExit
        If two batches cannot be compared, a batch has no checkpoint at the turn, or a run
        is there twice.
    """
    parts, configs = [], []
    for folder in folders:
        config = json.loads((Path(folder) / "config.json").read_text())
        for name in SHARED:
            if configs and config[name] != configs[0][name]:
                sys.exit(f"{folder} and {folders[0]} have different values of {name}.")
        if configs and truth_periods(config) != truth_periods(configs[0]):
            sys.exit(f"{folder} and {folders[0]} measured the truth on different months.")
        configs.append(config)
        rows = pd.read_csv(Path(folder) / "checkpoints.csv")
        rows = rows[rows.turn == turn]
        if rows.empty:
            sys.exit(f"{folder} has no checkpoint at turn {turn}.")
        parts.append(rows.assign(**{name: config[name] for name in SETTING[1:]}))
    commits = sorted({json.dumps(config["git"], sort_keys=True) for config in configs})
    if len(commits) > 1:
        print("Warning: the batches were not all run from the same code:", *commits, sep="\n  ")
    runs = pd.concat(parts, ignore_index=True)
    twice = runs[runs.duplicated([*SETTING, "baseline", "seed"])]
    if len(twice):
        run = twice.iloc[0][[*SETTING, "baseline", "seed"]].to_dict()
        sys.exit(f"A run is there twice: {run}.")
    return runs


def by_seed(runs, setting, baseline) -> pd.DataFrame:
    """Pick a setting's runs from one baseline, in order of seed.

    Parameters
    ----------
    runs : pd.DataFrame
        read_runs()'s rows.
    setting : tuple
        The setting (SETTING).
    baseline : str
        WEAK or STRONG.

    Returns
    -------
    pd.DataFrame
        The rows, indexed by seed. None if the setting was not run from the baseline.
    """
    rows = runs[(runs[SETTING] == list(setting)).all(axis=1) & (runs.baseline == baseline)]
    return rows.set_index("seed").sort_index()


def compare(runs, rule) -> list[dict]:
    """Compare every setting with the rule's reference, and give each its verdict.

    Parameters
    ----------
    runs : pd.DataFrame
        read_runs()'s rows.
    rule : Rule
        The study's rule.

    Returns
    -------
    list[dict]
        A row per setting other than the reference: the setting, the seeds, the change in
        the champion's true MAE and its standard error from each baseline, both settings'
        false positives and the chance of the excess, the champion's true MAE from the weak
        baseline, the verdict, and the conditions it failed.

    Raises
    ------
    SystemExit
        If the reference is missing, or a setting was not run on the reference's seeds from
        both baselines.
    """
    settings = list(runs[SETTING].drop_duplicates().itertuples(index=False, name=None))
    if rule.reference not in settings:
        sys.exit(f"No folder holds {rule.called}, so there is nothing to compare with.")
    found = []
    for setting in settings:
        if setting == rule.reference:
            continue
        changes, false_positives = {}, [0, 0]
        for baseline in (WEAK, STRONG):
            old = by_seed(runs, rule.reference, baseline)
            new = by_seed(runs, setting, baseline)
            if old.empty or not old.index.equals(new.index):
                sys.exit(
                    f"{setting}, {baseline} baseline: its seeds {list(new.index)} are not"
                    f" those of {rule.called}, {list(old.index)}."
                )
            changes[baseline] = R.paired_change(
                old.champion_mae_both.to_numpy(), new.champion_mae_both.to_numpy()
            )
            for i, side in enumerate((old, new)):
                false_positives[i] += int(side.confirmation_false_positive.sum())
        weak_runs = by_seed(runs, setting, WEAK)
        chance = chance_of_excess(*false_positives)
        failed = decide(changes[WEAK], changes[STRONG], chance, rule.strong_limit)
        row = dict(zip(SETTING, setting, strict=True))
        if row["strategy"] == R.DIRECT or row["training_months"] != rule.reference[3]:
            verdict = INFORMATION
        elif len(weak_runs) < rule.seeds:
            verdict = INCOMPLETE
        else:
            verdict = LOSES if failed else WINS
        found.append(
            row
            | {
                "seeds": len(weak_runs),
                "weak_change": changes[WEAK][0],
                "weak_se": changes[WEAK][1],
                "strong_change": changes[STRONG][0],
                "strong_se": changes[STRONG][1],
                "reference_false_positives": false_positives[0],
                "false_positives": false_positives[1],
                "chance": chance,
                "weak_mae": float(weak_runs.champion_mae_both.mean()),
                "verdict": verdict,
                "failed": "; ".join(failed),
            }
        )
    return found


def forward(runs, winners, rule) -> dict:
    """Pick the winner that goes forward to the final check.

    Parameters
    ----------
    runs : pd.DataFrame
        read_runs()'s rows.
    winners : list[dict]
        compare()'s rows whose verdict is WINS, at least one.
    rule : Rule
        The study's rule.

    Returns
    -------
    dict
        The winner with the lowest true MAE from the weak baseline. If the rule prefers a
        cheaper one: of the winners whose true MAE is above that one's by no more than 1
        standard error of their paired change, the one with the shortest validation period,
        then the fewest confirmations, then the lowest true MAE.
    """
    best = min(winners, key=lambda row: row["weak_mae"])
    if not rule.prefer_cheaper:
        return best

    def maes(row) -> np.ndarray:
        setting = tuple(row[name] for name in SETTING)
        return by_seed(runs, setting, WEAK).champion_mae_both.to_numpy()

    about_as_good = []
    for row in winners:
        change, se = R.paired_change(maes(best), maes(row))
        if row is best or change <= se:
            about_as_good.append(row)
    return min(
        about_as_good,
        key=lambda row: (row["validation_months"], -row["confirm_every"], row["weak_mae"]),
    )


def describe(row) -> str:
    """Write a setting out in words."""
    return (
        f"{row['strategy']}, {row['challenge_pct']:g}% gate, {row['practice_months']} months of"
        f" practice, {row['training_months']} of training, {row['validation_months']} of"
        f" validation, a confirmation every {row['confirm_every']} turns"
    )


def main() -> None:
    """Read the folders named on the command line and print the comparison."""
    parser = argparse.ArgumentParser(description="Apply a study's decision rule.")
    parser.add_argument("folders", nargs="+", help="folders research_sim.py run wrote")
    parser.add_argument(
        "--rule", type=int, choices=list(RULES), default=71, help="the issue (default 71)"
    )
    parser.add_argument("--turn", type=int, default=1000, help="compare after it (default 1000)")
    asked = parser.parse_args()
    rule = RULES[asked.rule]
    runs = read_runs(asked.folders, asked.turn)
    found = compare(runs, rule)
    if not found:
        sys.exit(f"The folders hold {rule.called} only, so there is nothing to compare it with.")
    print(
        f"Each setting against {rule.called} after turn {asked.turn}, by issue #{asked.rule}'s"
        " rule. MAE changes in MWh.\n"
    )
    for row in found:
        print(f"{describe(row)}: {row['verdict'].upper()}")
        for name in (WEAK, STRONG):
            change, se = row[f"{name}_change"], row[f"{name}_se"]
            print(f"  {name} baseline: {change:+.4f} (standard error {se:.4f})")
        print(
            f"  false positives: {row['false_positives']}, against the reference's"
            f" {row['reference_false_positives']} (chance {row['chance']:.1%})"
        )
        if row["verdict"] == INCOMPLETE:
            print(f"  {row['seeds']} seeds of the {rule.seeds} a verdict needs")
        elif row["failed"]:
            print(f"  {row['failed']}")
    winners = [row for row in found if row["verdict"] == WINS]
    if winners:
        chosen = forward(runs, winners, rule)
        print(f"\nWinners: {len(winners)}. The one that goes forward, with a true MAE of")
        print(f"{chosen['weak_mae']:.4f} from the weak baseline: {describe(chosen)}")
        if len(winners) > 1:
            print("If winners change different things, run those together before the final check.")
    elif any(row["verdict"] == INCOMPLETE for row in found):
        print("\nNo verdict yet.")
    else:
        print("\nNo setting wins.")


if __name__ == "__main__":
    main()
