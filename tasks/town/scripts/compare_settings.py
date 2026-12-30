"""Apply issue #71's decision rule: find the settings of the research loop that beat today's.

It reads the folders research_sim.py's batches wrote, puts their runs together, and compares
each setting with today's loop (accumulation, a 90% practice gate, 12 months of practice, 24
of training). Runs are paired by seed: the same seed is the same research town and the same
random draws. The rule was fixed before any of the study's results were read. A setting wins
only if all three hold:

- weak baseline: its champion's true MAE is lower by more than 2 standard errors;
- strong baseline: its champion's true MAE is not higher by more than 2 standard errors;
- false positives at confirmation, added up over both baselines' runs: if each were a coin
  flip between the two settings, the chance of this one getting at least its count is 5% or more.

A verdict needs 20 seeds. The direct strategy, and a training period of another length, are
shown for reference and never win: neither is a setting production could take up.

    uv run tasks/town/scripts/compare_settings.py FOLDER [FOLDER ...] [--turn 1000]

The final check is the same command on the verification bank's folders. It writes nothing.
"""

import argparse
import json
import sys
from math import comb
from pathlib import Path

import pandas as pd

import research_sim as R

SETTING = ["strategy", "challenge_pct", "practice_months", "training_months"]
TODAYS_LOOP = (R.ACCUMULATION, 90.0, 12, 24)
WEAK, STRONG = "weak", "strong"
SEEDS = 20  # how many a verdict needs
CHANCE = 0.05  # an excess of false positives less likely than this is not put down to chance

# What two batches must share for their runs to be compared
SHARED = [
    "confirm_every",
    "direct_gate_pct",
    "towns",
    "bank",
    "as_of",
    "validation_months",
    "holdout_months",
    "truth_history_months",
]

WINS, LOSES = "wins", "does not win"
REFERENCE, INCOMPLETE = "reference only", "too few seeds"


def chance_of_excess(todays, new) -> float:
    """The chance of the new setting getting at least its false positives, if the two were equally good.

    Each false positive is a fair coin flip between the two settings. Example: with 3 for
    today's loop and 10 for the new setting, it is the chance of 10 or more heads in 13
    flips, 4.6%.

    Parameters
    ----------
    todays, new : int
        Each setting's false positives at confirmation, over the same number of runs.

    Returns
    -------
    float
        The one-sided chance, from 0 to 1. It is 1 when neither has any.
    """
    flips = todays + new
    return sum(comb(flips, heads) for heads in range(new, flips + 1)) / 2**flips


def decide(weak, strong, chance) -> list[str]:
    """Which of the rule's three conditions a setting fails.

    Parameters
    ----------
    weak, strong : tuple[float, float]
        From each baseline, the new setting's champion's true MAE minus today's loop's, on
        average over the seeds, and its standard error. Below zero, the new setting is better.
    chance : float
        chance_of_excess() of the two settings' false positives.

    Returns
    -------
    list[str]
        The conditions it fails, in words. None: it wins.
    """
    failed = []
    if not weak[0] < -R.STANDARD_ERRORS * weak[1]:
        failed.append("not clearly better from the weak baseline")
    if strong[0] > R.STANDARD_ERRORS * strong[1]:
        failed.append("clearly worse from the strong baseline")
    if chance < CHANCE:
        failed.append("too many false positives")
    return failed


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


def compare(runs) -> list[dict]:
    """Compare every setting with today's loop, and give each its verdict.

    Parameters
    ----------
    runs : pd.DataFrame
        read_runs()'s rows.

    Returns
    -------
    list[dict]
        A row per setting other than today's loop: the setting, the seeds, the change in the
        champion's true MAE and its standard error from each baseline, both settings' false
        positives and the chance of the excess, the champion's true MAE from the weak
        baseline, the verdict, and the conditions it failed.

    Raises
    ------
    SystemExit
        If today's loop is missing, or a setting was not run on today's loop's seeds from
        both baselines.
    """
    settings = {}
    for setting in runs[SETTING].drop_duplicates().itertuples(index=False, name=None):
        settings[setting] = runs[(runs[SETTING] == list(setting)).all(axis=1)]
    if TODAYS_LOOP not in settings:
        sys.exit("No folder holds today's loop, so there is nothing to compare with.")

    def by_seed(rows, baseline) -> pd.DataFrame:
        return rows[rows.baseline == baseline].set_index("seed").sort_index()

    today = settings.pop(TODAYS_LOOP)
    found = []
    for setting, rows in settings.items():
        changes, false_positives = {}, [0, 0]
        for baseline in (WEAK, STRONG):
            old, new = by_seed(today, baseline), by_seed(rows, baseline)
            if old.empty or not old.index.equals(new.index):
                sys.exit(
                    f"{setting}, {baseline} baseline: its seeds {list(new.index)} are not"
                    f" today's loop's {list(old.index)}."
                )
            changes[baseline] = R.paired_change(
                old.champion_mae_both.to_numpy(), new.champion_mae_both.to_numpy()
            )
            for i, side in enumerate((old, new)):
                false_positives[i] += int(side.confirmation_false_positive.sum())
        seeds = len(by_seed(rows, WEAK))
        chance = chance_of_excess(*false_positives)
        failed = decide(changes[WEAK], changes[STRONG], chance)
        if setting[0] == R.DIRECT or setting[3] != TODAYS_LOOP[3]:
            verdict = REFERENCE
        elif seeds < SEEDS:
            verdict = INCOMPLETE
        else:
            verdict = LOSES if failed else WINS
        found.append(
            dict(zip(SETTING, setting, strict=True))
            | {
                "seeds": seeds,
                "weak_change": changes[WEAK][0],
                "weak_se": changes[WEAK][1],
                "strong_change": changes[STRONG][0],
                "strong_se": changes[STRONG][1],
                "todays_false_positives": false_positives[0],
                "false_positives": false_positives[1],
                "chance": chance,
                "weak_mae": float(by_seed(rows, WEAK).champion_mae_both.mean()),
                "verdict": verdict,
                "failed": "; ".join(failed),
            }
        )
    return found


def main() -> None:
    """Read the folders named on the command line and print the comparison."""
    parser = argparse.ArgumentParser(description="Apply issue #71's decision rule.")
    parser.add_argument("folders", nargs="+", help="folders research_sim.py run wrote")
    parser.add_argument("--turn", type=int, default=1000, help="compare after it (default 1000)")
    asked = parser.parse_args()
    found = compare(read_runs(asked.folders, asked.turn))
    if not found:
        sys.exit("The folders hold today's loop only, so there is nothing to compare it with.")
    print(f"Each setting against today's loop after turn {asked.turn}. MAE changes in MWh.\n")
    for row in found:
        print(
            f"{row['strategy']}, {row['challenge_pct']:g}% gate, {row['practice_months']} months of"
            f" practice, {row['training_months']} of training: {row['verdict'].upper()}"
        )
        for name in (WEAK, STRONG):
            change, se = row[f"{name}_change"], row[f"{name}_se"]
            print(f"  {name} baseline: {change:+.4f} (standard error {se:.4f})")
        print(
            f"  false positives: {row['false_positives']}, against today's"
            f" {row['todays_false_positives']} (chance {row['chance']:.1%})"
        )
        if row["verdict"] == INCOMPLETE:
            print(f"  {row['seeds']} seeds of the {SEEDS} a verdict needs")
        elif row["failed"]:
            print(f"  {row['failed']}")
    winners = [row for row in found if row["verdict"] == WINS]
    if winners:
        best = min(winners, key=lambda row: row["weak_mae"])
        print(f"\nWinners: {len(winners)}. Lowest true MAE from the weak baseline: ", end="")
        print(", ".join(f"{name} {best[name]}" for name in SETTING))
        if len(winners) > 1:
            print("If winners change different things, run those together before the final check.")
    elif any(row["verdict"] == INCOMPLETE for row in found):
        print("\nNo verdict yet.")
    else:
        print("\nNo setting wins.")


if __name__ == "__main__":
    main()
