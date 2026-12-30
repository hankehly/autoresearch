"""Proves issue #71's decision rule, on made-up runs. Run it from the repo root:

    uv run pytest tests/test_compare_settings.py

tasks/town/scripts/compare_settings.py decides whether a setting of the simulated research
loop beats today's loop. No town is built and no simulation is run: the file takes about a
second, with Docker stopped.
"""

import json

import pandas as pd
import pytest

import compare_settings as C


@pytest.fixture(scope="session", autouse=True)
def images() -> None:
    """Take the place of conftest.py's fixture of the same name, which builds the Docker
    images before the first test. Nothing here uses them."""


CONFIG = {
    "confirm_every": 50,
    "direct_gate_pct": 90,
    "towns": 100,
    "bank": {"name": "development"},
    "as_of": "2025-12",
    "validation_months": 12,
    "holdout_months": 6,
    "truth_history_months": 36,
    "challenge_pct": 90,
    "practice_months": 12,
    "training_months": 24,
    "git": {"commit": "abc"},
}


def batch(folder, strategies, seeds=20, first_seed=0, turn=1000, **config) -> str:
    """Write a made-up batch.

    Parameters
    ----------
    folder : Path
        Where.
    strategies : dict[str, tuple[float, float, int]]
        Each strategy's champion's true MAE from the weak and the strong baseline, give or
        take 0.01 by seed, and its false positives in each run.
    seeds, first_seed, turn : int
        Its seeds, and its one checkpoint's turn.
    **config
        What differs from CONFIG.

    Returns
    -------
    str
        The folder.
    """
    rows = []
    for strategy, (weak, strong, false_positives) in strategies.items():
        for baseline, mae in ((C.WEAK, weak), (C.STRONG, strong)):
            for seed in range(first_seed, first_seed + seeds):
                # each strategy's wobble has its own pattern, so paired changes vary by seed
                wobble = 0.01 * (-1) ** (seed // (1 + len(strategy) % 3))
                rows.append(
                    {
                        "strategy": strategy,
                        "baseline": baseline,
                        "seed": seed,
                        "turn": turn,
                        "champion_mae_both": mae + wobble,
                        "confirmation_false_positive": false_positives,
                    }
                )
    folder.mkdir()
    pd.DataFrame(rows).to_csv(folder / "checkpoints.csv", index=False)
    (folder / "config.json").write_text(json.dumps(CONFIG | config))
    return str(folder)


TODAY = {"accumulation": (2.85, 2.77, 0)}
RESET = "accumulation-with-reset"


@pytest.mark.parametrize(
    ("todays", "first_too_many"),
    [(0, 5), (3, 10), (60, 81)],  # the examples #71's rule was agreed on
)
def test_an_excess_of_false_positives_is_too_big_from_the_agreed_counts(todays, first_too_many):
    assert C.chance_of_excess(todays, first_too_many) < C.CHANCE
    assert C.chance_of_excess(todays, first_too_many - 1) >= C.CHANCE


def test_no_false_positives_at_all_is_no_excess():
    assert C.chance_of_excess(0, 0) == 1


@pytest.mark.parametrize(
    ("weak", "strong", "chance", "failures"),
    [
        ((-0.03, 0.01), (0.0, 0.0), 1, 0),  # the same strong champions every time is a tie
        ((-0.02, 0.01), (0.0, 0.01), 1, 1),  # exactly 2 standard errors is not more than 2
        ((-0.03, 0.01), (0.02, 0.01), 1, 0),  # nor is it on the strong side
        ((-0.03, 0.01), (0.03, 0.01), 1, 1),
        ((0.0, 0.0), (0.0, 0.0), 1, 1),  # no different is not better
        ((-0.03, 0.01), (0.0, 0.01), 0.05, 0),
        ((-0.03, 0.01), (0.0, 0.01), 0.049, 1),
        ((0.03, 0.01), (0.03, 0.01), 0.01, 3),
    ],
)
def test_a_setting_wins_only_if_all_three_conditions_hold(weak, strong, chance, failures):
    assert len(C.decide(weak, strong, chance)) == failures


def test_batches_split_by_seed_and_by_setting_are_put_together(tmp_path):
    folders = [
        batch(tmp_path / "a", TODAY | {RESET: (2.80, 2.77, 0)}, seeds=5),
        batch(tmp_path / "b", TODAY | {RESET: (2.80, 2.77, 0)}, seeds=15, first_seed=5),
        batch(tmp_path / "c", {"accumulation": (2.90, 2.77, 0)}, challenge_pct=50),
    ]
    found = C.compare(C.read_runs(folders, 1000))
    rows = {(row["strategy"], row["challenge_pct"]): row for row in found}
    reset, loose = rows[(RESET, 90)], rows[("accumulation", 50)]
    assert (reset["verdict"], reset["seeds"]) == (C.WINS, 20)
    assert reset["weak_change"] == pytest.approx(-0.05, abs=0.01)
    assert loose["verdict"] == C.LOSES
    assert loose["weak_change"] == pytest.approx(0.05)


def test_false_positives_are_added_up_over_both_baselines(tmp_path):
    folder = batch(tmp_path / "a", TODAY | {RESET: (2.80, 2.77, 1)})
    (row,) = C.compare(C.read_runs([folder], 1000))
    assert (row["todays_false_positives"], row["false_positives"]) == (0, 40)
    assert (row["verdict"], row["failed"]) == (C.LOSES, "too many false positives")


def test_direct_and_another_training_length_never_win(tmp_path):
    folders = [
        batch(tmp_path / "a", TODAY | {"direct": (2.50, 2.50, 0)}),
        batch(tmp_path / "b", {"accumulation": (2.50, 2.50, 0)}, training_months=36),
    ]
    found = C.compare(C.read_runs(folders, 1000))
    assert [row["verdict"] for row in found] == [C.REFERENCE, C.REFERENCE]


def test_fewer_than_20_seeds_give_no_verdict(tmp_path):
    folder = batch(tmp_path / "a", TODAY | {RESET: (2.50, 2.50, 0)}, seeds=19)
    (row,) = C.compare(C.read_runs([folder], 1000))
    assert row["verdict"] == C.INCOMPLETE


def test_runs_that_cannot_be_compared_are_refused(tmp_path):
    today = batch(tmp_path / "today", TODAY)
    reset = {RESET: (2.80, 2.77, 0)}
    other_seeds = batch(tmp_path / "seeds", reset, first_seed=20)
    other_towns = batch(tmp_path / "towns", reset, towns=10)
    for folders, turn, says in [
        ([today, other_towns], 1000, "different values of towns"),
        ([today, today], 1000, "there twice"),
        ([today], 100, "no checkpoint at turn 100"),
    ]:
        with pytest.raises(SystemExit, match=says):
            C.read_runs(folders, turn)
    with pytest.raises(SystemExit, match="are not today's loop's"):
        C.compare(C.read_runs([today, other_seeds], 1000))
    with pytest.raises(SystemExit, match="nothing to compare with"):
        C.compare(C.read_runs([other_seeds], 1000))
