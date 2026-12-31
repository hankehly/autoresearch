"""Proves the research simulator's decisions, on made-up loss arrays. Run it from the repo root:

    uv run pytest tests/test_research_sim.py

tasks/town/scripts/research_sim.py simulates the research loop over thousands of turns on a
made-up town. Every decision it makes is a plain function of loss arrays and model names:
the practice gate, when a confirmation is due and when one is refused, the direct strategy's refusal of
an idea already judged, what a keep and a throw-away do to the challenger and the champion,
and the true verdict and outcome of each decision. This file checks each of them, then one
whole research lifecycle run through the simulator's own engine with a stand-in lab of
made-up arrays. No town is built and no simulation is run: the file takes about a
second, with Docker stopped.
"""

import numpy as np
import pytest

import judge
import research_sim as R


@pytest.fixture(scope="session", autouse=True)
def images() -> None:
    """Take the place of conftest.py's fixture of the same name, which builds the Docker
    images before the first test. Nothing here uses them, so this file passes with Docker
    stopped."""


def misses(true_change, days=365, seed=1) -> tuple[np.ndarray, np.ndarray]:
    """Make up the daily absolute errors of an old model and a new one, the same every time.

    Parameters
    ----------
    true_change : float
        The new model's error minus the old one's on an average day.
    days : int
        How many days the scored period has.
    seed : int
        Which made-up period.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The old model's error on each day, then the new one's.
    """
    rng = np.random.default_rng(seed)
    old = rng.uniform(2, 4, days)
    return old, old + true_change + rng.normal(0, 0.5, days)


# --- The practice gate and the judge's verdict are the judge's own functions -----------------


@pytest.mark.parametrize("true_change", [-0.2, -0.06, -0.03, 0.0, 0.05])
def test_the_gate_reads_the_judges_win_share_against_challenge_pct(true_change):
    old, new = misses(true_change)
    win_pct = round(100 * judge.win_share(old, new), 2)
    for challenge_pct in (50, 90, 99):
        assert R.gate(old, new, challenge_pct) == (win_pct >= challenge_pct, win_pct)


@pytest.mark.parametrize("true_change", [-0.2, -0.08, -0.05, 0.0])
@pytest.mark.parametrize("number", [1, 2, 10])
def test_the_validation_verdict_is_the_judges_win_share_against_its_bar(true_change, number):
    old, new = misses(true_change, seed=2)
    share, must_win = judge.win_share(old, new), judge.bar(number)
    kept, win_pct, bar_pct = R.judge_validation(old, new, number)
    assert kept == (share >= must_win)
    assert (win_pct, bar_pct) == (round(100 * share, 2), round(100 * must_win, 2))


def test_a_gate_just_reached_passes_and_one_point_higher_does_not():
    old, new = misses(-0.05)
    _, win_pct = R.gate(old, new, 0)
    assert R.gate(old, new, win_pct) == (True, win_pct)
    assert R.gate(old, new, win_pct + 0.01) == (False, win_pct)


# --- When a confirmation is due, and when it is refused ---------------------------------------


def test_a_confirmation_is_due_every_confirm_every_turns_and_never_when_turned_off():
    assert [t for t in range(1, 121) if R.confirmation_due(t, 50)] == [50, 100]
    assert not any(R.confirmation_due(t, 0) for t in range(1, 121))


def test_a_confirmation_is_refused_when_the_challenger_is_the_champion():
    assert R.confirmation_refusal("a", "a", set()) == R.REFUSE_SAME


def test_a_confirmation_is_refused_when_the_pair_was_already_confirmed():
    assert R.confirmation_refusal("b", "a", {("b", "a")}) == R.REFUSE_PAIR
    # the same two models the other way round are another pair
    assert R.confirmation_refusal("a", "b", {("b", "a")}) is None


def test_the_direct_strategy_refuses_an_idea_already_judged():
    assert R.judged_refusal("b", {"b"}) == R.REFUSE_JUDGED
    assert R.judged_refusal("c", {"b"}) is None


def test_without_reset_a_keep_makes_the_challenger_the_champion_and_a_throw_away_changes_nothing():
    assert R.after_confirmation(True, "b", "a", resets=False) == ("b", "b")
    assert R.after_confirmation(False, "b", "a", resets=False) == ("b", "a")


def test_with_reset_a_throw_away_puts_the_challenger_back_to_the_champion():
    assert R.after_confirmation(True, "b", "a", resets=True) == ("b", "b")
    assert R.after_confirmation(False, "b", "a", resets=True) == ("a", "a")


# --- True verdicts and outcomes -----------------------------------------------------------------


def test_a_paired_change_is_the_mean_difference_with_its_standard_error():
    old, new = np.array([3.0, 3.2, 3.1, 2.9]), np.array([2.9, 3.0, 3.1, 2.8])
    change, se = R.paired_change(old, new)
    differences = new - old
    assert change == pytest.approx(differences.mean())
    assert se == pytest.approx(differences.std(ddof=1) / 2)


@pytest.mark.parametrize(
    ("change", "se", "equivalent", "verdict"),
    [
        (-0.03, 0.01, False, R.BETTER),
        (-0.02, 0.01, False, R.CLOSE),  # exactly -2 standard errors is not below them
        (0.0, 0.01, False, R.CLOSE),
        (0.02, 0.01, False, R.CLOSE),
        (0.03, 0.01, False, R.WORSE),
        (0.0, 0.0, True, R.EQUIVALENT),
    ],
)
def test_a_true_verdict_is_read_off_two_standard_errors(change, se, equivalent, verdict):
    assert R.true_verdict(change, se, equivalent) == verdict


@pytest.mark.parametrize(
    ("verdict", "accepted", "outcome"),
    [
        (R.BETTER, True, R.TRUE_POSITIVE),
        (R.BETTER, False, R.FALSE_NEGATIVE),
        (R.WORSE, True, R.FALSE_POSITIVE),
        (R.WORSE, False, R.TRUE_NEGATIVE),
        (R.EQUIVALENT, True, R.FALSE_POSITIVE),
        (R.EQUIVALENT, False, R.TRUE_NEGATIVE),
        (R.CLOSE, True, R.CLOSE),
        (R.CLOSE, False, R.CLOSE),
    ],
)
def test_each_verdict_and_decision_has_one_outcome(verdict, accepted, outcome):
    assert R.outcome(verdict, accepted) == outcome


def test_checkpoints_fall_every_checkpoint_every_turns_and_at_the_named_turns():
    assert R.checkpoint_turns(120, 50) == [0, 50, 100, 120]
    assert R.checkpoint_turns(5000, 0) == [0, 100, 1000, 5000]
    assert R.checkpoint_turns(30, 50) == [0, 30]


# --- The days the truth is measured from ------------------------------------------------------


def test_the_truth_is_measured_on_the_default_validation_and_holdout_months():
    lengths = R.settings.lengths(R.settings.read(R.TASK))
    run = R.layout({"training_months": R.TRAINING_MONTHS, **lengths})
    measured = R.truth_periods()
    assert measured == {name: run.periods[name] for name in ("val", "holdout")}
    ends = [str(month) for months in measured.values() for month in (months[0], months[-1])]
    assert ends == ["2024-07", "2025-06", "2025-07", "2025-12"]


def test_the_parallel_towns_start_36_months_before_the_truths_first_month():
    days = R.truth_days()
    assert (str(days[0].date()), str(days[-1].date())) == ("2021-07-01", "2025-12-31")


@pytest.mark.parametrize(
    ("training", "practice", "validation", "holdout"),
    [(24, 12, 12, 6), (24, 36, 12, 6), (24, 36, 24, 6), (24, 36, 36, 6), (1, 1, 1, 1)],
)
def test_a_labs_truth_covers_the_same_months_whatever_the_run_lengths(
    monkeypatch, training, practice, validation, holdout
):
    monkeypatch.setattr(R.S, "Town", lambda *args, **kwargs: None)  # draw no town
    run = R.layout(
        {
            "training_months": training,
            "practice_months": practice,
            "validation_months": validation,
            "holdout_months": holdout,
        }
    )
    lab = R.TownLab(0, [], run)
    assert (str(lab.truth_months[0]), str(lab.truth_months[-1])) == ("2024-07", "2025-12")
    assert lab.val_days == 365  # 2024-07 to 2025-06


def test_no_two_banks_and_no_research_town_share_a_generator():
    firsts = [R.RESEARCH_TOWN, *(first for pair in R.BANKS.values() for first in pair)]
    assert len({first // 1000 for first in firsts}) == len(firsts)  # each has its own thousand
    assert all(first % 1000 == 0 for first in firsts)


# --- One whole research lifecycle, with made-up arrays ----------------------------------------

DAYS, TOWNS = 365, 4
PRACTICE_MONTHS, VALIDATION_MONTHS = 36, 12  # what the stand-in says each evaluation covers
BASE = np.random.default_rng(3).uniform(2, 4, DAYS)


class Lab:
    """A stand-in for the simulator's town lab: models are names, and every number is made up.

    Parameters
    ----------
    script : dict[int, tuple[str, list[str]]]
        Each turn's idea and the versions the random agent tries. A version's practice MAE is the
        practice offset given for it, so the lowest offset is the candidate.
    practice : dict[str, float]
        Each model's daily error on practice: the same made-up days, shifted by this much.
    validation : dict[str, float]
        The same on the research town's validation period.
    true : dict[str, float]
        Each model's true MAE in the stand-in's parallel towns, before each town's own offset.
    same_as : dict[str, str]
        Models that make the same predictions as another: their truths are that model's.
    """

    def __init__(self, script, practice, validation, true, same_as) -> None:
        self.script, self.practice, self.validation = script, practice, validation
        self.true, self.same_as = true, same_as
        self.evaluations = self.computations = self.months_scored = 0
        self.asked = set()

    def name(self, model) -> str:
        """Give a model's name: it is its own name."""
        return model

    def propose(self, parent, turn) -> tuple[str, list[str]]:
        """Give the turn's scripted idea and versions."""
        return self.script[turn]

    def score(self, model, period) -> np.ndarray:
        """Give the daily errors of a model on the research town, counting the question."""
        self.evaluations += 1
        self.months_scored += PRACTICE_MONTHS if period == "practice" else VALIDATION_MONTHS
        if (model, period) not in self.asked:
            self.asked.add((model, period))
            self.computations += 1
        return self.peek(model, period)

    def peek(self, model, period) -> np.ndarray:
        """Give the same errors without counting the question."""
        return BASE + (self.practice if period == "practice" else self.validation)[model]

    def truth(self, model) -> R.Truth:
        """Give the model's true MAEs in the stand-in's parallel towns."""
        model = self.same_as.get(model, model)
        towns = self.true[model] + 0.01 * np.arange(TOWNS) * self.true[model]
        return R.Truth(dict(zip(R.PERIODS, [towns] * 3, strict=True)), digest=model)

    def end_turn(self, models) -> None:
        """Forget nothing: the stand-in holds nothing worth forgetting."""


def rules(turns, confirm_every, challenge_pct=90) -> R.Rules:
    """The rules of a lifecycle run, by default with the town's challenge_pct of 90."""
    return R.Rules(
        turns=turns,
        confirm_every=confirm_every,
        checkpoint_every=4,
        challenge_pct=challenge_pct,
        validation_months=12,
    )


def test_one_accumulation_lifecycle_passes_and_fails_the_gate_keeps_throws_away_and_refuses():
    lab = Lab(
        script={
            1: ("th", ["b", "x"]),  # b clearly beats a on practice: the new challenger
            2: ("tc", ["c"]),  # c is worse than b: dropped. Then b is confirmed and kept
            3: ("tc", ["c"]),  # dropped again
            4: ("tc", ["c"]),  # dropped. The challenger is the champion: refused
            5: ("dow", ["d"]),  # d beats b on practice: the new challenger
            6: ("tc", ["c"]),  # dropped. d is confirmed against b and thrown away
            7: ("tc", ["c"]),  # dropped
            8: ("tc", ["c"]),  # dropped. The pair d, b was confirmed: refused
        },
        practice={"a": 0.0, "b": -0.3, "x": 0.1, "c": 0.0, "d": -0.6},
        validation={"a": 0.0, "b": -0.3, "c": 0.0, "d": 0.2},
        true={"a": 3.0, "b": 2.9, "x": 3.1, "c": 3.1},
        same_as={"d": "b"},  # d predicts what b predicts: equivalent to it
    )
    result = R.simulate(R.ACCUMULATION, "a", lab, rules(turns=8, confirm_every=2))

    gates = [row["gate"] for row in result.turns]
    assert gates == [R.NEW_CHALLENGER] + [R.DROPPED] * 3 + [R.NEW_CHALLENGER] + [R.DROPPED] * 3
    assert [row["candidate"] for row in result.turns[:2]] == ["b", "c"]
    assert [row["parent"] for row in result.turns] == ["a", "b", "b", "b", "b", "d", "d", "d"]
    assert [row["outcome"] for row in result.turns[:2]] == [R.TRUE_POSITIVE, R.TRUE_NEGATIVE]
    # d equals b in every town, so accepting it at the gate is a false positive
    assert (result.turns[4]["true_verdict"], result.turns[4]["outcome"]) == (
        R.EQUIVALENT,
        R.FALSE_POSITIVE,
    )

    confirmations = [
        (row["turn"], row["challenger"], row["champion"], row["status"], row["refusal"])
        for row in result.confirmations
    ]
    assert confirmations == [
        (2, "b", "a", R.STARTED, ""),
        (4, "b", "b", R.SKIPPED, R.REFUSE_SAME),
        (6, "d", "b", R.STARTED, ""),
        (8, "d", "b", R.SKIPPED, R.REFUSE_PAIR),
    ]
    kept, thrown = result.confirmations[0], result.confirmations[2]
    # a started row has every column of confirmations.csv, a skipped row the first of them
    assert list(kept) == R.CONFIRMATION_COLUMNS
    assert list(result.confirmations[1]) == R.CONFIRMATION_COLUMNS[: len(result.confirmations[1])]
    assert (kept["verdict"], kept["try_number"], kept["bar_pct"]) == (R.KEPT, 1, 95.0)
    assert (thrown["verdict"], thrown["try_number"], thrown["bar_pct"]) == (R.THROWN, 2, 97.5)
    assert (kept["true_outcome"], thrown["true_outcome"]) == (R.TRUE_POSITIVE, R.TRUE_NEGATIVE)
    assert [row["champion"] for row in result.turns] == ["a"] + ["b"] * 7
    assert result.turns[-1]["challenger"] == "d"

    last = result.checkpoints[-1]
    assert [row["turn"] for row in result.checkpoints] == [0, 4, 8]
    assert (last["champion"], last["challenger"], last["tries"]) == ("b", "d", 2)
    assert (last["gate_true_positive"], last["gate_false_positive"]) == (1, 1)
    assert (last["gate_true_negative"], last["gate_equivalent"]) == (6, 1)
    assert (last["confirmation_true_positive"], last["confirmation_true_negative"]) == (1, 1)
    assert last["confirmation_equivalent"] == 1
    # each turn scores its versions and its parent on practice (3 on turn 1, then 2), and each
    # confirmation started scores the two models on validation
    assert last["model_evaluations"] == 3 + 7 * 2 + 2 * 2
    assert last["months_scored"] == (3 + 7 * 2) * 36 + 2 * 2 * 12
    assert last["actual_computations"] == len(lab.asked)


def test_accumulation_with_reset_goes_back_to_the_champion_only_after_a_throw_away():
    lab = Lab(
        script={
            1: ("th", ["b"]),  # beats a on practice: the new challenger, then thrown away
            2: ("tc", ["c"]),  # starts from a again, and is dropped. Refused: the same model
            3: ("th", ["b"]),  # beats a again: the pair b, a was confirmed, so refused
            4: ("dow", ["d"]),  # so this turn still starts from b. d is confirmed and kept
            5: ("tc", ["c"]),  # starts from d, and is dropped
        },
        practice={"a": 0.0, "b": -0.3, "c": 0.1, "d": -0.6},
        validation={"a": 0.0, "b": 0.2, "d": -0.3},
        true={"a": 3.0, "b": 3.1, "c": 3.1, "d": 2.9},
        same_as={},
    )
    result = R.simulate(R.ACCUMULATION_WITH_RESET, "a", lab, rules(turns=5, confirm_every=1))

    assert [row["parent"] for row in result.turns] == ["a", "a", "a", "b", "d"]
    assert [row["gate"] for row in result.turns] == [
        *[R.NEW_CHALLENGER, R.DROPPED, R.NEW_CHALLENGER, R.NEW_CHALLENGER, R.DROPPED]
    ]
    assert [(row["challenger"], row["champion"]) for row in result.turns] == [
        *[("a", "a"), ("a", "a"), ("b", "a"), ("d", "d"), ("d", "d")]
    ]
    assert [row["verdict"] or row["refusal"] for row in result.confirmations] == [
        *[R.THROWN, R.REFUSE_SAME, R.REFUSE_PAIR, R.KEPT, R.REFUSE_SAME]
    ]
    assert result.checkpoints[-1]["tries"] == 2  # a reset takes no try back
    # b's overfitting is on its confirmation's row, though the reset has put a in its place:
    # 0.3 better on practice, and truly 0.1015 worse (0.1, times the towns' average of 1.015)
    thrown = result.confirmations[0]
    assert thrown["practice_change"] == pytest.approx(-0.3)
    assert thrown["generalization_gap"] == pytest.approx(-0.4015)


def test_one_direct_lifecycle_judges_keeps_throws_away_and_refuses_an_idea_already_judged():
    lab = Lab(
        script={
            1: ("th", ["b"]),  # passes the gate against a, judged and kept
            2: ("tc", ["c"]),  # passes the gate against b, judged and thrown away
            3: ("tc", ["c"]),  # passes again: already judged, refused with no try
            4: ("dow", ["e"]),  # fails the gate: never judged
        },
        practice={"a": 0.0, "b": -0.3, "c": -0.6, "e": 0.1},
        validation={"a": 0.0, "b": -0.3, "c": 0.0},
        true={"a": 3.0, "b": 2.9, "c": 3.0, "e": 3.0},
        same_as={},
    )
    # the direct strategy's gate is 90% whatever challenge_pct is: at 101 no candidate could pass it
    result = R.simulate(R.DIRECT, "a", lab, rules(turns=4, confirm_every=2, challenge_pct=101))

    assert [row["gate"] for row in result.turns] == [R.TO_JUDGE] * 3 + [R.DROPPED]
    assert [row["champion"] for row in result.turns] == ["b"] * 4
    assert all(row["challenger"] == "" for row in result.turns)
    confirmations = [
        (row["turn"], row["challenger"], row["status"], row["refusal"], row["verdict"])
        for row in result.confirmations
    ]
    # confirm_every is not used: every idea through the gate goes to the judge at once
    assert confirmations == [
        (1, "b", R.STARTED, "", R.KEPT),
        (2, "c", R.STARTED, "", R.THROWN),
        (3, "c", R.SKIPPED, R.REFUSE_JUDGED, ""),
    ]
    assert [row["try_number"] for row in result.confirmations[:2]] == [1, 2]
    assert result.checkpoints[-1]["tries"] == 2
