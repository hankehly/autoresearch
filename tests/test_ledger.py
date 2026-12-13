"""Proves that the ledger answers the loop's questions as the two ledgers promise. Run it from the repo root:

    uv run pytest tests/test_ledger.py

Every test works on a few rows typed in here, or on a ledger file in a temporary folder.
ledger.py never starts the judge, so this file needs no data store and no Docker, and it
takes under a second.
"""

import pytest

import ledger


@pytest.fixture(scope="session", autouse=True)
def images() -> None:
    """Take the place of conftest.py's fixture of the same name, which builds the Docker
    images before the first test. Nothing here uses them, so this file passes with Docker
    stopped."""


def row(turn, verdict, as_of="2025-12", **cells) -> dict[str, str]:
    """A row as ledger.read() returns it: every column, as text, "-" where nothing is given."""
    given = {"turn": turn, "as_of": as_of, "verdict": verdict, **cells}
    return {column: str(given.get(column, "-")) for column in ledger.COLUMNS}


def cells(row, *names) -> list[str]:
    """The cells of a row with these column names, in this order."""
    return [row[name] for name in names]


# --- The verdicts, and what each one means ----------------------------------------------


def test_there_are_ten_verdicts():
    assert list(ledger.VERDICTS) == [
        "start",
        "KEPT",
        "thrown away",
        "new challenger",
        "dropped on practice",
        "no change",
        "crashed",
        "invalid reply",
        "advanced",
        "started",
    ]


def test_only_started_counts_as_a_try():
    # a confirmation's first row, written before the judge is asked: its one try
    assert [verdict for verdict, means in ledger.VERDICTS.items() if means["try"]] == ["started"]


def test_only_start_and_kept_make_a_champion():
    assert [verdict for verdict, means in ledger.VERDICTS.items() if means["champion"]] == [
        "start",
        "KEPT",
    ]


def test_only_start_kept_and_new_challenger_make_a_challenger():
    # a kept idea is the champion, and the challenger too, until a candidate beats it
    assert [verdict for verdict, means in ledger.VERDICTS.items() if means["challenger"]] == [
        "start",
        "KEPT",
        "new challenger",
    ]


def test_every_verdict_but_advanced_is_a_turn():
    assert [verdict for verdict, means in ledger.VERDICTS.items() if not means["turn"]] == [
        "advanced"
    ]


# --- The try count: a try counts for less as its validation months leave (issue #5) --------
# The table in issue #5. Eight tries under the as-of date 2025-12 count 8.00. One month on,
# 11 of the 12 months they were judged on are still in the validation period, so they count
# 8 x 11/12 = 7.33. Six months on they count 4.00, and twelve or more months on, nothing.

# The baseline, then 12 exploration turns and 8 confirmations: 2 kept, 5 thrown away and 1
# crashed. Each confirmation's started row is a try; its outcome row and the turns are not.
EIGHT_TRIES = [row(0, "start", event="start")]
for turn, verdict in enumerate(
    [
        "new challenger",
        "dropped on practice",
        "new challenger",
        "crashed",
        "new challenger",
        "no change",
        "new challenger",
        "invalid reply",
        "new challenger",
        "new challenger",
        "new challenger",
        "new challenger",
    ],
    1,
):
    EIGHT_TRIES.append(row(turn, verdict, event="explore"))
for number, (turn, outcome) in enumerate(
    zip(
        [1, 3, 5, 7, 9, 10, 11, 12],
        [
            "KEPT",
            "thrown away",
            "crashed",
            "thrown away",
            "KEPT",
            "thrown away",
            "thrown away",
            "thrown away",
        ],
        strict=True,
    ),
    1,
):
    for verdict in ("started", outcome):
        EIGHT_TRIES.append(row(turn, verdict, event="confirm", confirmation=number))


@pytest.mark.parametrize(
    "as_of, months_on, try_count",
    [
        ("2025-12", 0, "8.00"),
        ("2026-01", 1, "7.33"),
        ("2026-06", 6, "4.00"),
        ("2026-12", 12, "0.00"),
        ("2027-01", 13, "0.00"),
    ],
)
def test_eight_tries_count_for_less_with_every_month_the_as_of_date_has_advanced(
    as_of, months_on, try_count
):
    # to two decimals, as the agent's ledger shows it
    assert f"{ledger.try_count(EIGHT_TRIES, as_of, 12):.2f}" == try_count


def test_the_try_count_is_a_whole_number_as_long_as_no_advance_has_followed_a_try():
    assert ledger.try_count(EIGHT_TRIES, "2025-12", 12) == 8


def test_an_advanced_row_is_not_a_try():
    rows = [*EIGHT_TRIES, row("-", "advanced", as_of="2026-01")]
    assert ledger.try_count(rows, "2026-01", 12) == ledger.try_count(EIGHT_TRIES, "2026-01", 12)


def test_each_try_fades_from_the_as_of_date_in_its_own_row():
    rows = [
        row(0, "start"),
        row(1, "started", as_of="2025-12", event="confirm"),  # 6 months before 2026-06: 6/12
        row(1, "thrown away", as_of="2025-12", event="confirm"),
        row("-", "advanced", as_of="2026-03", event="advance"),
        row(2, "started", as_of="2026-03", event="confirm"),  # 3 months before: counts 9/12
        row(2, "thrown away", as_of="2026-03", event="confirm"),
    ]
    assert ledger.try_count(rows, "2026-06", 12) == 6 / 12 + 9 / 12


def test_a_confirmation_cut_short_after_its_started_row_still_counts_one_try():
    rows = [row(0, "start", event="start"), row(1, "started", event="confirm", confirmation=1)]
    assert ledger.try_count(rows, "2025-12", 12) == 1


def test_with_a_24_month_validation_period_a_try_fades_half_as_fast():
    # 6 months on, 18 of each try's 24 months are still in the period: 8 x 18/24 = 6
    assert ledger.try_count(EIGHT_TRIES, "2026-06", 24) == 6


def test_faded_count_is_the_same_rule_on_plain_numbers_of_months():
    # what tasks/town/scripts/loop_sim.py calls: 12/12 + 11/12 + 6/12 + 0 + 0
    assert ledger.faded_count([0, 1, 6, 12, 13], 12) == 29 / 12


@pytest.mark.parametrize(
    "earlier, later, months",
    [
        ("2025-12", "2025-12", 0),
        ("2025-12", "2026-01", 1),
        ("2025-12", "2026-12", 12),
        ("2024-07", "2026-06", 23),
    ],
)
def test_months_between_counts_across_a_year_end(earlier, later, months):
    assert ledger.months_between(earlier, later) == months


# --- The champion, the newest turn and the as-of date the research started under ----------

# The baseline; turn 1, confirmed and kept; turn 2, confirmed and thrown away; an advance;
# then turn 3, dropped on practice.
C1 = "confirmation 1: the challenger (turn 1) against the champion (turn 0)"
C2 = "confirmation 2: the challenger (turn 2) against the champion (turn 1)"
LEDGER = [
    row(0, "start", practice="5.656", event="start"),
    row(
        1,
        "new challenger",
        event="explore",
        against="0",
        idea="weekday levels",
        practice_against="5.656",
        practice="3.036",
        practice_wins="100.0",
        lesson="weekdays matter",
        reply_check="ok",
    ),
    row(1, "started", event="confirm", against="0", confirmation="1", idea=C1),
    row(
        1,
        "KEPT",
        event="confirm",
        against="0",
        confirmation="1",
        idea=C1,
        val_mae="2.915",
        win_pct="100.0",
        bar_pct="95.0",
        margin="0.249",
    ),
    row(
        2,
        "new challenger",
        event="explore",
        against="1",
        idea="yesterday's temperature",
        practice_against="3.036",
        practice="3.011",
        practice_wins="93.2",
        lesson="a small gain",
        reply_check="ok",
    ),
    row(2, "started", event="confirm", against="1", confirmation="2", idea=C2),
    row(
        2,
        "thrown away",
        event="confirm",
        against="1",
        confirmation="2",
        idea=C2,
        val_mae="2.893",
        win_pct="67.91",
        bar_pct="97.5",
        margin="0.087",
    ),
    row("-", "advanced", as_of="2026-06", practice="2.97", event="advance"),
    row(
        3,
        "dropped on practice",
        as_of="2026-06",
        event="explore",
        against="2",
        idea="a linear trend",
        practice_against="2.97",
        practice="2.99",
        practice_wins="31.4",
        lesson="no trend here",
        reply_check="ok",
    ),
]


def test_the_champion_is_the_baseline_until_a_confirmation_keeps_the_challenger():
    assert ledger.champion(LEDGER[:1])["turn"] == "0"
    assert ledger.champion(LEDGER[:3])["turn"] == "0"  # started keeps nothing


def test_the_champion_is_the_last_kept_challenger_and_stays_through_an_advance():
    assert ledger.champion(LEDGER)["turn"] == "1"


def test_champions_lists_the_baseline_and_every_kept_challenger_oldest_first():
    rows = [*LEDGER, row(4, "KEPT", as_of="2026-06", event="confirm", confirmation="3")]
    assert [champion["turn"] for champion in ledger.champions(rows)] == ["0", "1", "4"]


def test_a_kept_challenger_stays_the_challenger_until_a_candidate_beats_it():
    assert ledger.challenger(LEDGER[:4])["turn"] == "1"
    assert ledger.challenger(LEDGER)["turn"] == "2"


def test_a_confirmation_thrown_away_or_crashed_changes_neither_model():
    for outcome in ("thrown away", "crashed"):
        rows = [*EXPLORED, row(3, "started", event="confirm", against="0", confirmation=1)]
        rows += [row(3, outcome, event="confirm", against="0", confirmation=1)]
        assert ledger.champion(rows)["turn"] == "0"
        assert ledger.challenger(rows)["turn"] == "3"


def test_the_first_confirmation_is_number_1():
    assert ledger.next_confirmation(EXPLORED) == 1


def test_confirmation_numbers_follow_the_highest_and_a_lone_started_row_uses_one_up():
    rows = [*EXPLORED, row(3, "started", event="confirm", confirmation=1)]  # cut short
    assert ledger.next_confirmation(rows) == 2
    rows += [row(3, "started", event="confirm", confirmation=2)]
    rows += [row(3, "thrown away", event="confirm", confirmation=2)]
    assert ledger.next_confirmation(rows) == 3


def test_a_confirmation_reuses_its_challengers_turn_number_so_the_next_turn_is_unchanged():
    rows = [*EXPLORED, row(3, "started", as_of="2026-06", event="confirm", confirmation=1)]
    assert ledger.last_turn(rows) == ledger.last_turn(EXPLORED) == 4


def test_started_lists_the_confirmations_started_under_one_as_of_date():
    rows = [
        *EXPLORED,
        row(3, "started", as_of="2025-12", event="confirm", against="0", confirmation=1),
        row(3, "thrown away", as_of="2025-12", event="confirm", against="0", confirmation=1),
        row(3, "started", as_of="2026-06", event="confirm", against="0", confirmation=2),
    ]
    assert [r["confirmation"] for r in ledger.started(rows, "2026-06")] == ["2"]
    assert [r["confirmation"] for r in ledger.started(rows, "2025-12")] == ["1"]


def test_the_newest_turn_skips_an_advances_row_which_has_no_number():
    assert ledger.last_turn(LEDGER[:8]) == 2


def test_the_newest_turn_after_an_advance_carries_on_from_the_number_before_it():
    assert ledger.last_turn(LEDGER) == 3


def test_the_research_started_under_the_as_of_date_in_the_baselines_row():
    assert ledger.start_as_of(LEDGER) == "2025-12"


# --- The challenger: built up by exploration turns (issue #60) -------------------------------
# The baseline, then four exploration turns: two candidates beat the challenger of their day,
# one fell short and one crashed. Each row's `against` names the challenger it started from.
EXPLORED = [
    row(0, "start", practice="5.656", event="start"),
    row(1, "new challenger", event="explore", against="0", practice="3.036", practice_wins="100.0"),
    row(
        2,
        "dropped on practice",
        event="explore",
        against="1",
        practice="3.05",
        practice_wins="40.0",
    ),
    row("-", "advanced", as_of="2026-06", practice="2.97", event="advance"),
    row(3, "new challenger", as_of="2026-06", event="explore", against="1", practice="2.88"),
    row(4, "crashed", as_of="2026-06", event="explore", against="3"),
]


def test_the_challenger_is_the_baseline_until_a_candidate_beats_it():
    assert ledger.challenger(EXPLORED[:1])["turn"] == "0"


def test_the_challenger_is_the_newest_new_challenger_and_a_later_row_leaves_it():
    assert ledger.challenger(EXPLORED[:3])["turn"] == "1"
    assert ledger.challenger(EXPLORED)["turn"] == "3"


def test_exploration_never_changes_the_champion():
    assert ledger.champion(EXPLORED)["turn"] == "0"


def test_following_against_rebuilds_a_challengers_lineage_back_to_the_baseline():
    # turn 3 started from turn 1, which started from the baseline
    assert ledger.lineage(EXPLORED, "3") == ["3", "1", "0"]


def test_a_lineage_walks_on_past_a_confirmation_to_the_baseline():
    # turn 4 started from turn 2, which started from turn 1, the champion since confirmation 1
    rows = [*LEDGER, row(4, "new challenger", as_of="2026-06", event="explore", against="2")]
    assert ledger.lineage(rows, "4") == ["4", "2", "1", "0"]


def test_exploration_counts_no_try():
    assert ledger.try_count(EXPLORED, "2026-06", 12) == 0


def test_the_next_turn_follows_the_highest_turn_number_not_the_newest_rows():
    # a confirmation's rows reuse their challenger's turn number
    rows = [*EXPLORED, row(3, "thrown away", as_of="2026-06", event="confirm")]
    assert ledger.last_turn(rows) == 4


# --- The full ledger's file: add() and read() -------------------------------------------


def test_add_gives_a_new_ledger_its_header_line_and_its_first_row_together(tmp_path):
    path = tmp_path / "ledger.tsv"
    ledger.add(
        path, 0, "2025-12", "baseline", "start", practice=5.656, val_mae=5.782, event="start"
    )
    assert path.read_text().splitlines() == [
        "\t".join(ledger.COLUMNS),
        "0\t2025-12\tbaseline\t-\t5.656\t-\t5.782\t-\t-\tstart\t-\t-\t-\tstart\t-\t-",
    ]


def test_a_new_ledgers_header_line_names_the_sixteen_columns(tmp_path):
    path = tmp_path / "ledger.tsv"
    ledger.add(path, 0, "2025-12", "baseline", "start")
    assert path.read_text().splitlines()[0].split("\t") == [
        "turn",
        "as_of",
        "idea",
        "practice_against",
        "practice",
        "practice_wins",
        "val_mae",
        "win_pct",
        "bar_pct",
        "verdict",
        "lesson",
        "reply_check",
        "margin",
        "event",
        "against",
        "confirmation",
    ]


def test_add_writes_the_header_line_once(tmp_path):
    path = tmp_path / "ledger.tsv"
    ledger.add(path, 0, "2025-12", "baseline", "start")
    ledger.add(path, 1, "2025-12", "weekday levels", "new challenger")
    assert path.read_text().count("turn\tas_of") == 1


def test_add_returns_the_row_it_wrote_with_a_dash_in_every_cell_left_out(tmp_path):
    written = ledger.add(tmp_path / "ledger.tsv", 3, "2025-12", "an idea", "no change")
    assert written == row(3, "no change", idea="an idea")


def test_read_gives_back_the_rows_add_wrote(tmp_path):
    path = tmp_path / "ledger.tsv"
    first = ledger.add(path, 0, "2025-12", "baseline", "start", practice=5.656)
    second = ledger.add(path, "-", "2026-06", "advanced", "advanced", practice=2.97)
    assert ledger.read(path) == [first, second]


def test_an_idea_with_tabs_and_new_lines_stays_one_cell(tmp_path):
    path = tmp_path / "ledger.tsv"
    ledger.add(path, 1, "2025-12", "weekday\tlevels\nand  more", "no change", lesson="\n")
    assert ledger.read(path)[0]["idea"] == "weekday levels and more"
    assert ledger.read(path)[0]["lesson"] == "-"  # a cell with nothing in it shows as a dash


def test_add_stops_on_a_verdict_that_is_not_in_the_table_and_writes_nothing(tmp_path):
    path = tmp_path / "ledger.tsv"
    with pytest.raises(ValueError, match="'thrown out' is not a verdict"):
        ledger.add(path, 1, "2025-12", "an idea", "thrown out")
    assert not path.exists()


# --- The margin of error (issue #32) ---------------------------------------------------------


def test_the_margin_of_error_follows_reply_check_and_is_not_in_the_agents_ledger():
    assert ledger.COLUMNS[ledger.COLUMNS.index("reply_check") + 1] == "margin"
    assert "margin" not in ledger.AGENT_COLUMNS


def test_a_judged_ideas_row_holds_its_margin_of_error(tmp_path):
    path = tmp_path / "ledger.tsv"
    ledger.add(path, 0, "2025-12", "baseline", "start", val_mae=2.915)
    ledger.add(
        path, 1, "2025-12", "an idea", "thrown away", val_mae=2.847, margin=0.141, event="confirm"
    )
    assert [row["margin"] for row in ledger.read(path)] == ["-", "0.141"]


# --- The agent's ledger -----------------------------------------------------------------

AGENTS_COPY = ledger.agent_copy(LEDGER, challenge_pct=90, unit="MWh").splitlines()


def test_the_agents_copy_starts_with_two_comment_lines_the_challenger_and_the_threshold():
    assert AGENTS_COPY[:2] == [
        # after an advance, the challenger's practice score is the one in the advance's row
        "# Challenger: turn 2, practice MAE 2.97 MWh",
        "# To replace the challenger, a candidate needs a win share of at least 90% over the practice bootstrap resamples.",
    ]


def test_the_agents_copy_names_no_try_count_and_no_confidence_level():
    assert [line for line in AGENTS_COPY if "Try count" in line or "Confidence" in line] == []


def test_before_any_advance_the_challengers_practice_score_is_the_one_in_its_own_row():
    lines = ledger.agent_copy(EXPLORED[:3], challenge_pct=85, unit="MWh").splitlines()
    assert lines[:2] == [
        "# Challenger: turn 1, practice MAE 3.036 MWh",
        "# To replace the challenger, a candidate needs a win share of at least 85% over the practice bootstrap resamples.",
    ]


def test_a_new_challenger_after_an_advance_brings_its_own_practice_score():
    lines = ledger.agent_copy(EXPLORED, challenge_pct=90, unit="GW").splitlines()
    assert lines[0] == "# Challenger: turn 3, practice MAE 2.88 GW"


def test_the_agents_copy_has_no_validation_column():
    assert AGENTS_COPY[2].split("\t") == [
        "turn",
        "event",
        "as_of",
        "idea",
        "against",
        "practice_against",
        "practice",
        "practice_wins",
        "verdict",
        "lesson",
    ]


def test_the_agents_copy_holds_no_number_from_the_validation_period():
    # every val_mae, win_pct, bar_pct and margin in LEDGER that is not also a practice number
    validation_numbers = [
        *["2.915", "2.893", "67.91", "97.5", "95.0"],
        *["0.249", "0.087"],  # the two margins of error
    ]
    assert [number for number in validation_numbers if number in "\n".join(AGENTS_COPY)] == []


def test_the_agents_copy_has_one_row_per_ledger_row_with_practice_numbers_and_the_verdict():
    confirmed = ["confirm", "2025-12"]
    no_practice = ["-", "-", "-"]
    assert [line.split("\t") for line in AGENTS_COPY[3:]] == [
        ["0", "start", "2025-12", "-", "-", "-", "5.656", "-", "start", "-"],
        [
            "1",
            "explore",
            "2025-12",
            "weekday levels",
            "0",
            "5.656",
            "3.036",
            "100.0",
            "new challenger",
            "weekdays matter",
        ],
        ["1", *confirmed, C1, "0", *no_practice, "started", "-"],
        ["1", *confirmed, C1, "0", *no_practice, "KEPT", "-"],
        [
            "2",
            "explore",
            "2025-12",
            "yesterday's temperature",
            "1",
            "3.036",
            "3.011",
            "93.2",
            "new challenger",
            "a small gain",
        ],
        ["2", *confirmed, C2, "1", *no_practice, "started", "-"],
        ["2", *confirmed, C2, "1", *no_practice, "thrown away", "-"],
        ["-", "advance", "2026-06", "-", "-", "-", "2.97", "-", "advanced", "-"],
        [
            "3",
            "explore",
            "2026-06",
            "a linear trend",
            "2",
            "2.97",
            "2.99",
            "31.4",
            "dropped on practice",
            "no trend here",
        ],
    ]


def test_the_agents_copy_ends_with_a_new_line():
    assert ledger.agent_copy(LEDGER, challenge_pct=90, unit="MWh").endswith("\n")


# --- The agent's copy of a confirmation's rows (issue #62) ----------------------------------

CONFIRMED = [
    *EXPLORED,
    row(
        3,
        "started",
        as_of="2026-06",
        event="confirm",
        against="0",
        confirmation="1",
        idea="confirmation 1: the challenger (turn 3) against the champion (turn 0)",
    ),
    row(
        3,
        "KEPT",
        as_of="2026-06",
        event="confirm",
        against="0",
        confirmation="1",
        idea="confirmation 1: the challenger (turn 3) against the champion (turn 0)",
        val_mae="2.811",
        win_pct="99.87",
        bar_pct="95.0",
        margin="0.123",
    ),
]
CONFIRMED_COPY = ledger.agent_copy(CONFIRMED, challenge_pct=90, unit="GW").splitlines()


def test_the_agents_copy_shows_a_confirmations_two_rows_with_their_verdicts():
    assert [line.split("\t") for line in CONFIRMED_COPY[-2:]] == [
        [
            "3",
            "confirm",
            "2026-06",
            "confirmation 1: the challenger (turn 3) against the champion (turn 0)",
            "0",
            "-",
            "-",
            "-",
            verdict,
            "-",
        ]
        for verdict in ("started", "KEPT")
    ]


def test_the_agents_copy_holds_no_validation_number_from_a_confirmation():
    copy = "\n".join(CONFIRMED_COPY)
    assert [number for number in ("2.811", "99.87", "95.0", "0.123") if number in copy] == []


def test_after_a_kept_confirmation_the_agents_copy_still_gives_the_challengers_practice_mae():
    # the confirmation's rows hold no practice MAE: the challenger's is in its own row
    assert CONFIRMED_COPY[0] == "# Challenger: turn 3, practice MAE 2.88 GW"
