"""Proves that the ledger answers the loop's questions as the two ledgers promise. Run it from the repo root:

    uv run pytest tests/test_ledger.py

Every test works on a few rows typed in here, or on a ledger file in a temporary folder.
ledger.py never starts the judge, so this file needs no data store and no Docker, and it
takes under a second.
"""

from pathlib import Path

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


# --- What counts as a try (issue #62) ------------------------------------------------------
# The table in issue #62: a confirmation's `started` row is its one try. Its outcome row is
# not, and neither is any exploration, start or advance row. A row written before the event
# column counts as it always has: KEPT and thrown away.


@pytest.mark.parametrize(
    "event, verdict, counts",
    [
        ("confirm", "started", True),
        ("confirm", "KEPT", False),
        ("confirm", "thrown away", False),
        ("confirm", "crashed", False),
        ("explore", "new challenger", False),
        ("explore", "dropped on practice", False),
        ("explore", "crashed", False),
        ("explore", "KEPT", False),  # as run wrote it between issues #58 and #60
        ("explore", "thrown away", False),
        ("start", "start", False),
        ("advance", "advanced", False),
        ("-", "KEPT", True),
        ("-", "thrown away", True),
        ("-", "start", False),
        ("-", "dropped on practice", False),
        ("-", "crashed", False),
    ],
)
def test_a_row_is_a_try_by_its_event_and_its_verdict(event, verdict, counts):
    assert ledger.is_try(row(1, verdict, event=event)) is counts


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

# The baseline, then 12 turns: 8 tries (2 kept, 6 thrown away), and 4 rows that were never
# judged, so they are not tries.
EIGHT_TRIES = [row(0, "start")] + [
    row(turn, verdict)
    for turn, verdict in enumerate(
        [
            "KEPT",
            "thrown away",
            "dropped on practice",
            "thrown away",
            "crashed",
            "thrown away",
            "KEPT",
            "no change",
            "thrown away",
            "invalid reply",
            "thrown away",
            "thrown away",
        ],
        1,
    )
]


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
        row(1, "thrown away", as_of="2025-12"),  # 6 months before 2026-06: counts 6/12
        row("-", "advanced", as_of="2026-03"),
        row(2, "thrown away", as_of="2026-03"),  # 3 months before: counts 9/12
    ]
    assert ledger.try_count(rows, "2026-06", 12) == 6 / 12 + 9 / 12


# The same eight tries, made by confirmations: each a `started` row and its outcome row.
EIGHT_CONFIRMATIONS = [row(0, "start", event="start")] + [
    row(turn, verdict, event="confirm", against="0", confirmation=number)
    for number, turn in enumerate([1, 3, 4, 6, 7, 9, 11, 12], 1)
    for verdict in ("started", "KEPT" if turn in (1, 7) else "thrown away")
]


@pytest.mark.parametrize(
    "as_of, try_count",
    [("2025-12", "8.00"), ("2026-01", "7.33"), ("2026-06", "4.00"), ("2026-12", "0.00")],
)
def test_eight_confirmations_count_and_fade_as_eight_old_tries_do(as_of, try_count):
    assert f"{ledger.try_count(EIGHT_CONFIRMATIONS, as_of, 12):.2f}" == try_count


def test_a_confirmation_cut_short_after_its_started_row_still_counts_one_try():
    rows = [row(0, "start", event="start"), row(1, "started", event="confirm", confirmation=1)]
    assert ledger.try_count(rows, "2025-12", 12) == 1


def test_old_tries_and_confirmations_count_together():
    rows = [*EIGHT_TRIES, row(13, "started", event="confirm", confirmation=1)]
    rows += [row(13, "thrown away", event="confirm", confirmation=1)]
    assert ledger.try_count(rows, "2025-12", 12) == 9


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

# The baseline, a kept idea, an idea thrown away, an advance, then an idea dropped on practice.
FIVE_ROWS = [
    row(0, "start", practice="5.656", val_mae="5.782", event="start"),
    row(
        1,
        "KEPT",
        event="explore",
        against="0",
        idea="weekday levels",
        practice_against="5.656",
        practice="3.036",
        practice_wins="100.0",
        val_mae="2.915",
        win_pct="100.0",
        bar_pct="95.0",
        margin="0.249",
        lesson="weekdays matter",
        reply_check="ok",
    ),
    row(
        2,
        "thrown away",
        event="explore",
        against="1",
        idea="yesterday's temperature",
        practice_against="3.036",
        practice="3.011",
        practice_wins="93.2",
        val_mae="2.893",
        win_pct="67.91",
        bar_pct="97.5",
        margin="0.087",
        lesson="a small gain",
        reply_check="ok",
    ),
    row("-", "advanced", as_of="2026-06", practice="2.97", val_mae="2.768", event="advance"),
    row(
        3,
        "dropped on practice",
        as_of="2026-06",
        event="explore",
        against="1",
        idea="a linear trend",
        practice_against="2.97",
        practice="2.99",
        practice_wins="31.4",
        lesson="no trend here",
        reply_check="ok",
    ),
]


def test_the_champion_is_the_baseline_until_an_idea_is_kept():
    assert ledger.champion(FIVE_ROWS[:1])["turn"] == "0"


def test_the_champion_is_the_last_kept_idea_and_stays_through_an_advance():
    assert ledger.champion(FIVE_ROWS)["turn"] == "1"


def test_champions_lists_the_baseline_and_every_kept_idea_oldest_first():
    rows = [*FIVE_ROWS, row(4, "KEPT", as_of="2026-06")]
    assert [champion["turn"] for champion in ledger.champions(rows)] == ["0", "1", "4"]


def test_a_confirmation_that_keeps_the_challenger_makes_it_the_champion_as_an_old_kept_row_did():
    rows = [
        *[{**r, "event": "-"} for r in FIVE_ROWS],  # turn 1 kept by an old turn
        row(4, "new challenger", as_of="2026-06", event="explore", against="1"),
        row(4, "started", as_of="2026-06", event="confirm", against="1", confirmation=1),
    ]
    assert ledger.champion(rows)["turn"] == "1"  # started keeps nothing
    rows += [row(4, "KEPT", as_of="2026-06", event="confirm", against="1", confirmation=1)]
    assert ledger.champion(rows)["turn"] == "4"
    assert [champion["turn"] for champion in ledger.champions(rows)] == ["0", "1", "4"]
    assert ledger.challenger(rows)["turn"] == "4"  # the challenger stays as it is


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
    assert ledger.last_turn(FIVE_ROWS[:4]) == 2


def test_the_newest_turn_after_an_advance_carries_on_from_the_number_before_it():
    assert ledger.last_turn(FIVE_ROWS) == 3


def test_the_research_started_under_the_as_of_date_in_the_baselines_row():
    assert ledger.start_as_of(FIVE_ROWS) == "2025-12"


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


def test_a_kept_idea_is_the_challenger_too_until_a_candidate_beats_it():
    # an old ledger's rows: no new challenger yet, so the champion is the challenger
    assert ledger.challenger(FIVE_ROWS)["turn"] == "1"


def test_following_against_rebuilds_a_challengers_lineage_back_to_the_champion():
    # turn 3 started from turn 1, which started from the baseline
    assert ledger.lineage(EXPLORED, "3") == ["3", "1", "0"]


def test_a_lineage_stops_at_a_row_that_is_no_exploration_such_as_an_old_kept_idea():
    # turn 1 of FIVE_ROWS was kept by an old turn, which the ledger counts as the champion
    rows = [
        *[{**r, "event": "-"} for r in FIVE_ROWS],  # as the town's old rows read
        row(4, "new challenger", as_of="2026-06", event="explore", against="1"),
        row(5, "new challenger", as_of="2026-06", event="explore", against="4"),
    ]
    assert ledger.lineage(rows, "5") == ["5", "4", "1"]


def test_a_lineage_stops_at_a_kept_idea_whose_row_says_explore():
    # run wrote a kept idea's row with event explore between issues #58 and #60, as turn 1
    # of FIVE_ROWS: it made the champion, so the lineage ends there, not at the baseline
    rows = [
        *FIVE_ROWS,
        row(4, "new challenger", as_of="2026-06", event="explore", against="1"),
        row(5, "new challenger", as_of="2026-06", event="explore", against="4"),
    ]
    assert ledger.lineage(rows, "5") == ["5", "4", "1"]


def test_exploration_counts_no_try():
    assert ledger.try_count(EXPLORED, "2026-06", 12) == 0


def test_the_next_turn_follows_the_highest_turn_number_not_the_newest_rows():
    # a confirmation's rows will reuse their challenger's turn number (issue #56)
    rows = [*EXPLORED, row(3, "thrown away", as_of="2026-06")]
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


def test_a_new_ledgers_header_line_keeps_the_old_positions_and_ends_with_the_three_new_columns(
    tmp_path,
):
    # practice_against is where practice_champion was (issue #58)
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
    ledger.add(path, 1, "2025-12", "weekday levels", "KEPT")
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


# --- The margin of error: the full ledger's newest column (issue #32) -----------------------
# It is the last column, so a row written before it existed is a row with one cell fewer, and
# no old row has to be written again.


def test_the_margin_of_error_follows_reply_check_and_is_not_in_the_agents_ledger():
    # it was the last column until issue #58 added three after it
    assert ledger.COLUMNS[ledger.COLUMNS.index("reply_check") + 1] == "margin"
    assert "margin" not in ledger.AGENT_COLUMNS


def test_a_judged_ideas_row_holds_its_margin_of_error(tmp_path):
    path = tmp_path / "ledger.tsv"
    ledger.add(path, 0, "2025-12", "baseline", "start", val_mae=2.915)
    ledger.add(path, 1, "2025-12", "an idea", "thrown away", val_mae=2.847, margin=0.141)
    assert [row["margin"] for row in ledger.read(path)] == ["-", "0.141"]


# A full ledger as the loop wrote it before the margin column: the header and two rows.
OLD_LEDGER = [
    "turn\tas_of\tidea\tpractice_champion\tpractice\tpractice_wins\tval_mae\twin_pct\tbar_pct\tverdict\tlesson\treply_check",
    "0\t2025-12\tbaseline\t-\t5.656\t-\t5.782\t-\t-\tstart\t-\t-",
    "1\t2025-12\tweekday levels\t5.656\t3.036\t100.0\t2.915\t100.0\t95.0\tKEPT\tweekdays matter\tok",
]


@pytest.fixture
def old_ledger(tmp_path) -> Path:
    """Write OLD_LEDGER to a file: a ledger from before the margin column.

    Parameters
    ----------
    tmp_path : Path
        pytest's own fixture: a temporary folder.

    Returns
    -------
    Path
        The ledger's file.
    """
    path = tmp_path / "ledger.tsv"
    path.write_text("\n".join(OLD_LEDGER) + "\n")
    return path


def test_a_row_written_before_the_margin_column_reads_with_an_empty_margin(old_ledger):
    rows = ledger.read(old_ledger)
    assert [row["margin"] for row in rows] == ["-", "-"]
    assert rows[1] == row(
        1,
        "KEPT",
        idea="weekday levels",
        practice_against="5.656",
        practice="3.036",
        practice_wins="100.0",
        val_mae="2.915",
        win_pct="100.0",
        bar_pct="95.0",
        lesson="weekdays matter",
        reply_check="ok",
    )


def test_a_new_row_in_an_old_ledger_leaves_the_old_rows_as_they_were_written(old_ledger):
    ledger.add(old_ledger, 2, "2025-12", "an idea", "thrown away", val_mae=2.893, margin=0.087)
    lines = old_ledger.read_text().splitlines()
    assert lines[1:3] == OLD_LEDGER[1:]  # not one character of an old row has changed
    assert ledger.read(old_ledger)[2]["margin"] == "0.087"
    assert len(lines) == 4


def test_a_new_row_in_an_old_ledger_brings_the_header_line_up_to_date(old_ledger):
    # or the new row's margin would sit under no column name
    ledger.add(old_ledger, 2, "2025-12", "an idea", "thrown away", margin=0.087)
    assert old_ledger.read_text().splitlines()[0] == "\t".join(ledger.COLUMNS)
    assert [row["margin"] for row in ledger.read(old_ledger)] == ["-", "-", "0.087"]


def test_bringing_an_old_header_up_to_date_is_one_atomic_step_so_a_failure_leaves_the_file_whole(
    old_ledger, monkeypatch
):
    # the file is replaced whole, never truncated and rewritten: if the swap fails, as a
    # crash or Ctrl-C at that moment would, the record is exactly as it was
    before = old_ledger.read_bytes()

    def swap_fails(source, target) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(ledger.os, "replace", swap_fails)
    with pytest.raises(KeyboardInterrupt):
        ledger.add(old_ledger, 2, "2025-12", "an idea", "no change")
    assert old_ledger.read_bytes() == before
    assert sorted(path.name for path in old_ledger.parent.iterdir()) == ["ledger.tsv"]


def test_an_old_header_brought_up_to_date_keeps_every_old_row_byte_for_byte(old_ledger):
    before = old_ledger.read_text().splitlines()
    ledger.add(old_ledger, 2, "2025-12", "an idea", "no change")
    after = old_ledger.read_text().splitlines()
    assert after[0] == "\t".join(ledger.COLUMNS)
    assert after[1:-1] == before[1:]
    assert sorted(path.name for path in old_ledger.parent.iterdir()) == ["ledger.tsv"]


# --- The event, against and confirmation columns (issue #58) -------------------------------
# A full ledger as the loop wrote it before them: its practice_against was then called
# practice_champion. The baseline, a kept idea, an idea thrown away, an advance.
LEDGER_BEFORE_58 = [
    "turn\tas_of\tidea\tpractice_champion\tpractice\tpractice_wins\tval_mae\twin_pct\tbar_pct\tverdict\tlesson\treply_check\tmargin",
    "0\t2025-12\tbaseline\t-\t5.656\t-\t5.782\t-\t-\tstart\t-\t-\t-",
    "1\t2025-12\tweekday levels\t5.656\t3.036\t100.0\t2.915\t100.0\t95.0\tKEPT\tweekdays matter\tok\t0.249",
    "2\t2025-12\tyesterday's temperature\t3.036\t3.011\t93.2\t2.893\t67.91\t97.5\tthrown away\ta small gain\tok\t0.087",
    "-\t2026-06\tadvanced\t-\t2.97\t-\t2.768\t-\t-\tadvanced\t-\t-\t-",
]


@pytest.fixture
def ledger_before_58(tmp_path) -> Path:
    """Write LEDGER_BEFORE_58 to a file: a ledger from before the event column.

    Parameters
    ----------
    tmp_path : Path
        pytest's own fixture: a temporary folder.

    Returns
    -------
    Path
        The ledger's file.
    """
    path = tmp_path / "ledger.tsv"
    path.write_text("\n".join(LEDGER_BEFORE_58) + "\n")
    return path


def test_a_row_written_before_the_event_column_reads_a_dash_in_the_three_new_columns(
    ledger_before_58,
):
    rows = ledger.read(ledger_before_58)
    assert [cells(row, "event", "against", "confirmation") for row in rows] == [["-"] * 3] * 4


def test_its_practice_champion_cell_reads_as_practice_against(ledger_before_58):
    assert [row["practice_against"] for row in ledger.read(ledger_before_58)] == [
        "-",
        "5.656",
        "3.036",
        "-",
    ]


def test_its_try_count_champion_and_newest_turn_come_out_as_before(ledger_before_58):
    rows = ledger.read(ledger_before_58)
    # two tries judged under 2025-12, six months back from 2026-06: 2 x 6/12
    assert ledger.try_count(rows, "2026-06", 12) == 1.0
    assert ledger.champion(rows)["turn"] == "1"
    assert ledger.last_turn(rows) == 2


def test_a_new_row_in_a_ledger_from_before_the_event_column_leaves_its_rows_as_written(
    ledger_before_58,
):
    ledger.add(ledger_before_58, 3, "2026-06", "an idea", "no change", event="explore", against=1)
    lines = ledger_before_58.read_text().splitlines()
    assert lines[1:5] == LEDGER_BEFORE_58[1:]  # not one character of an old row has changed
    assert lines[0].split("\t")[-3:] == ["event", "against", "confirmation"]
    assert cells(ledger.read(ledger_before_58)[4], "event", "against", "confirmation") == [
        "explore",
        "1",
        "-",
    ]


# --- The agent's ledger -----------------------------------------------------------------

AGENTS_COPY = ledger.agent_copy(FIVE_ROWS, challenge_pct=90, unit="MWh").splitlines()


def test_the_agents_copy_starts_with_two_comment_lines_the_challenger_and_the_threshold():
    assert AGENTS_COPY[:2] == [
        # after an advance, the challenger's practice score is the one in the advance's row
        "# Challenger: turn 1, practice MAE 2.97 MWh",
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
    # every val_mae, win_pct, bar_pct and margin in FIVE_ROWS that is not also a practice number
    validation_numbers = [
        *["5.782", "2.915", "2.893", "67.91", "97.5", "95.0", "2.768"],
        *["0.249", "0.087"],  # the two margins of error
    ]
    assert [number for number in validation_numbers if number in "\n".join(AGENTS_COPY)] == []


def test_the_agents_copy_has_one_row_per_ledger_row_with_practice_numbers_and_the_verdict():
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
            "KEPT",
            "weekdays matter",
        ],
        [
            "2",
            "explore",
            "2025-12",
            "yesterday's temperature",
            "1",
            "3.036",
            "3.011",
            "93.2",
            "thrown away",
            "a small gain",
        ],
        ["-", "advance", "2026-06", "-", "-", "-", "2.97", "-", "advanced", "-"],
        [
            "3",
            "explore",
            "2026-06",
            "a linear trend",
            "1",
            "2.97",
            "2.99",
            "31.4",
            "dropped on practice",
            "no trend here",
        ],
    ]


def test_the_agents_copy_ends_with_a_new_line():
    assert ledger.agent_copy(FIVE_ROWS, challenge_pct=90, unit="MWh").endswith("\n")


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
