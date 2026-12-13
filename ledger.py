"""The ledger: the record of one task's research.

It has the baseline's row, one row per turn, one row per advance and two rows per
confirmation. A turn explores: it measures a candidate against the challenger on the practice
period, and a candidate that wins often enough becomes the new challenger (docs/adr/0005). A
confirmation has the judge compare the challenger with the champion on the validation period:
its `started` row is written first and is its one try, and its outcome row follows. Two files
in the task's folder hold it:

    state/ledger.tsv    the full ledger: every MAE, validation MAEs included
    agent/ledger.tsv    the agent's ledger: practice numbers, verdicts and lessons, and no
                        number from the validation period

The full ledger is never copied into the agent's workspace. An agent that could read
validation MAEs could pick and combine the ideas that came close to being kept by them,
which is tuning on the judge's period. Practice MAEs are safe to show: the agent has that
period.

This file knows the two formats, the verdicts and what each one means, and how to answer the
questions the loop asks of the ledger: who is the champion, who is the challenger, which
turn number comes next, what the try count is. It never starts the judge and never reads a
task's state/as_of.txt, and it is handed the path of the ledger it works on. The loop hands
it the as-of date, the validation period's length and challenge_pct as plain values, so
everything here can be checked from a few rows of text, with no data store and no Docker.

Only read(), add() and replace_whole() touch a file, and each is given its path. The loop
uses replace_whole() for its model files too. Every other function takes the rows that
read() returns.
"""

import os
import tempfile
from pathlib import Path

# The full ledger's columns. as_of is the as-of date a row was measured under. Rows with
# different as-of dates were measured on different months, so their MAEs can't be
# compared directly.
COLUMNS = [
    "turn",
    "as_of",
    "idea",
    # the practice MAE of the model named in `against`, the one the row's model was measured
    # against. It was called practice_champion before issue #58, in the same place
    "practice_against",
    "practice",
    "practice_wins",
    "val_mae",
    "win_pct",
    "bar_pct",
    "verdict",
    "lesson",
    "reply_check",
    # The margin of error of a judged idea's MAE change, at its confidence level
    # (margin_of_error() in judge.py).
    # It is measured on the validation period, like val_mae, win_pct and bar_pct. A new column
    # goes last: a row written before it existed is then a row with one cell fewer, which
    # read() gives a "-", so no old row is written again.
    "margin",
    # What the row records (docs/adr/0005): START, EXPLORE, CONFIRM or ADVANCE, below.
    "event",
    # The turn of the model the row's model was measured against: on a turn's row, the
    # challenger's it started from (before issue #60, the champion's); on a confirmation's,
    # the champion's. "-" on the other rows.
    "against",
    # A confirmation's number, shared by its two rows: 1, 2, 3 and so on, never reused in a
    # ledger. "-" on every other row.
    "confirmation",
]
# The agent's ledger: the same rows without the four validation columns, reply_check and
# confirmation, in an order that puts what a row records next to its turn.
AGENT_COLUMNS = [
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

# The verdicts: what a row says became of the idea.
START = "start"  # the baseline's row, turn 0
KEPT = "KEPT"  # judged, and it cleared the bar: the new champion
THROWN_AWAY = "thrown away"  # judged, and it did not clear the bar
NEW_CHALLENGER = "new challenger"  # its practice win share reached the task's challenge_pct
DROPPED = "dropped on practice"  # changed, but its practice win share fell short of challenge_pct
NO_CHANGE = "no change"  # model.py came back as the champion, or did not come back
CRASHED = "crashed"  # model.py failed in the loop's practice run or in the judge's run
INVALID_REPLY = "invalid reply"  # the agent's reply did not fit the schema
ADVANCED = "advanced"  # the row an advance adds: the challenger, measured again
STARTED = "started"  # a confirmation's first row, written before the judge is asked: its try

# The events: what a row records, in its event column. The baseline's row has the event START,
# the same word as its verdict. A row written before the event column has a "-" there.
EXPLORE = "explore"  # a turn: the agent explored an idea
CONFIRM = "confirm"  # a confirmation: the judge compared the challenger with the champion
ADVANCE = "advance"  # an advance of the as-of date

# What each verdict means. Whether a row is a try depends on its event too: is_try(), below.
# A confirmation's outcome row has KEPT, THROWN_AWAY or CRASHED, the verdicts a turn of the
# old loop used, and they mean the same here: a confirmation KEPT makes the champion.
#   champion    the row's model became the champion
#   challenger  the row's model became the challenger: the model the next turn starts from
#   turn        the row is a turn, with a turn number
# fmt: off
# (the formatter leaves this table alone: one verdict per line)
VERDICTS = {
    START:          {"champion": True,  "challenger": True,  "turn": True},
    KEPT:           {"champion": True,  "challenger": True,  "turn": True},
    THROWN_AWAY:    {"champion": False, "challenger": False, "turn": True},
    NEW_CHALLENGER: {"champion": False, "challenger": True,  "turn": True},
    DROPPED:        {"champion": False, "challenger": False, "turn": True},
    NO_CHANGE:      {"champion": False, "challenger": False, "turn": True},
    CRASHED:        {"champion": False, "challenger": False, "turn": True},
    INVALID_REPLY:  {"champion": False, "challenger": False, "turn": True},
    ADVANCED:       {"champion": False, "challenger": False, "turn": False},
    STARTED:        {"champion": False, "challenger": False, "turn": True},
}
# fmt: on


def read(path) -> list[dict[str, str]]:
    """Read the rows of the full ledger.

    Parameters
    ----------
    path : Path
        The full ledger's file.

    Returns
    -------
    list[dict[str, str]]
        One row per line after the header, oldest first. Each row gives its cells by column
        name, every cell as text. A row written before the newest columns existed has "-"
        in them, as a cell with nothing in it does.
    """
    lines = Path(path).read_text().strip().splitlines()[1:]
    empty = dict.fromkeys(COLUMNS, "-")
    # strict=False: an old row has fewer cells than there are columns
    return [empty | dict(zip(COLUMNS, line.split("\t"), strict=False)) for line in lines]


def add(path, turn, as_of, idea, verdict, **cells) -> dict[str, str]:
    """Add one row to the full ledger.

    If the file does not exist yet, the header line is written first, so a new ledger gets
    its header and its first row together. If the file is a ledger from before the newest
    columns existed, its header line is brought up to date, and its rows are left as they
    were written, byte for byte. That is one atomic step: the new header, the old rows and
    the new row are written to a temporary file beside the ledger, which then replaces it
    whole (os.replace()). So a crash or Ctrl-C leaves either the old file or the new one,
    never a ledger cut short. A ledger already up to date gets its row appended.

    Parameters
    ----------
    path : Path
        The full ledger's file.
    turn : int or str
        The turn's number, or "-" for a row that is not a turn.
    as_of : str
        The as-of date the row was measured under, written as year-month.
    idea : str
        The idea, in a few words.
    verdict : str
        One of the verdicts in VERDICTS.
    **cells
        The row's other columns by name. Those left out show as "-".

    Returns
    -------
    dict[str, str]
        The row as it was written: every column, each cell one line of text with no tabs.

    Raises
    ------
    ValueError
        If the verdict is not in VERDICTS. A misspelt `started` would not count as a try, so
        the bar would stay lower than it should. Nothing is written.
    """
    if verdict not in VERDICTS:
        raise ValueError(f"{verdict!r} is not a verdict. The verdicts are: {', '.join(VERDICTS)}")
    cells = {"turn": turn, "as_of": as_of, "idea": idea, "verdict": verdict, **cells}
    # one line of text per cell, no tabs
    row = {column: " ".join(str(cells.get(column, "-")).split()) or "-" for column in COLUMNS}
    path = Path(path)
    header = "\t".join(COLUMNS) + "\n"
    line = "\t".join(row.values()) + "\n"
    written = path.read_text() if path.exists() else ""  # the ledger so far
    if written and not written.startswith(header):
        # a ledger from before the newest columns: today's header line over its rows as they are
        replace_whole(path, header + written.split("\n", 1)[1] + line)
        return row
    with path.open("a") as file:
        file.write(("" if written else header) + line)
        # on disk before add() returns: a confirmation's `started` row must outlast a crash
        file.flush()
        os.fsync(file.fileno())
    return row


def replace_whole(path, content) -> None:
    """Replace a file's contents in one atomic step, so it is never left half written.

    The contents go to a temporary file in the same folder, are flushed to disk, and then
    take the file's place with os.replace(), which swaps the two at once. If anything stops
    it before the swap, the temporary file is removed and the file is as it was. The loop
    replaces its model files this way too.

    Parameters
    ----------
    path : Path
        The file. If it does not exist yet, it is made, readable by everyone.
    content : str or bytes
        Its new contents: text is written as UTF-8, bytes as they are.
    """
    path = Path(path)
    data = content.encode() if isinstance(content, str) else content
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        # the file's own permissions, not mkstemp's, which only you could read
        os.chmod(temporary, path.stat().st_mode if path.exists() else 0o644)
        with os.fdopen(descriptor, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:  # an error, or Ctrl-C: the file was never touched
        Path(temporary).unlink(missing_ok=True)
        raise


def champions(rows) -> list[dict[str, str]]:
    """List the rows whose model became the champion.

    Parameters
    ----------
    rows : list[dict[str, str]]
        The full ledger's rows.

    Returns
    -------
    list[dict[str, str]]
        The baseline's row and every KEPT row, oldest first: a confirmation's, or an old
        turn's from before confirmations.
    """
    return [row for row in rows if VERDICTS[row["verdict"]]["champion"]]


def champion(rows) -> dict[str, str]:
    """Find the champion's row.

    Parameters
    ----------
    rows : list[dict[str, str]]
        The full ledger's rows.

    Returns
    -------
    dict[str, str]
        The row of the last idea the judge kept, or the baseline's row if none has been kept.
    """
    return champions(rows)[-1]


def challenger(rows) -> dict[str, str]:
    """Find the challenger's row: the model each exploration turn starts from.

    Parameters
    ----------
    rows : list[dict[str, str]]
        The full ledger's rows.

    Returns
    -------
    dict[str, str]
        The newest row whose verdict makes a challenger: a `new challenger`, a KEPT row or
        the baseline. In a ledger that has explored nothing, that is the champion's row. A
        confirmation's KEPT row names the challenger's own turn: it stays the challenger.
    """
    return [row for row in rows if VERDICTS[row["verdict"]]["challenger"]][-1]


def lineage(rows, turn) -> list[str]:
    """Follow `against` back from a turn, through the exploration turns it was built from.

    Parameters
    ----------
    rows : list[dict[str, str]]
        The full ledger's rows.
    turn : str
        The turn to start from, such as the challenger's.

    Returns
    -------
    list[str]
        Turn numbers, newest first: the turn, the challenger it started from, that one's,
        and so on, ending with the first turn that is no exploration, such as the baseline,
        or that made a champion, such as a kept idea, whose row says explore when run wrote
        it between issues #58 and #60.
    """
    explored = {
        row["turn"]: row
        for row in rows
        if row["event"] == EXPLORE and not VERDICTS[row["verdict"]]["champion"]
    }
    found = [turn]
    while found[-1] in explored:
        found.append(explored[found[-1]]["against"])
    return found


def next_confirmation(rows) -> int:
    """Number the next confirmation: one more than the highest so far, so none is reused.

    Parameters
    ----------
    rows : list[dict[str, str]]
        The full ledger's rows.

    Returns
    -------
    int
        1 if no row has a confirmation number. A confirmation cut short after its `started`
        row still used its number.
    """
    numbers = [int(row["confirmation"]) for row in rows if row["confirmation"] != "-"]
    return max(numbers, default=0) + 1


def started(rows, as_of) -> list[dict[str, str]]:
    """List the confirmations started under one as-of date: their `started` rows.

    Parameters
    ----------
    rows : list[dict[str, str]]
        The full ledger's rows.
    as_of : str
        The as-of date, written as year-month.

    Returns
    -------
    list[dict[str, str]]
        The `started` rows with that as-of date, oldest first, with or without an outcome
        row after them. Each names the challenger's turn in `turn` and the champion's in
        `against`.
    """
    return [
        row
        for row in rows
        if row["event"] == CONFIRM and row["verdict"] == STARTED and row["as_of"] == as_of
    ]


def last_turn(rows) -> int:
    """Find the highest turn number: the next turn is numbered one more.

    Parameters
    ----------
    rows : list[dict[str, str]]
        The full ledger's rows.

    Returns
    -------
    int
        The number. An advance is not a turn, so its row has no number and is skipped. The
        highest, not the newest row's: a confirmation's rows reuse their challenger's
        number (docs/adr/0005).
    """
    return max(int(row["turn"]) for row in rows if VERDICTS[row["verdict"]]["turn"])


def start_as_of(rows) -> str:
    """Find the as-of date the research started under.

    Parameters
    ----------
    rows : list[dict[str, str]]
        The full ledger's rows.

    Returns
    -------
    str
        The as-of date in the baseline's row, written as year-month.
    """
    return rows[0]["as_of"]


def months_between(earlier, later) -> int:
    """Count the months from one month to a later one.

    Parameters
    ----------
    earlier : str
        A month, written as year-month.
    later : str
        Another month, written the same way.

    Returns
    -------
    int
        How many months `later` comes after `earlier`: 0 for the same month, 12 for the
        same month a year on.
    """
    year, month = map(int, earlier.split("-"))
    later_year, later_month = map(int, later.split("-"))
    return 12 * (later_year - year) + (later_month - month)


def faded_count(months_since, validation_months) -> float:
    """Count tries, each for the share of its validation months still in the validation period.

    A try was judged on the validation period of its own as-of date. For every month the as-of date has
    advanced since, one of those months has left the period, and the try counts for that
    much less (docs/adr/0002).

    Example, with a 12-month validation period. A try judged under the current as-of date
    counts 12/12 = 1. One month on, 11 of its 12 months are still in the period, so it counts
    11/12 = 0.92. Six months on it counts 0.5, and 12 or more months on, nothing. So 8 tries
    count 8.00 at first, 8 x 11/12 = 7.33 one month on, and 4.00 six months on.

    The loop's try count (try_count(), below) and the town's simulation's
    (tasks/town/scripts/loop_sim.py) both come from this function, so the rule is written once.

    Parameters
    ----------
    months_since : list[int]
        One number per try: how many months the as-of date has advanced since it was judged.
    validation_months : int
        The validation period's length, in months.

    Returns
    -------
    float
        The try count. It is a whole number as long as no advance has followed a try.
    """
    # for each try, how many of the months it was judged on are still in the validation period
    months_left = [max(0, validation_months - months) for months in months_since]
    return sum(months_left) / validation_months


def is_try(row) -> bool:
    """Say whether a row counts as a try: one comparison on the validation period.

    | The row's event | Its verdict | A try |
    |---|---|---|
    | confirm | started | Yes, once: written before the judge is asked, so a confirmation that crashes or is cut short still counts |
    | confirm | KEPT, thrown away or crashed | No: the outcome of a try already counted |
    | explore, start or advance | any | No: none of them reads the validation period |
    | - (a row from before the event column) | KEPT or thrown away | Yes, as it always has |

    Parameters
    ----------
    row : dict[str, str]
        A row of the full ledger.

    Returns
    -------
    bool
        True if it is a try.
    """
    if row["event"] == CONFIRM:
        return row["verdict"] == STARTED
    if row["event"] == "-":  # an old turn judged its idea on the validation period itself
        return row["verdict"] in (KEPT, THROWN_AWAY)
    return False


def try_count(rows, as_of, validation_months) -> float:
    """Count the tries that still weigh on the validation period. The bar rises with this number.

    Parameters
    ----------
    rows : list[dict[str, str]]
        The full ledger's rows. A row is a try if is_try() says so, and it was judged under
        the as-of date in its own as_of column.
    as_of : str
        The current as-of date, written as year-month.
    validation_months : int
        The validation period's length, in months.

    Returns
    -------
    float
        The try count: faded_count() of the months the as-of date has advanced since each try.
    """
    months_since = [months_between(row["as_of"], as_of) for row in rows if is_try(row)]
    return faded_count(months_since, validation_months)


def agent_copy(rows, challenge_pct, unit) -> str:
    """Write out the agent's ledger from the full ledger's rows.

    It holds practice numbers, verdicts and lessons, and no number measured on the validation
    period: a confirmation's rows show their verdict, and nothing it measured. The two comment
    lines on top say what the agent is up against: the challenger,
    and the practice win share a candidate needs to replace it. Neither names the try count
    or the confidence level, so the judge's numbers can't steer the agent (docs/adr/0005).

    Parameters
    ----------
    rows : list[dict[str, str]]
        The full ledger's rows.
    challenge_pct : float
        The win share over the practice bootstrap resamples a candidate needs to replace
        the challenger, in %: the task's setting.
    unit : str
        The unit of the task's MAE, from its settings: the challenger's MAE is given in it.

    Returns
    -------
    str
        The text of the agent's ledger: two comment lines, a header line and one line per row.
    """
    # the challenger's newest practice MAE: the one in its own row, or in a later advance's
    # row, which measured it again. The newest row of either kind holds it. A confirmation's
    # KEPT row measured nothing on practice, and the challenger stays as it was
    measured = [
        row
        for row in rows
        if row["event"] != CONFIRM
        and (VERDICTS[row["verdict"]]["challenger"] or row["verdict"] == ADVANCED)
    ][-1]
    lines = [
        f"# Challenger: turn {challenger(rows)['turn']},"
        f" practice MAE {measured['practice']} {unit}",
        f"# To replace the challenger, a candidate needs a win share of at least {challenge_pct}%"
        " over the practice bootstrap resamples.",
        "\t".join(AGENT_COLUMNS),
    ]
    lines += ["\t".join(row[column] for column in AGENT_COLUMNS) for row in rows]
    return "\n".join(lines) + "\n"
