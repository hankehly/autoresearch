"""Proves that a turn of the loop is logged the way the ledgers promise. Run it from the repo root:

    uv run pytest tests/test_loop.py

Every turn here is a real loop.turn() on the test file's own task folder (see task in
conftest.py). A turn is handed its agent and its judge, and the agent is always a stand-in
that changes model.py and returns a reply, as Claude Code would. So no login token is needed,
and nothing in tasks/town is touched.

On 2 of the 14 turns the judge is the real one, with the real model sandbox: turn 1 (kept)
and turn 11 (model.py crashes in the judge's run). They prove that the loop asks the real
judge the right way and reads its answers. On the other 12 turns the judge is a stand-in
too: it gives fixed, made-up answers, and it stops the test if a turn asks a question it
should not. Those turns prove the loop's own rules: which verdict and which ledger row
follow from a reply and the judge's numbers. They do not prove the judge, which the first
tests in this file do. Whatever a turn is handed, brief() and loop.log() ask the real
judge for the periods and the bar: neither question needs the model sandbox.

loop.start() is handed a judge too: one that writes down each question and passes it on to
the real judge. So the tests can show that it scores the baseline on the practice period
only, never on the validation period (docs/adr/0005).

The task's as-of date is 2025-12, so the scores expected here stay right after the town's
own has advanced. About 1 minute.

The 14 turns are played once, in order, by the `turns` fixture, which records what each
turn left behind. Each test then reads one turn's record, so any test can run alone.

The try count's table (8 tries, then 1, 6, 12 and 13 months on) is in tests/test_ledger.py,
which needs no judge. tests/test_as_of.py checks the try count after a real advance.
"""

import contextlib
import io
import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

import ledger
import loop
import store

ROOT = Path(__file__).resolve().parent.parent

# every test here needs the town's data in the store (conftest.py)
pytestmark = pytest.mark.usefixtures("filled_store")


# --- Three models whose scores we know ----------------------------------------------
# They are turns 0, 1 and 3 of the example run. The expected numbers below come from that
# run's ledger (validation) and from issue #1's table (practice).

BASELINE = """
def fit(history) -> None:
    return None


def predict(state, history, today) -> float:
    return history["load"].tail(7).mean()
"""

REGRESSION = """
import numpy as np
import pandas as pd


def _features(dates, temps) -> np.ndarray:
    dow = np.asarray(pd.DatetimeIndex(dates).dayofweek)
    t = np.asarray(temps, dtype=float)
    cols = [(dow == d).astype(float) for d in range(7)]
    cols += [np.maximum(17 - t, 0), np.maximum(t - 21, 0)]
    return np.column_stack(cols)


def fit(history) -> np.ndarray:
    X = _features(history["date"], history["temp_forecast"])
    return np.linalg.lstsq(X, history["load"].to_numpy(float), rcond=None)[0]


def predict(state, history, today) -> float:
    X = _features([today["date"]], [today["temp_forecast"]])
    return float(X[0] @ state)
"""

WITH_YESTERDAY = """
import numpy as np
import pandas as pd


def _features(dates, temps, prev) -> np.ndarray:
    dow = np.asarray(pd.DatetimeIndex(dates).dayofweek)
    t = np.asarray(temps, dtype=float)
    p = np.asarray(prev, dtype=float)
    cols = [(dow == d).astype(float) for d in range(7)]
    cols += [np.maximum(17 - t, 0), np.maximum(t - 21, 0)]
    cols += [np.maximum(17 - p, 0), np.maximum(p - 21, 0)]
    return np.column_stack(cols)


def fit(history) -> np.ndarray:
    t = history["temp_forecast"].to_numpy(float)
    prev = np.r_[t[0], t[:-1]]
    X = _features(history["date"], t, prev)
    return np.linalg.lstsq(X, history["load"].to_numpy(float), rcond=None)[0]


def predict(state, history, today) -> float:
    prev = history["temp_forecast"].iloc[-1] if len(history) else today["temp_forecast"]
    X = _features([today["date"]], [today["temp_forecast"]], [prev])
    return float(X[0] @ state)
"""

# practice.py hands a model its history without copying it, as the judge's sandbox
# does. A write must stay in the table it was made to, or this model would crash: it checks,
# on every call, that nothing written in an earlier call is still there.
BASELINE_THAT_WRITES_TO_ITS_HISTORY = """
def fit(history) -> None:
    assert history["load"].min() > 0, "loads written in an earlier call are still there"
    history["dow"] = history["date"].dt.dayofweek  # a new column
    history.loc[:, "load"] = 0.0                    # and new values over the old ones
    return None


def predict(state, history, today) -> float:
    assert "dow" not in history.columns, "a column added in an earlier call is still there"
    assert history["load"].min() > 0, "loads written in an earlier call are still there"
    guess = history["load"].tail(7).mean()
    history["dow"] = history["date"].dt.dayofweek
    history.loc[:, "load"] = 0.0
    return guess
"""


@pytest.fixture(scope="module")
def models(tmp_path_factory) -> dict[str, Path]:
    """Save the four models above as files, for the judge to read.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        pytest's own fixture, which makes temporary folders.

    Returns
    -------
    dict[str, Path]
        Each model's file, by a short name: "baseline", "regression", "yesterday", "writes".
    """
    folder = tmp_path_factory.mktemp("models")
    codes = {
        "baseline": BASELINE,
        "regression": REGRESSION,
        "yesterday": WITH_YESTERDAY,
        "writes": BASELINE_THAT_WRITES_TO_ITS_HISTORY,
    }
    for name, code in codes.items():
        (folder / f"{name}.py").write_text(code)
    return {name: folder / f"{name}.py" for name in codes}


# --- The judge can score the practice year, in the model sandbox ---------------------


def test_the_judge_scores_the_practice_year_the_regression_misses_by_3_036(task, models):
    scored = loop.judge(task, "score", "practice", models["regression"], "--as-of", "2025-12")
    assert scored.get("mae") == 3.036


def test_the_judge_compares_two_models_on_the_practice_year_with_no_bar(task, models):
    practice = loop.judge(
        task, "practice", models["baseline"], models["regression"], "--as-of", "2025-12"
    )
    assert practice == {"champion_mae": 5.656, "candidate_mae": 3.036, "win_pct": 100.0}


def test_the_judge_names_the_bar_for_the_7th_idea(task):
    assert loop.judge(task, "bar", 7) == {"bar_pct": 99.29}


def test_the_judge_names_the_bar_for_an_idea_whose_number_is_not_whole(task):
    # 8 tries and a one-month advance: the try count is 7.33, so the next idea is judged as number 8.33
    assert loop.judge(task, "bar", 8 * 11 / 12 + 1) == {"bar_pct": 99.4}


def test_the_judges_validation_verdict_is_unchanged(task, models):
    # turn 3 of the example run
    still = loop.judge(
        task, "compare", models["regression"], models["yesterday"], 3, "--as-of", "2025-12"
    )
    assert still == {
        "champion_mae": 2.915,
        "candidate_mae": 2.893,
        "mae_change": -0.022,
        "margin": 0.092,  # between the 0.073 of a 95% bar and the 0.109 of a 99.5% bar
        "win_pct": 67.91,
        "bar_pct": 98.33,
        "keep": False,
    }


def test_the_judge_gives_a_verdict_on_an_idea_whose_number_is_not_whole(task, models):
    # the same two models after one try and a six-month advance: the try count is 0.5, so the idea is number 1.5
    judged = loop.judge(
        task, "compare", models["regression"], models["yesterday"], 1.5, "--as-of", "2025-12"
    )
    assert judged == {
        "champion_mae": 2.915,
        "candidate_mae": 2.893,
        "mae_change": -0.022,
        "margin": 0.081,  # between the 0.073 of a 95% bar and the 0.109 of a 99.5% bar
        "win_pct": 67.91,
        "bar_pct": 96.67,
        "keep": False,
    }


# --- The judge reports each MAE change with its margin of error (issue #32) -----------------
# The margin of error is how much of the measured MAE change could be chance, at the
# confidence level the idea is judged against. The numbers are turn 3's row in issue #32's
# table, measured while planning: an MAE change of -0.022 MWh, with a margin of 0.073 at a
# 95% confidence level and 0.109 at 99.5%.


@pytest.mark.parametrize(
    "number, bar_pct, margin",
    [(1, 95.0, 0.073), (10, 99.5, 0.109)],
    ids=["as the 1st idea", "as the 10th idea"],
)
def test_the_judge_reports_the_mae_change_and_its_margin_of_error_at_the_ideas_bar(
    task, models, number, bar_pct, margin
):
    judged = loop.judge(
        task, "compare", models["regression"], models["yesterday"], number, "--as-of", "2025-12"
    )
    assert (judged["mae_change"], judged["margin"], judged["bar_pct"]) == (-0.022, margin, bar_pct)
    # the margin takes the MAE change above zero, and the idea is thrown away: the two agree
    assert judged["keep"] is False


def test_a_kept_ideas_mae_change_stays_below_zero_after_its_margin_of_error(task, models):
    # turn 1 of the example run: 5.782 -> 2.915 MWh, which wins every re-deal
    judged = loop.judge(
        task, "compare", models["baseline"], models["regression"], 1, "--as-of", "2025-12"
    )
    assert (judged["mae_change"], judged["keep"]) == (-2.867, True)
    assert 0 < judged["margin"] < -judged["mae_change"]


def test_the_practice_comparison_gets_no_margin_of_error(task, models):
    practice = loop.judge(
        task, "practice", models["regression"], models["yesterday"], "--as-of", "2025-12"
    )
    assert sorted(practice) == ["candidate_mae", "champion_mae", "win_pct"]


# --- agent/practice.py gives the agent the same practice numbers ----------------------
# It runs where the agent runs it: in the agent sandbox, with the agent's months at /data,
# here with no network at all.


def in_agent_sandbox(
    task, work, champion_code, model_code, *command
) -> subprocess.CompletedProcess:
    """Run a command in an agent sandbox, as the agent would.

    Parameters
    ----------
    task : loop.Task
        The task whose months the sandbox gets.
    work : Path
        An empty folder, which becomes the sandbox's workspace.
    champion_code : str
        The code saved as champion.py in the workspace.
    model_code : str
        The code saved as model.py there.
    *command : str
        The command to run in the workspace, which also holds practice.py.

    Returns
    -------
    subprocess.CompletedProcess
        The finished run, with what it printed.
    """
    # pytest makes its folders readable by you alone. On Linux the sandbox's user is not you
    # (Docker on a Mac lets it in anyway), so let others read this one.
    work.chmod(0o755)
    shutil.copy(ROOT / "agent" / "practice.py", work / "practice.py")
    loop.write_settings(task, work)  # the values practice.py reads, as a turn's workspace has them
    (work / "champion.py").write_text(champion_code)
    (work / "model.py").write_text(model_code)
    return subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--network",
            "none",
            "-v",
            f"{work}:/work",
            *store.mounts(task.store, loop.agent_months(task, "2025-12")),
            "autoresearch-agent-sandbox",
            *command,
        ],
        capture_output=True,
        text=True,
    )


def run_practice(task, work, champion_code, model_code) -> dict:
    """What practice.py prints for these two models, as {name: number}, or its error."""
    run = in_agent_sandbox(
        task, work, champion_code, model_code, "python", "practice.py", "champion.py", "model.py"
    )
    lines = [line.split() for line in run.stdout.splitlines() if ":" in line]
    return {words[0].rstrip(":"): float(words[1]) for words in lines} or {
        "error": run.stderr[-300:]
    }


def test_practice_py_prints_3_036_for_turn_1s_model_as_the_judge_does(task, tmp_path):
    printed = run_practice(task, tmp_path, BASELINE, REGRESSION)
    assert printed == {"champion_mae": 5.656, "model_mae": 3.036, "wins_pct": 100.0}


def test_practice_py_and_the_judge_agree_on_a_close_call(task, tmp_path, models):
    # turn 3: 3.036 -> 2.880
    printed = run_practice(task, tmp_path, REGRESSION, WITH_YESTERDAY)
    judged = loop.judge(
        task, "practice", models["regression"], models["yesterday"], "--as-of", "2025-12"
    )
    assert printed == {
        "champion_mae": 3.036,
        "model_mae": 2.88,
        "wins_pct": judged.get("win_pct"),
    }, judged


def test_practice_py_a_model_that_writes_to_its_history_scores_as_the_baseline_does(task, tmp_path):
    printed = run_practice(task, tmp_path, BASELINE, BASELINE_THAT_WRITES_TO_ITS_HISTORY)
    assert printed == {"champion_mae": 5.656, "model_mae": 5.656, "wins_pct": 0.0}


def test_the_judge_a_model_that_writes_to_its_history_scores_5_656_there_too(task, models):
    scored = loop.judge(task, "score", "practice", models["writes"], "--as-of", "2025-12")
    assert scored.get("mae") == 5.656


def test_practice_py_a_model_that_crashes_stops_it_with_the_models_own_error(task, tmp_path):
    # practice.py is the agent's crash check: it prints no score, and the model's error is the last line
    crashes = (
        BASELINE
        + '\n\ndef predict(state, history, today) -> float:\n    raise RuntimeError("no guess today")\n'
    )
    run = in_agent_sandbox(
        task, tmp_path, BASELINE, crashes, "python", "practice.py", "champion.py", "model.py"
    )
    assert run.returncode != 0
    assert run.stdout == ""
    assert run.stderr.strip().splitlines()[-1] == "RuntimeError: no guess today"


# --- The task the loop works on here, and the turns played on it ----------------------------


@dataclass
class After:
    """What the loop had left behind when a turn was over.

    Attributes
    ----------
    row : dict[str, str]
        The turn's row in the full ledger.
    ledger : str
        The full ledger's text.
    agent_ledger : list[str]
        The lines of the agent's copy of the ledger.
    champion : str
        The code of the task's champion, its agent/model.py.
    workspace_files : list[str]
        The names of the files the stand-in agent found in its workspace.
    workspace_ledger : str
        The text of the ledger.tsv it found there.
    workspace_settings : dict
        What the settings.json it found there holds.
    workspace_text : str
        The text of every file it found there, one after another.
    asked : list[tuple]
        Each question the turn put to the stand-in judge: the command, then what followed
        it. Empty for a turn that was handed the real judge.
    printed : str
        What the loop printed during the turn.
    """

    row: dict[str, str]
    ledger: str
    agent_ledger: list[str]
    champion: str
    workspace_files: list[str]
    workspace_ledger: str
    workspace_settings: dict
    workspace_text: str
    asked: list[tuple]
    printed: str


def after(task, workspace=None, asked=None, printed="") -> After:
    """Record what the loop has left behind in a task so far.

    Parameters
    ----------
    task : loop.Task
        The task.
    workspace : dict, optional
        What the stand-in agent found in its workspace this turn: "files", "ledger",
        "settings" and "text".
    asked : list[tuple], optional
        The questions the turn put to the stand-in judge.
    printed : str, optional
        What the loop printed during the turn.

    Returns
    -------
    After
        The record.
    """
    workspace = workspace or {"files": [], "ledger": "", "settings": {}, "text": ""}
    return After(
        row=ledger.read(task.ledger)[-1],
        ledger=task.ledger.read_text(),
        agent_ledger=task.agent_ledger.read_text().splitlines(),
        champion=task.champion.read_text(),
        workspace_files=workspace["files"],
        workspace_ledger=workspace["ledger"],
        workspace_settings=workspace["settings"],
        workspace_text=workspace["text"],
        asked=asked or [],
        printed=printed,
    )


@pytest.fixture(scope="module")
def started(task, filled_store, recording_judge) -> After:
    """Start the research on the test file's task, from the baseline.

    Parameters
    ----------
    task : loop.Task
        The test file's task, which has no champion yet.
    filled_store : None
        The town's data, which the judge reads.
    recording_judge : Callable
        The fixture in conftest.py: a real judge that writes down each question.

    Returns
    -------
    After
        What loop.start() left behind: the baseline's row, as turn 0, and the questions it
        asked the judge.
    """
    task.champion.write_text(BASELINE)
    asked = []
    loop.start(task, recording_judge(asked))
    return after(task, asked=asked)


def reply(
    practice, submit, idea="an idea worth trying", lesson="What this turn taught me."
) -> dict:
    """A structured reply, as the agent would fill it in. practice is the three numbers
    (champion_mae, model_mae, wins_pct) it says practice.py printed, or None."""
    names = ("champion_mae", "model_mae", "wins_pct")
    return {
        "idea": idea,
        "lesson": lesson,
        "submit": submit,
        "practice": dict(zip(names, practice, strict=True)) if practice else None,
    }


MISSING = "delete model.py"  # in TURNS: the stand-in agent leaves no model.py behind

# What the stand-in agent writes over its workspace's settings.json on every turn: another
# target, another unit, a practice period of one month and a reveal lag of 3.
TAMPERED_SETTINGS = {
    "target": "temp_forecast",
    "unit": "furlongs",
    "practice_months": 1,
    "reveal_lag": 3,
}

# Claude Code gave up on the structured reply. Its response then has "errors" and a failure
# subtype in place of "result" and "structured_output".
GAVE_UP = {
    "type": "result",
    "subtype": "error_max_structured_output_retries",
    "is_error": True,
    "errors": ["Failed to provide valid structured output after 5 attempts"],
    "total_cost_usd": 0.2,
}

# Replies the schema refuses. Each would otherwise be judged: model.py changed and submit is true.
GOOD_REPLY = reply(None, submit=True)
BAD_REPLIES = {
    "a null structured_output": None,
    "a missing field": {name: value for name, value in GOOD_REPLY.items() if name != "lesson"},
    "an extra field": {**GOOD_REPLY, "family": "temperature"},
    "submit as text": {**GOOD_REPLY, "submit": "yes"},
    "practice wins above 100": reply((3.036, 2.88, 250.0), submit=True),
}

CRASHES = """
def fit(history) -> None:
    raise ValueError("SECRET-ERROR-TEXT")


def predict(state, history, today) -> float:
    return 100.0
"""

CRASHES_LATER = WITH_YESTERDAY.replace(
    "    X = _features([today",
    """    if today["date"].year == 2025:
        raise ValueError("SECRET-ERROR-TEXT")
    X = _features([today""",
)

REAL_JUDGE = "the real judge"  # in TURNS: the turn is handed loop.judge

# The stand-in judge's answers. They are made up, and round so that nobody takes them for
# measured numbers. The first two are answers about the practice period.
SMALL_GAIN = {"champion_mae": 5.0, "candidate_mae": 4.0, "win_pct": 99.0}  # enough to be judged
NO_GAIN = {"champion_mae": 5.0, "candidate_mae": 6.0, "win_pct": 0.0}
# what loop.judge() returns when model.py fails: the last line of the error text
CRASHED = {"error": "ValueError: SECRET-ERROR-TEXT"}
# on the validation period, as the 2nd idea judged
MISSES_THE_BAR = {
    "champion_mae": 5.5,
    "candidate_mae": 4.5,
    "mae_change": -1.0,
    "margin": 1.375,  # it takes the MAE change above zero, as a thrown-away idea's does
    "win_pct": 60.0,
    "bar_pct": 97.5,
    "keep": False,
}

# The turns, by number. Each is what the stand-in agent writes over model.py (None: it leaves
# model.py alone; MISSING: it deletes it), what Claude Code returns, and the judge: REAL_JUDGE,
# or the stand-in judge's answer to each question the turn may ask ("practice", "compare").
# A question with no answer here is one the turn must not ask.
TURNS = {
    # a clear gain, submitted with the right practice numbers
    1: (
        REGRESSION,
        {
            "result": "Done.",
            "total_cost_usd": 0.1,
            "structured_output": reply(
                (5.656, 3.036, 100.0),
                submit=True,
                idea="weekday plus heating/cooling regression",
                lesson="Weekdays and temperature explain most of the load.",
            ),
        },
        REAL_JUDGE,
    ),
    # a changed model.py with submit false, and a practice number the agent got wrong
    2: (
        WITH_YESTERDAY,
        {"structured_output": reply((5.0, 2.5, 99.0), submit=False)},
        {"practice": SMALL_GAIN},
    ),
    # Claude Code gave up on the structured reply, but model.py changed
    3: (WITH_YESTERDAY, GAVE_UP, {"practice": SMALL_GAIN}),
    # turns 4 to 8: the five replies the schema refuses, in BAD_REPLIES's order
    **{
        4 + i: (WITH_YESTERDAY, {"structured_output": bad}, {"practice": SMALL_GAIN})
        for i, bad in enumerate(BAD_REPLIES.values())
    },
    # a valid reply that asks to submit, but model.py is the champion
    9: (None, {"structured_output": reply(None, submit=True, idea="tabs\tand\nnew lines")}, {}),
    # model.py crashes in the loop's practice run
    10: (CRASHES, {"structured_output": reply(None, submit=True)}, {"practice": CRASHED}),
    # model.py wins enough on the practice year to be judged, then crashes on the judge's
    11: (CRASHES_LATER, {"structured_output": reply(None, submit=True)}, REAL_JUDGE),
    # the same small gain as turn 2, submitted this time. It is only the 2nd idea judged
    12: (
        WITH_YESTERDAY,
        {"structured_output": reply(None, submit=True)},
        {"practice": SMALL_GAIN, "compare": MISSES_THE_BAR},
    ),
    # no model.py comes back at all
    13: (MISSING, {"structured_output": reply(None, submit=True)}, {}),
    # submitted, with practice numbers that would pass, but the loop measures 0% of reshuffles
    14: (
        BASELINE,
        {"structured_output": reply((5.0, 4.1, 95.0), submit=True)},
        {"practice": NO_GAIN},
    ),
}


def stand_in_agent(model_code, response, workspace) -> Callable[[loop.Task, Path, str], dict]:
    """Make one turn's stand-in for loop.run_agent(): what the agent does in its workspace.
    The turn is handed it in run_agent()'s place.

    Parameters
    ----------
    model_code : str or None
        What it writes over model.py. None: it leaves model.py alone. MISSING: it deletes it.
    response : dict
        What Claude Code returns.
    workspace : dict
        Filled in with what the stand-in found in its workspace: "files", "ledger",
        "settings" and "text", the text of every file there.

    Returns
    -------
    Callable[[loop.Task, Path, str], dict]
        The stand-in. The loop calls it with the task, the workspace's folder and the as-of
        date, as it calls the agent it is handed.
    """

    def stand_in(task, work, as_of) -> dict:
        workspace["files"] = sorted(path.name for path in work.iterdir())
        workspace["ledger"] = (work / "ledger.tsv").read_text()
        workspace["settings"] = json.loads((work / "settings.json").read_text())
        workspace["text"] = "\n".join(file.read_text() for file in sorted(work.iterdir()))
        # tampering must change nothing
        (work / "practice.py").write_text("print('champion_mae: 9.999')")
        (work / "settings.json").write_text(json.dumps(TAMPERED_SETTINGS))
        if model_code == MISSING:
            (work / "model.py").unlink()
        elif model_code is not None:
            (work / "model.py").write_text(model_code)
        return response

    return stand_in


def stand_in_judge(answers, asked) -> Callable[..., dict]:
    """Make one turn's stand-in for loop.judge(): fixed answers, and a record of the questions.

    Parameters
    ----------
    answers : dict[str, dict]
        The answer to each command the turn may ask, by the command's name.
    asked : list[tuple]
        Filled in with each question the turn asks: the command, then what followed it. The
        task the question was about is left out: here it is always the test file's.

    Returns
    -------
    Callable[..., dict]
        The stand-in. The loop calls it as it calls judge(). It stops the test if the turn
        asks a command that has no answer.
    """

    def stand_in(task, command, *args) -> dict:
        assert command in answers, f"this turn must not ask the judge for {command!r}"
        asked.append((command, *args))
        return answers[command]

    return stand_in


@pytest.fixture(scope="module")
def turns(task, started) -> dict[int, After]:
    """Play the 14 turns of TURNS on the test file's task, in order.

    Each turn is handed a stand-in for the agent, and the judge its entry in TURNS names:
    the real one, or a stand-in with that turn's answers.

    Parameters
    ----------
    task : loop.Task
        The test file's task.
    started : After
        The step before: the baseline's row is in the task's ledgers.

    Returns
    -------
    dict[int, After]
        What each turn left behind, by the turn's number.
    """
    played = {}
    for number, (model_code, response, answers) in TURNS.items():
        workspace = {}  # what the stand-in agent finds in its workspace this turn
        asked = []  # what the stand-in judge is asked this turn
        judge = loop.judge if answers == REAL_JUDGE else stand_in_judge(answers, asked)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            loop.turn(task, number, stand_in_agent(model_code, response, workspace), judge)
        played[number] = after(task, workspace, asked, printed.getvalue())
    return played


def cells(row, *names) -> list[str]:
    """The cells of a ledger row with these column names, in this order."""
    return [row[name] for name in names]


PRACTICE = ("practice_against", "practice", "practice_wins")
VALIDATION = ("val_mae", "win_pct", "bar_pct")
# The second comment line of the agent's copy gives the try count, and the bar that follows from it.
ONE_TRY = "Try count: 1.00. Confidence level for the next idea: a win share of 97.5%"
TWO_TRIES = "Try count: 2.00. Confidence level for the next idea: a win share of 98.33%"


# --- The two ledgers, after loop.start() --------------------------------------------------


def test_start_the_full_ledger_has_the_columns_issue_1_lists_issue_4s_as_of_32s_margin_and_58s_three(
    started,
):
    assert list(started.row) == [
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


def test_start_the_baselines_row_is_the_start_event_measured_against_nothing(started):
    assert cells(started.row, "event", "against", "confirmation") == ["start", "-", "-"]


def test_start_the_baseline_row_has_its_as_of_date_and_its_practice_score(started):
    assert cells(started.row, "turn", "as_of", "practice", "verdict") == [
        "0",
        "2025-12",
        "5.656",
        "start",
    ]


def test_start_the_baseline_row_has_no_validation_number(started):
    assert cells(started.row, *VALIDATION, "margin") == ["-", "-", "-", "-"]


def test_start_asks_the_judge_nothing_on_the_validation_period(started, on_validation):
    assert started.asked, "start() was handed the recording judge, so it asked it something"
    assert on_validation(started.asked) == []


def test_start_measures_the_baseline_on_the_practice_period_and_asks_for_the_next_confidence_level(
    task, started
):
    assert started.asked == [
        ("score", "practice", task.champion, "--as-of", "2025-12"),
        ("bar", 1.0),
    ]


def test_start_the_agents_copy_has_three_comment_lines(started):
    # they name the champion, the next bar and when to submit
    assert started.agent_ledger[:3] == [
        "# Champion: turn 0, practice MAE 5.656 MWh",
        "# Try count: 0.00. Confidence level for the next idea: a win share of 95.0% over the judge's bootstrap resamples.",
        f"# To be judged, an idea needs a win share of at least {loop.SUBMIT_PCT}% over the practice bootstrap resamples.",
    ]


def test_start_the_agents_copy_has_no_validation_column(started):
    assert started.agent_ledger[3].split("\t") == [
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


def test_start_the_agents_copy_has_the_baseline_row_without_its_validation_score(started):
    assert started.agent_ledger[4].split("\t") == [
        "0",
        "start",
        "2025-12",
        "baseline: average of the last 7 days",
        "-",
        "-",
        "5.656",
        "-",
        "start",
        "-",
    ]


# --- Turn 1: a clear gain, submitted with the right practice numbers ----------------------


def test_turn_1_a_submitted_idea_that_clears_the_bar_is_kept(turns):
    assert turns[1].row["verdict"] == "KEPT"


def test_turn_1_the_practice_numbers_are_the_loops_own(turns):
    assert cells(turns[1].row, *PRACTICE) == ["5.656", "3.036", "100.0"]


def test_turn_1_the_full_ledger_has_the_validation_numbers(turns):
    assert cells(turns[1].row, *VALIDATION) == ["2.915", "100.0", "95.0"]


def test_turn_1_the_full_ledger_has_the_margin_of_error_and_it_is_smaller_than_the_change(turns):
    # the real judge's margin. The MAE change is 2.915 - 5.782 = -2.867 MWh
    assert 0 < float(turns[1].row["margin"]) < 2.867


def test_turn_1_the_loop_prints_the_mae_change_its_margin_the_level_and_the_verdict_on_one_line(
    turns,
):
    margin = float(turns[1].row["margin"])
    assert (
        f"MAE change -2.867 ± {margin:.3f} MWh at a 95.0% confidence level: KEPT"
        in turns[1].printed.splitlines()
    )


def test_turn_1_the_idea_and_the_lesson_come_from_the_structured_reply(turns):
    assert cells(turns[1].row, "idea", "lesson") == [
        "weekday plus heating/cooling regression",
        "Weekdays and temperature explain most of the load.",
    ]


def test_turn_1_reply_check_is_ok_when_the_agents_practice_numbers_match_the_loops(turns):
    assert turns[1].row["reply_check"] == "ok"


def test_turn_1_model_py_is_the_new_champion(turns):
    assert turns[1].champion == REGRESSION


def test_turn_1_the_agents_copy_names_the_new_champion_and_a_higher_bar(turns):
    assert turns[1].agent_ledger[:2] == [
        "# Champion: turn 1, practice MAE 3.036 MWh",
        "# Try count: 1.00. Confidence level for the next idea: a win share of 97.5% over the judge's bootstrap resamples.",
    ]


def test_turn_1_the_agent_gets_practice_py_and_nothing_but_the_agents_files(turns):
    # the data is no longer copied into the workspace
    assert turns[1].workspace_files == [
        "ledger.tsv",
        "model.py",
        "practice.py",
        "program.md",
        "settings.json",
    ]


def test_turn_1_settings_json_holds_the_values_practice_py_needs_and_nothing_else(turns):
    # the task's target, its unit and its practice period's length: values, not code
    assert turns[1].workspace_settings == {
        "target": "load",
        "unit": "MWh",
        "practice_months": 12,
        "reveal_lag": 1,
    }


def test_turn_1_history_saves_claude_codes_whole_response(task, turns):
    # the structured reply and the cost included
    saved = json.loads((task.history / "turn_1.json").read_text())
    assert saved["response"]["structured_output"]["submit"] is True
    assert saved["response"]["total_cost_usd"] == 0.1


# --- Turn 2: a changed model.py with submit false, and a practice number the agent got wrong ---


def test_turn_2_a_changed_model_py_with_submit_false_is_dropped_on_practice(turns):
    assert turns[2].row["verdict"] == "dropped on practice"


def test_turn_2_its_practice_numbers_are_the_loops_not_the_agents_2_5(turns):
    assert cells(turns[2].row, *PRACTICE) == ["5.0", "4.0", "99.0"]


def test_turn_2_reply_check_flags_the_agents_wrong_number(turns):
    assert turns[2].row["reply_check"] == "practice mismatch"


def test_turn_2_it_never_reached_the_judge(turns):
    assert cells(turns[2].row, *VALIDATION) == ["-", "-", "-"]
    assert [command for command, *_ in turns[2].asked] == ["practice"]


def test_turn_2_the_bar_doesnt_rise(turns):
    assert ONE_TRY in turns[2].agent_ledger[1]


def test_turn_2_the_champion_stays_and_the_ideas_code_is_saved_in_history(task, turns):
    assert turns[2].champion == REGRESSION
    assert (task.history / "turn_2.py").read_text() == WITH_YESTERDAY


def test_tampering_with_practice_py_in_the_workspace_changes_nothing_in_the_agents_folder(turns):
    # the stand-in agent overwrites its practice.py on every turn. That is a copy, in a
    # workspace the loop deletes: what it wrote never reaches agent/practice.py itself
    assert "9.999" not in (ROOT / "agent" / "practice.py").read_text()


def test_tampering_with_settings_json_in_the_workspace_changes_nothing_the_loop_records(
    task, turns
):
    # the stand-in agent writes TAMPERED_SETTINGS over its settings.json on every turn. The
    # loop measures with the task's own settings, so turn 1 has the example run's numbers
    assert cells(turns[1].row, *PRACTICE, *VALIDATION) == [
        "5.656",
        "3.036",
        "100.0",
        "2.915",
        "100.0",
        "95.0",
    ]
    # the task's settings file is as it was, and the next turn's workspace has its values again
    assert task.settings_file.read_text() == (ROOT / "tasks" / "town" / "task.toml").read_text()
    assert turns[2].workspace_settings == turns[1].workspace_settings != TAMPERED_SETTINGS


# --- Turn 3: Claude Code gave up on the structured reply, but model.py changed ------------


def test_turn_3_no_structured_output_is_an_invalid_reply(turns):
    assert turns[3].row["verdict"] == "invalid reply"


def test_turn_3_practice_is_still_measured_so_the_ideas_result_isnt_lost(turns):
    assert cells(turns[3].row, *PRACTICE) == ["5.0", "4.0", "99.0"]


def test_turn_3_it_never_reached_the_judge(turns):
    assert cells(turns[3].row, *VALIDATION) == ["-", "-", "-"]
    assert [command for command, *_ in turns[3].asked] == ["practice"]


def test_turn_3_the_bar_doesnt_rise(turns):
    assert ONE_TRY in turns[3].agent_ledger[1]


def test_turn_3_the_whole_response_is_saved_in_history_so_the_reason_isnt_lost(task, turns):
    saved = json.loads((task.history / "turn_3.json").read_text())
    assert saved["response"] == GAVE_UP


# --- Turns 4 to 8: replies the schema refuses ---------------------------------------------


@pytest.mark.parametrize("number", [4, 5, 6, 7, 8], ids=list(BAD_REPLIES))
def test_turns_4_to_8_a_reply_the_schema_refuses_is_an_invalid_reply(number, turns):
    assert cells(turns[number].row, "verdict", *VALIDATION) == ["invalid reply", "-", "-", "-"]


def test_turns_4_to_8_five_more_invalid_replies_and_the_bar_still_hasnt_risen(turns):
    assert ONE_TRY in turns[8].agent_ledger[1]


# --- Turn 9: a valid reply that asks to submit, but model.py is the champion --------------


def test_turn_9_submit_true_with_an_unchanged_model_py_is_no_change(turns):
    assert turns[9].row["verdict"] == "no change"


def test_turn_9_nothing_is_measured_or_judged(turns):
    assert cells(turns[9].row, *PRACTICE, *VALIDATION) == ["-"] * 6
    assert turns[9].asked == []


def test_turn_9_reply_check_says_the_agent_didnt_run_practice_py(turns):
    assert turns[9].row["reply_check"] == "not run"


def test_turn_9_an_idea_with_tabs_and_new_lines_stays_one_cell(turns):
    assert turns[9].row["idea"] == "tabs and new lines"


# --- Turn 10: model.py crashes in the loop's practice run ---------------------------------


def test_turn_10_a_model_py_that_fails_the_loops_practice_run_is_crashed(turns):
    assert cells(turns[10].row, "verdict", *PRACTICE, *VALIDATION) == ["crashed"] + ["-"] * 6


# --- Turn 11: model.py wins enough on the practice year to be judged, then crashes on the judge's ---


def test_turn_11_a_model_py_that_fails_the_judges_run_is_crashed_with_its_practice_numbers(turns):
    assert cells(turns[11].row, "verdict", *PRACTICE, *VALIDATION) == [
        "crashed",
        "3.036",
        "2.88",
        "99.9",
        "-",
        "-",
        "-",
    ]


def test_turn_11_the_ledgers_show_only_the_word_crashed_never_the_error_text(turns):
    agents_copy = "\n".join(turns[11].agent_ledger)
    assert "crashed" in agents_copy
    assert "SECRET" not in agents_copy + turns[11].ledger


def test_turn_11_the_bar_doesnt_rise(turns):
    assert ONE_TRY in turns[11].agent_ledger[1]


# --- Turn 12: the same small gain as turn 2, submitted this time ---------------------------


def test_turn_12_a_submitted_idea_that_misses_the_bar_is_thrown_away(turns):
    assert turns[12].row["verdict"] == "thrown away"


def test_turn_12_it_is_judged_as_the_2nd_idea(turns):
    # nothing since turn 1 counted as a try, so the loop asks with the try count 1.0 plus one
    command, _champion, _candidate, number, *_ = turns[12].asked[-1]
    assert (command, number) == ("compare", 2.0)


def test_turn_12_the_full_ledger_has_the_judges_answer(turns):
    assert cells(turns[12].row, *VALIDATION) == ["4.5", "60.0", "97.5"]


def test_turn_12_the_full_ledger_has_the_margin_of_error(turns):
    assert turns[12].row["margin"] == "1.375"


def test_turn_12_the_loop_prints_the_mae_change_its_margin_the_level_and_the_verdict_on_one_line(
    turns,
):
    assert (
        "MAE change -1.000 ± 1.375 MWh at a 97.5% confidence level: thrown away"
        in turns[12].printed.splitlines()
    )


def test_turn_12_reply_check_is_not_run_when_the_replys_practice_is_null(turns):
    assert turns[12].row["reply_check"] == "not run"


def test_turn_12_now_the_bar_rises(turns):
    assert TWO_TRIES in turns[12].agent_ledger[1]


def test_turn_12_the_champion_stays(turns):
    assert turns[12].champion == REGRESSION


# --- Turn 13: no model.py comes back at all ------------------------------------------------


def test_turn_13_a_missing_model_py_is_no_change_too(turns):
    assert cells(turns[13].row, "verdict", *VALIDATION) == ["no change", "-", "-", "-"]


# --- Turn 14: submitted, with practice numbers that would pass, but the loop measures 0% ---


def test_turn_14_a_submitted_idea_that_wins_too_few_practice_reshuffles_is_dropped_on_practice(
    turns,
):
    # too few: less than loop.SUBMIT_PCT percent
    assert cells(turns[14].row, "verdict", *PRACTICE) == [
        "dropped on practice",
        "5.0",
        "6.0",
        "0.0",
    ]
    assert [command for command, *_ in turns[14].asked] == ["practice"]


def test_turn_14_the_agents_own_practice_numbers_cant_get_it_judged(turns):
    assert cells(turns[14].row, "reply_check", *VALIDATION) == ["practice mismatch", "-", "-", "-"]


def test_turn_14_the_bar_stays_where_turn_12_left_it(turns):
    assert TWO_TRIES in turns[14].agent_ledger[1]


# --- After 14 turns: nothing from the validation period has reached the agent ----------

# every validation score, win share and margin of error the judge gave above: the real judge
# for turn 1, the stand-in for turn 12. The baseline has none: start() never scores the
# validation period. Turn 1's margin is not typed in here: the tests below read it from the
# full ledger.
VAL_NUMBERS = ["2.915", "4.5", "60.0", "1.375"]


def test_only_a_judged_idea_has_a_margin_of_error_and_only_it_gets_the_line(turns):
    judged = [number for number, turn in turns.items() if turn.row["margin"] != "-"]
    assert judged == [1, 12]
    assert [number for number, turn in turns.items() if "MAE change " in turn.printed] == [1, 12]


def test_after_14_turns_the_full_ledger_holds_the_validation_numbers(turns):
    assert all(number in turns[14].ledger for number in VAL_NUMBERS)


def test_after_14_turns_the_agents_copy_holds_none_of_them(turns):
    agents_copy = "\n".join(turns[14].agent_ledger)
    assert [number for number in VAL_NUMBERS if number in agents_copy] == []
    assert turns[1].row["margin"] not in agents_copy
    assert "margin" not in agents_copy


def test_no_margin_of_error_reaches_a_later_turns_workspace(turns):
    # turn 2's workspace was made after turn 1's margin was recorded, turn 13's after turn 12's
    assert turns[1].row["margin"] not in turns[2].workspace_text
    assert "1.375" not in turns[13].workspace_text + turns[14].workspace_text
    assert "margin" not in turns[14].workspace_text


def test_after_14_turns_the_agents_copy_has_one_row_per_turn_with_the_verdicts(turns):
    verdict = ledger.AGENT_COLUMNS.index("verdict")
    verdicts = [line.split("\t")[verdict] for line in turns[14].agent_ledger[4:]]
    assert verdicts == (
        ["start", "KEPT", "dropped on practice"]
        + ["invalid reply"] * 6
        + ["no change", "crashed", "crashed", "thrown away", "no change", "dropped on practice"]
    )


def test_every_turns_row_is_an_exploration_measured_against_the_champion_of_its_day(turns):
    # turn 1 started from the baseline, turn 0. It was kept, so every later turn started from it
    assert {number: cells(turn.row, "event", "against") for number, turn in turns.items()} == {
        1: ["explore", "0"],
        **{number: ["explore", "1"] for number in range(2, 15)},
    }


def test_no_row_is_a_confirmation_yet(turns):
    assert [turn.row["confirmation"] for turn in turns.values()] == ["-"] * 14


def test_the_agents_copy_shows_each_rows_event_and_against_too(turns):
    rows = [
        dict(zip(ledger.AGENT_COLUMNS, line.split("\t"), strict=True))
        for line in turns[14].agent_ledger[4:7]
    ]
    assert [cells(row, "turn", "event", "against") for row in rows] == [
        ["0", "start", "-"],
        ["1", "explore", "0"],
        ["2", "explore", "1"],
    ]


def test_after_14_turns_the_ledger_the_agent_reads_is_that_copy_not_the_full_ledger(turns):
    assert turns[14].workspace_ledger.splitlines()[3].split("\t") == ledger.AGENT_COLUMNS
    assert "60.0" not in turns[14].workspace_ledger


# --- The schema Claude Code gets is the schema the loop checks -------------------------


def test_the_agents_command_passes_json_schema_the_loops_own_reply_schema():
    sent = json.loads(loop.AGENT[loop.AGENT.index("--json-schema") + 1])
    assert sent == loop.REPLY_SCHEMA


def test_the_agents_command_still_asks_for_output_format_json_with_the_tool_limits():
    assert loop.AGENT[loop.AGENT.index("--output-format") + 1] == "json"
    assert "--allowedTools" in loop.AGENT
