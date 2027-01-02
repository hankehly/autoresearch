"""Proves that an exploration turn is logged the way the ledgers promise. Run it from the repo root:

    uv run pytest tests/test_loop.py

Every turn here is a real loop.turn() on the test file's own task folder (see task in
conftest.py). A turn is handed its agent and its judge, and the agent is always a stand-in
that changes model.py and returns a reply, as Claude Code would. So no login token is needed,
and nothing in tasks/town is touched.

A turn explores (docs/adr/0005): it starts from the challenger, measures the candidate
against it on the practice period, and makes the candidate the new challenger if its win
share reaches the task's challenge_pct. It never asks about the validation period, and it
never changes the champion.

On 2 of the 13 turns the judge is the real one, with the real model sandbox, and it writes
down each question: turn 1 (a new challenger) and turn 10 (model.py crashes in the practice
run). They prove that the loop asks the real judge the right way and reads its answers. On
the other 11 turns the judge is a stand-in: it gives fixed, made-up answers, and it stops
the test if a turn asks a question it should not. Those turns prove the loop's own rules:
which verdict and which ledger row follow from a reply and the judge's numbers. They do not
prove the judge, which the first tests in this file do. Whatever a turn is handed, brief()
asks the real judge for the periods: that question needs no model sandbox.

loop.start() is handed a judge too: one that writes down each question and passes it on to
the real judge. So the tests can show that it scores the baseline on the practice period
only, never on the validation period.

The task's as-of date is 2025-12, so the scores expected here stay right after the town's
own has advanced. About 1 minute.

The 13 turns are played once, in order, by the `turns` fixture, which records what each
turn left behind. Each test then reads one turn's record, so any test can run alone. The
last tests run loop.explore() itself, twice, on a task of their own (the `explored` fixture).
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


def test_the_judges_validation_verdict(task, models):
    # turn 3 of the example run
    still = loop.judge(
        task, "compare", models["regression"], models["yesterday"], 3, "--as-of", "2025-12"
    )
    assert still == {
        "champion_mae": 2.915,
        "candidate_mae": 2.893,
        "mae_change": -0.022,
        "margin": 0.155,  # between the 0.107 of a 95% bar and the 0.215 of a 99.5% bar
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
        "margin": 0.125,  # between the 0.107 of a 95% bar and the 0.215 of a 99.5% bar
        "bar_pct": 96.67,
        "keep": False,
    }


# --- The judge reports each MAE change with its margin of error (issue #32) -----------------
# The margin of error is how much of the measured MAE change could be chance, at the
# confidence level the idea is judged against. The two models are turn 3's of issue #32: an
# MAE change of -0.022 MWh. The margins, 0.107 at a 95% confidence level and 0.215 at 99.5%,
# were worked out from the daily errors with numpy and scipy, without the judge's own function.


@pytest.mark.parametrize(
    "number, bar_pct, margin",
    [(1, 95.0, 0.107), (10, 99.5, 0.215)],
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
    # turn 1 of the example run: 5.782 -> 2.915 MWh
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
    task, work, challenger_code, model_code, *command
) -> subprocess.CompletedProcess:
    """Run a command in an agent sandbox, as the agent would.

    Parameters
    ----------
    task : loop.Task
        The task whose months the sandbox gets.
    work : Path
        An empty folder, which becomes the sandbox's workspace.
    challenger_code : str
        The code saved as challenger.py in the workspace.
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
    (work / "challenger.py").write_text(challenger_code)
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


def run_practice(task, work, challenger_code, model_code) -> dict:
    """What practice.py prints for these two models, as {name: number}, or its error."""
    run = in_agent_sandbox(
        task,
        work,
        challenger_code,
        model_code,
        "python",
        "practice.py",
        "challenger.py",
        "model.py",
    )
    lines = [line.split() for line in run.stdout.splitlines() if ":" in line]
    return {words[0].rstrip(":"): float(words[1]) for words in lines} or {
        "error": run.stderr[-300:]
    }


def test_practice_py_prints_3_036_for_turn_1s_model_as_the_judge_does(task, tmp_path):
    printed = run_practice(task, tmp_path, BASELINE, REGRESSION)
    assert printed == {"challenger_mae": 5.656, "model_mae": 3.036, "wins_pct": 100.0}


def test_practice_py_and_the_judge_agree_on_a_close_call(task, tmp_path, models):
    # turn 3: 3.036 -> 2.880
    printed = run_practice(task, tmp_path, REGRESSION, WITH_YESTERDAY)
    judged = loop.judge(
        task, "practice", models["regression"], models["yesterday"], "--as-of", "2025-12"
    )
    assert printed == {
        "challenger_mae": 3.036,
        "model_mae": 2.88,
        "wins_pct": judged.get("win_pct"),
    }, judged


def test_practice_py_a_model_that_writes_to_its_history_scores_as_the_baseline_does(task, tmp_path):
    printed = run_practice(task, tmp_path, BASELINE, BASELINE_THAT_WRITES_TO_ITS_HISTORY)
    assert printed == {"challenger_mae": 5.656, "model_mae": 5.656, "wins_pct": 0.0}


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
        task, tmp_path, BASELINE, crashes, "python", "practice.py", "challenger.py", "model.py"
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
    challenger : str
        The code of the task's challenger, its agent/challenger.py.
    workspace_files : list[str]
        The names of the files the stand-in agent found in its workspace.
    workspace_model : str
        The text of the model.py it found there: the model the turn started from.
    workspace_brief : str
        The text of the program.md it found there.
    workspace_ledger : str
        The text of the ledger.tsv it found there.
    workspace_settings : dict
        What the settings.json it found there holds.
    workspace_text : str
        The text of every file it found there, one after another.
    asked : list[tuple]
        Each question the turn put to the judge: the command, then what followed it.
    printed : str
        What the loop printed during the turn.
    """

    row: dict[str, str]
    ledger: str
    agent_ledger: list[str]
    champion: str
    challenger: str
    workspace_files: list[str]
    workspace_model: str
    workspace_brief: str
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
        What the stand-in agent found in its workspace this turn: "files", "model", "brief",
        "ledger", "settings" and "text".
    asked : list[tuple], optional
        The questions the turn put to the judge.
    printed : str, optional
        What the loop printed during the turn.

    Returns
    -------
    After
        The record.
    """
    found = {"files": [], "model": "", "brief": "", "ledger": "", "settings": {}, "text": ""}
    workspace = workspace or found
    return After(
        row=ledger.read(task.ledger)[-1],
        ledger=task.ledger.read_text(),
        agent_ledger=task.agent_ledger.read_text().splitlines(),
        champion=task.champion.read_text(),
        challenger=task.challenger.read_text() if task.challenger.exists() else "",
        workspace_files=workspace["files"],
        workspace_model=workspace["model"],
        workspace_brief=workspace["brief"],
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


def reply(practice, idea="an idea worth trying", lesson="What this turn taught me.") -> dict:
    """A structured reply, as the agent would fill it in. practice is the three numbers
    (challenger_mae, model_mae, wins_pct) it says practice.py printed, or None."""
    names = ("challenger_mae", "model_mae", "wins_pct")
    return {
        "idea": idea,
        "lesson": lesson,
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

# Replies the schema refuses. Each would otherwise become the challenger: model.py changed,
# and the stand-in judge says it won 99% of the practice resamples.
GOOD_REPLY = reply(None)
BAD_REPLIES = {
    "a null structured_output": None,
    "a missing field": {name: value for name, value in GOOD_REPLY.items() if name != "lesson"},
    "an extra field": {**GOOD_REPLY, "family": "temperature"},
    "the old submit field": {**GOOD_REPLY, "submit": True},
    "practice wins above 100": reply((3.036, 2.88, 250.0)),
}

CRASHES = """
def fit(history) -> None:
    raise ValueError("SECRET-ERROR-TEXT")


def predict(state, history, today) -> float:
    return 100.0
"""

# in TURNS: the turn is handed loop.judge, through the recording judge that writes down its questions
REAL_JUDGE = "the real judge"

# The stand-in judge's answers about the practice period. They are made up, and round so that
# nobody takes them for measured numbers. The judge's "practice" command calls the first model
# it is handed the champion, whichever model that is: in a turn, it is the challenger.
SMALL_GAIN = {"champion_mae": 5.0, "candidate_mae": 4.0, "win_pct": 99.0}
AT_THE_THRESHOLD = {"champion_mae": 5.0, "candidate_mae": 4.0, "win_pct": 90.0}
JUST_SHORT = {"champion_mae": 5.0, "candidate_mae": 4.0, "win_pct": 89.99}
NO_GAIN = {"champion_mae": 5.0, "candidate_mae": 6.0, "win_pct": 0.0}

# The turns, by number. Each is what the stand-in agent writes over model.py (None: it leaves
# model.py alone; MISSING: it deletes it), what Claude Code returns, and the judge: REAL_JUDGE,
# or the stand-in judge's answer to each question the turn may ask. "practice" is the only
# one: a question with no answer here is one the turn must not ask.
TURNS = {
    # a clear gain, with the right practice numbers: the new challenger
    1: (
        REGRESSION,
        {
            "result": "Done.",
            "total_cost_usd": 0.1,
            "structured_output": reply(
                (5.656, 3.036, 100.0),
                idea="weekday plus heating/cooling regression",
                lesson="Weekdays and temperature explain most of the load.",
            ),
        },
        REAL_JUDGE,
    ),
    # a gain just short of the task's challenge_pct, and a practice number the agent got wrong
    2: (WITH_YESTERDAY, {"structured_output": reply((5.0, 2.5, 99.0))}, {"practice": JUST_SHORT}),
    # Claude Code gave up on the structured reply, though model.py changed and would have won
    3: (WITH_YESTERDAY, GAVE_UP, {"practice": SMALL_GAIN}),
    # turns 4 to 8: the five replies the schema refuses, in BAD_REPLIES's order
    **{
        4 + i: (WITH_YESTERDAY, {"structured_output": bad}, {"practice": SMALL_GAIN})
        for i, bad in enumerate(BAD_REPLIES.values())
    },
    # a valid reply, but model.py is the challenger
    9: (None, {"structured_output": reply(None, idea="tabs\tand\nnew lines")}, {}),
    # model.py crashes in the loop's practice run, with the real judge
    10: (CRASHES, {"structured_output": reply(None)}, REAL_JUDGE),
    # no model.py comes back at all
    11: (MISSING, {"structured_output": reply(None)}, {}),
    # a win share of exactly the task's challenge_pct: the new challenger
    12: (WITH_YESTERDAY, {"structured_output": reply(None)}, {"practice": AT_THE_THRESHOLD}),
    # practice numbers in the reply that would pass, but the loop measures 0% of resamples
    13: (BASELINE, {"structured_output": reply((5.0, 4.1, 95.0))}, {"practice": NO_GAIN}),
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
        Filled in with what the stand-in found in its workspace: "files", "model", "brief",
        "ledger", "settings" and "text", the text of every file there.

    Returns
    -------
    Callable[[loop.Task, Path, str], dict]
        The stand-in. The loop calls it with the task, the workspace's folder and the as-of
        date, as it calls the agent it is handed.
    """

    def stand_in(task, work, as_of) -> dict:
        workspace["files"] = sorted(path.name for path in work.iterdir())
        workspace["model"] = (work / "model.py").read_text()
        workspace["brief"] = (work / "program.md").read_text()
        workspace["ledger"] = (work / "ledger.tsv").read_text()
        workspace["settings"] = json.loads((work / "settings.json").read_text())
        workspace["text"] = "\n".join(file.read_text() for file in sorted(work.iterdir()))
        # tampering must change nothing
        (work / "practice.py").write_text("print('challenger_mae: 9.999')")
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
def turns(task, started, recording_judge) -> dict[int, After]:
    """Play the 13 turns of TURNS on the test file's task, in order.

    Each turn is handed a stand-in for the agent, and the judge its entry in TURNS names:
    the real one, which writes down each question, or a stand-in with that turn's answers.

    Parameters
    ----------
    task : loop.Task
        The test file's task.
    started : After
        The step before: the baseline's row is in the task's ledgers.
    recording_judge : Callable
        The fixture in conftest.py: a real judge that writes down each question.

    Returns
    -------
    dict[int, After]
        What each turn left behind, by the turn's number.
    """
    played = {}
    for number, (model_code, response, answers) in TURNS.items():
        workspace = {}  # what the stand-in agent finds in its workspace this turn
        asked = []  # what the judge is asked this turn
        judge = recording_judge(asked) if answers == REAL_JUDGE else stand_in_judge(answers, asked)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            loop.turn(task, number, stand_in_agent(model_code, response, workspace), judge)
        played[number] = after(task, workspace, asked, printed.getvalue())
    return played


def cells(row, *names) -> list[str]:
    """The cells of a ledger row with these column names, in this order."""
    return [row[name] for name in names]


PRACTICE = ("practice_against", "practice", "practice_wins")
VALIDATION = ("val_mae", "bar_pct", "margin")
THRESHOLD = (
    "# To replace the challenger, a candidate needs a win share of at least 90%"
    " over the practice bootstrap resamples."
)


# --- The two ledgers and the model files, after loop.start() ------------------------------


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
    assert cells(started.row, *VALIDATION) == ["-", "-", "-"]


def test_start_asks_the_judge_nothing_on_the_validation_period(started, on_validation):
    assert started.asked, "start() was handed the recording judge, so it asked it something"
    assert on_validation(started.asked) == []


def test_start_measures_the_baseline_on_the_practice_period_and_asks_nothing_else(task, started):
    # no confidence level: the agent's ledger no longer shows one
    assert started.asked == [("score", "practice", task.champion, "--as-of", "2025-12")]


def test_start_makes_the_challenger_a_copy_of_the_baseline(started):
    assert started.challenger == started.champion == BASELINE


def test_start_the_agents_copy_has_two_comment_lines_the_challenger_and_the_threshold(started):
    assert started.agent_ledger[:2] == ["# Challenger: turn 0, practice MAE 5.656 MWh", THRESHOLD]


def test_start_the_agents_copy_has_no_validation_column(started):
    assert started.agent_ledger[2].split("\t") == [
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
    assert started.agent_ledger[3].split("\t") == [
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


# --- Turn 1: a clear gain, with the right practice numbers ---------------------------------


def test_turn_1_a_candidate_that_reaches_challenge_pct_is_the_new_challenger(turns):
    assert turns[1].row["verdict"] == "new challenger"


def test_turn_1_its_model_replaces_the_challenger_and_the_champion_stays_the_baseline(turns):
    assert (turns[1].challenger, turns[1].champion) == (REGRESSION, BASELINE)


def test_turn_1_the_agent_started_from_the_challenger(turns):
    assert turns[1].workspace_model == BASELINE  # the challenger: a copy of the baseline so far


def test_turn_1_the_practice_numbers_are_the_loops_own(turns):
    assert cells(turns[1].row, *PRACTICE) == ["5.656", "3.036", "100.0"]


def test_turn_1_the_judge_is_asked_about_the_practice_period_alone(task, turns):
    candidate = task.history / "turn_1.py"
    assert turns[1].asked == [("practice", task.challenger, candidate, "--as-of", "2025-12")]


def test_turn_1_the_full_ledger_has_no_validation_number(turns):
    assert cells(turns[1].row, *VALIDATION) == ["-", "-", "-"]


def test_turn_1_the_loop_prints_no_validation_number(turns):
    assert "validation" not in turns[1].printed
    assert "new challenger" in turns[1].printed


def test_turn_1_the_idea_and_the_lesson_come_from_the_structured_reply(turns):
    assert cells(turns[1].row, "idea", "lesson") == [
        "weekday plus heating/cooling regression",
        "Weekdays and temperature explain most of the load.",
    ]


def test_turn_1_reply_check_is_ok_when_the_agents_practice_numbers_match_the_loops(turns):
    assert turns[1].row["reply_check"] == "ok"


def test_turn_1_the_agents_copy_names_the_new_challenger(turns):
    assert turns[1].agent_ledger[:2] == ["# Challenger: turn 1, practice MAE 3.036 MWh", THRESHOLD]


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
    assert (
        saved["response"]["structured_output"]["idea"] == TURNS[1][1]["structured_output"]["idea"]
    )
    assert saved["response"]["total_cost_usd"] == 0.1


# --- Turn 2: a gain just short of challenge_pct, and a practice number the agent got wrong --


def test_turn_2_the_agent_started_from_the_challenger_not_the_champion(turns):
    assert turns[2].workspace_model == REGRESSION != turns[2].champion


def test_turn_2_a_candidate_just_short_of_challenge_pct_is_dropped_on_practice(turns):
    assert turns[2].row["verdict"] == "dropped on practice"


def test_turn_2_it_leaves_the_challenger_and_the_champion_as_they_were(turns):
    assert (turns[2].challenger, turns[2].champion) == (REGRESSION, BASELINE)


def test_turn_2_its_practice_numbers_are_the_loops_not_the_agents_2_5(turns):
    assert cells(turns[2].row, *PRACTICE) == ["5.0", "4.0", "89.99"]


def test_turn_2_reply_check_flags_the_agents_wrong_number(turns):
    assert turns[2].row["reply_check"] == "practice mismatch"


def test_turn_2_it_was_measured_against_the_challenger_turn_1(task, turns):
    assert turns[2].row["against"] == "1"
    assert [question[:2] for question in turns[2].asked] == [("practice", task.challenger)]


def test_turn_2_the_candidates_code_is_saved_in_history(task, turns):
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
    assert cells(turns[1].row, *PRACTICE) == ["5.656", "3.036", "100.0"]
    # the task's settings file is as it was, and the next turn's workspace has its values again
    towns = (ROOT / "tasks" / "town" / "task.toml").read_text()
    as_made = towns.replace("validation_months = 24", "validation_months = 12")  # conftest.py
    assert task.settings_file.read_text() == as_made
    assert turns[2].workspace_settings == turns[1].workspace_settings != TAMPERED_SETTINGS


# --- Turn 3: Claude Code gave up on the structured reply, but model.py changed ------------


def test_turn_3_no_structured_output_is_an_invalid_reply(turns):
    assert turns[3].row["verdict"] == "invalid reply"


def test_turn_3_practice_is_still_measured_so_the_ideas_result_isnt_lost(turns):
    assert cells(turns[3].row, *PRACTICE) == ["5.0", "4.0", "99.0"]


def test_turn_3_it_leaves_both_files_as_they_were_though_it_won_on_practice(turns):
    assert (turns[3].challenger, turns[3].champion) == (REGRESSION, BASELINE)


def test_turn_3_the_whole_response_is_saved_in_history_so_the_reason_isnt_lost(task, turns):
    saved = json.loads((task.history / "turn_3.json").read_text())
    assert saved["response"] == GAVE_UP


# --- Turns 4 to 8: replies the schema refuses ---------------------------------------------


@pytest.mark.parametrize("number", [4, 5, 6, 7, 8], ids=list(BAD_REPLIES))
def test_turns_4_to_8_a_reply_the_schema_refuses_is_an_invalid_reply(number, turns):
    assert cells(turns[number].row, "verdict", *VALIDATION) == ["invalid reply", "-", "-", "-"]


def test_turns_4_to_8_leave_the_challenger_as_it_was(turns):
    assert turns[8].challenger == REGRESSION


# --- Turn 9: a valid reply, but model.py is the challenger --------------------------------


def test_turn_9_an_unchanged_model_py_is_no_change(turns):
    assert turns[9].row["verdict"] == "no change"


def test_turn_9_nothing_is_measured(turns):
    assert cells(turns[9].row, *PRACTICE, *VALIDATION) == ["-"] * 6
    assert turns[9].asked == []


def test_turn_9_reply_check_says_the_agent_didnt_run_practice_py(turns):
    assert turns[9].row["reply_check"] == "not run"


def test_turn_9_an_idea_with_tabs_and_new_lines_stays_one_cell(turns):
    assert turns[9].row["idea"] == "tabs and new lines"


# --- Turn 10: model.py crashes in the loop's practice run, with the real judge ---------------


def test_turn_10_a_model_py_that_fails_the_loops_practice_run_is_crashed(turns):
    assert cells(turns[10].row, "verdict", *PRACTICE, *VALIDATION) == ["crashed"] + ["-"] * 6


def test_turn_10_it_leaves_both_files_as_they_were(turns):
    assert (turns[10].challenger, turns[10].champion) == (REGRESSION, BASELINE)


def test_turn_10_the_ledgers_show_only_the_word_crashed_never_the_error_text(turns):
    agents_copy = "\n".join(turns[10].agent_ledger)
    assert "crashed" in agents_copy
    assert "SECRET" not in agents_copy + turns[10].ledger


# --- Turn 11: no model.py comes back at all ------------------------------------------------


def test_turn_11_a_missing_model_py_is_no_change_too(turns):
    assert cells(turns[11].row, "verdict", *VALIDATION) == ["no change", "-", "-", "-"]
    assert turns[11].challenger == REGRESSION


# --- Turn 12: a win share of exactly challenge_pct ------------------------------------------


def test_turn_12_a_candidate_at_challenge_pct_is_the_new_challenger(turns):
    assert cells(turns[12].row, "verdict", "against") == ["new challenger", "1"]
    assert (turns[12].challenger, turns[12].champion) == (WITH_YESTERDAY, BASELINE)


def test_turn_12_the_agents_copy_names_turn_12_as_the_challenger(turns):
    assert turns[12].agent_ledger[0] == "# Challenger: turn 12, practice MAE 4.0 MWh"


def test_turn_12_reply_check_is_not_run_when_the_replys_practice_is_null(turns):
    assert turns[12].row["reply_check"] == "not run"


# --- Turn 13: practice numbers in the reply that would pass, but the loop measures 0% -------


def test_turn_13_the_agents_own_practice_numbers_cant_make_a_challenger(turns):
    assert cells(turns[13].row, "verdict", *PRACTICE, "reply_check") == [
        "dropped on practice",
        "5.0",
        "6.0",
        "0.0",
        "practice mismatch",
    ]
    assert turns[13].challenger == WITH_YESTERDAY


def test_turn_13_started_from_turn_12s_challenger(turns):
    assert turns[13].workspace_model == WITH_YESTERDAY
    assert turns[13].row["against"] == "12"


# --- After 13 turns: exploration never touched the validation period or the champion -------


def test_the_champion_never_changed_during_exploration(turns):
    assert {turn.champion for turn in turns.values()} == {BASELINE}


def test_no_turn_asked_the_judge_anything_but_practice(turns, on_validation):
    asked = [question for turn in turns.values() for question in turn.asked]
    assert {command for command, *_ in asked} == {"practice"}
    assert on_validation(asked) == []


def test_no_turn_counted_as_a_try(task, turns):
    assert ledger.try_count(ledger.read(task.ledger), "2025-12", 12) == 0


def test_no_turn_has_a_validation_number_or_a_margin_of_error(task, turns):
    rows = ledger.read(task.ledger)
    assert {cell for row in rows for cell in cells(row, *VALIDATION)} == {"-"}
    assert [number for number, turn in turns.items() if "MAE change " in turn.printed] == []


def test_following_against_rebuilds_the_challengers_lineage_back_to_the_champion(task, turns):
    rows = ledger.read(task.ledger)
    assert ledger.lineage(rows, ledger.challenger(rows)["turn"]) == ["12", "1", "0"]


def test_every_turns_row_is_an_exploration_measured_against_the_challenger_of_its_day(turns):
    assert {number: cells(turn.row, "event", "against") for number, turn in turns.items()} == {
        1: ["explore", "0"],
        **{number: ["explore", "1"] for number in range(2, 13)},
        13: ["explore", "12"],
    }


def test_no_row_is_a_confirmation_yet(turns):
    assert [turn.row["confirmation"] for turn in turns.values()] == ["-"] * 13


def test_after_13_turns_the_agents_copy_has_one_row_per_turn_with_the_verdicts(turns):
    verdict = ledger.AGENT_COLUMNS.index("verdict")
    verdicts = [line.split("\t")[verdict] for line in turns[13].agent_ledger[3:]]
    assert verdicts == (
        ["start", "new challenger", "dropped on practice"]
        + ["invalid reply"] * 6
        + ["no change", "crashed", "no change", "new challenger", "dropped on practice"]
    )


def test_the_agents_copy_shows_each_rows_event_and_against_too(turns):
    rows = [
        dict(zip(ledger.AGENT_COLUMNS, line.split("\t"), strict=True))
        for line in turns[13].agent_ledger[3:6]
    ]
    assert [cells(row, "turn", "event", "against") for row in rows] == [
        ["0", "start", "-"],
        ["1", "explore", "0"],
        ["2", "explore", "1"],
    ]


def test_after_13_turns_the_ledger_the_agent_reads_is_that_copy_not_the_full_ledger(turns):
    assert turns[13].workspace_ledger.splitlines()[2].split("\t") == ledger.AGENT_COLUMNS


def test_the_agents_brief_asks_it_to_beat_the_challenger_and_never_to_submit(turns):
    brief = turns[13].workspace_brief
    assert "python practice.py challenger.py model.py" in brief
    assert "submit" not in brief
    assert "confidence level" not in brief
    assert "60 lines" not in brief


# --- loop.explore(): turns that carry on from the ledger and the challenger it left ---------


@dataclass
class Explored:
    """What two separate `explore` runs left behind, and what the checks between them saw.

    Attributes
    ----------
    first : After
        After the first run: one turn, whose candidate became the challenger.
    second : After
        After the second run: one turn, which started from that challenger.
    turns : list[str]
        The full ledger's turn numbers after the second run.
    lost : str
        The line explore stopped with when the challenger file was missing while the ledger
        named a challenger other than the champion.
    lost_ledger_unchanged : bool
        Whether that stop left the full ledger as it was.
    missing : str
        The line explore stopped with when the challenger file was missing on a ledger whose
        challenger is the champion.
    reset : tuple[str, str]
        The champion's and the challenger's code after loop.reset().
    """

    first: After
    second: After
    turns: list[str]
    lost: str
    lost_ledger_unchanged: bool
    missing: str
    reset: tuple[str, str]


# The top of an agent's copy that the loop no longer writes: the champion, the try count with
# the judge's confidence level, and an old practice gate. The loop never trusts the copy it
# finds: it writes it afresh from the full ledger and today's settings.
STALE_AGENT_LEDGER = (
    "# Champion: turn 0, practice MAE 5.656 MWh\n"
    "# Try count: 12.00. Confidence level for the next idea: a win share of 99.62%"
    " over the judge's bootstrap resamples.\n"
    "# To be judged, an idea needs a win share of at least 90% over the practice bootstrap"
    " resamples.\n"
)


def explore_once(task, model_code, practice) -> After:
    """Run `explore 1` on a task, with a stand-in agent and a stand-in judge.

    Parameters
    ----------
    task : loop.Task
        The task.
    model_code : str or None
        What the stand-in agent writes over model.py, as stand_in_agent() takes it.
    practice : dict
        The stand-in judge's answer about the practice period.

    Returns
    -------
    After
        What the run left behind.
    """
    workspace, asked = {}, []
    judge = stand_in_judge({"score": {"mae": 5.656}, "practice": practice}, asked)
    agent = stand_in_agent(model_code, {"structured_output": reply(None)}, workspace)
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        loop.explore(task, 1, agent, judge)
    return after(task, workspace, asked, printed.getvalue())


@pytest.fixture(scope="module")
def explored(make_task) -> Explored:
    """Run `explore` on a task of its own: twice, then with its challenger file lost, then
    reset it, then on a fresh ledger whose challenger file is missing.

    Parameters
    ----------
    make_task : Callable
        The fixture in conftest.py that makes a task with its store filled.

    Returns
    -------
    Explored
        What each step left behind.
    """
    task = make_task("explore")
    task.champion.write_text(BASELINE)
    first = explore_once(task, REGRESSION, SMALL_GAIN)  # no ledger yet: it starts one first
    task.agent_ledger.write_text(STALE_AGENT_LEDGER)
    second = explore_once(task, WITH_YESTERDAY, NO_GAIN)
    turns = [row["turn"] for row in ledger.read(task.ledger)]

    task.challenger.unlink()  # the ledger names turn 1 as the challenger, the baseline as champion
    before = task.ledger.read_text()
    try:
        explore_once(task, WITH_YESTERDAY, SMALL_GAIN)
        lost = ""
    except SystemExit as stop:
        lost = str(stop.code)
    lost_ledger_unchanged = task.ledger.read_text() == before

    shutil.copy(task.history / "turn_1.py", task.challenger)  # as the stop says to
    loop.reset(task)
    reset = (task.champion.read_text(), task.challenger.read_text())

    loop.start(task, stand_in_judge({"score": {"mae": 5.656}}, []))
    task.challenger.unlink()  # the ledger names the baseline as both champion and challenger
    try:
        explore_once(task, None, SMALL_GAIN)
        missing = ""
    except SystemExit as stop:
        missing = str(stop.code)
    return Explored(first, second, turns, lost, lost_ledger_unchanged, missing, reset)


def test_explore_with_no_ledger_starts_one_then_plays_turn_1(explored):
    assert explored.turns[:2] == ["0", "1"]
    assert explored.first.challenger == REGRESSION


def test_improvements_carry_across_two_explore_runs(explored):
    # the second run's first turn started from the challenger the first run left
    assert explored.second.workspace_model == REGRESSION
    assert cells(explored.second.row, "turn", "against", "verdict") == [
        "2",
        "1",
        "dropped on practice",
    ]


def test_a_turn_hands_the_agent_a_fresh_copy_of_the_ledger_whatever_the_old_one_said(explored):
    # an agent's copy from before the challenger existed: the turn rewrites it from the full
    # ledger and the task's settings first, so the agent never reads the old confidence level
    top = explored.second.workspace_ledger.splitlines()[:2]
    assert top == ["# Challenger: turn 1, practice MAE 4.0 MWh", THRESHOLD]
    assert "Confidence level" not in explored.second.workspace_ledger


def test_the_next_turn_number_follows_the_ledgers_highest(explored):
    assert explored.turns == ["0", "1", "2"]


def test_neither_run_changes_the_champion(explored):
    assert explored.first.champion == explored.second.champion == BASELINE


def test_a_lost_challenger_file_stops_explore_and_names_the_history_file_to_copy_back(explored):
    assert "challenger.py" in explored.lost
    assert "turn_1.py" in explored.lost
    assert explored.lost_ledger_unchanged


def test_a_missing_challenger_file_stops_explore_even_when_the_ledger_names_the_champion(explored):
    assert "challenger.py is missing" in explored.missing
    assert "turn_0.py" in explored.missing


def test_reset_puts_the_baseline_back_into_both_model_files(explored):
    assert explored.reset == (BASELINE, BASELINE)


# --- The schema Claude Code gets is the schema the loop checks -------------------------


def test_the_agents_command_passes_json_schema_the_loops_own_reply_schema():
    sent = json.loads(loop.AGENT[loop.AGENT.index("--json-schema") + 1])
    assert sent == loop.REPLY_SCHEMA


def test_the_reply_has_no_submit_field():
    # the agent aims at beating the challenger on practice, not at the judge (docs/adr/0005)
    assert "submit" not in loop.REPLY_SCHEMA["properties"]
    assert loop.REPLY_SCHEMA["required"] == ["idea", "lesson", "practice"]


def test_the_agents_command_still_asks_for_output_format_json_with_the_tool_limits():
    assert loop.AGENT[loop.AGENT.index("--output-format") + 1] == "json"
    assert "--allowedTools" in loop.AGENT
