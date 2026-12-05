"""Proves that a task's settings reach every place that used to have the town's values typed
in. Run it from the repo root:

    uv run pytest tests/test_settings.py

A task says three things about itself in its settings file, task.toml: the target column's
name, the unit, and the lengths of the holdout, validation and practice periods. The town's
are load, MWh and 6, 12 and 12 months. This file makes more tasks with the town's own data
generator, make_data.py (the make_task fixture in conftest.py). Two are made under other
settings:

    renamed   the town's lengths, but the target column is called demand, in GWh. So every
              score must be the town's
    longer    demand in GWh too, and periods of 3, 18 and 6 months in place of 6, 12 and 12

Three more have their settings file changed by hand after they are made: one names a target
its store has no column for, and two change a period length under a ledger, one of them a
ledger started before the loop recorded its lengths.

Then it asks the judge, the practice script and the loop about them, and checks the answers
against dates and numbers typed into this file. The judge and the model sandbox are the real
ones; the agent is a stand-in, so no login token is needed. About 1 minute.
"""

import contextlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import loop
import store

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def renamed(make_task) -> loop.Task:
    """The town under another target name and unit: demand, in GWh."""
    return make_task("renamed", target="demand", unit="GWh")


@pytest.fixture(scope="module")
def longer(make_task) -> loop.Task:
    """The town under another target name and unit, and other period lengths: holdout 3
    months, validation 18 and practice 6."""
    return make_task(
        "longer",
        target="demand",
        unit="GWh",
        holdout_months=3,
        validation_months=18,
        practice_months=6,
    )


# Turns 0 and 1 of the example run, as in tests/test_loop.py, with the target column named as
# the task's settings say: TARGET is replaced by "load" for the town and "demand" here.
BASELINE = """
def fit(history) -> None:
    return None


def predict(state, history, today) -> float:
    return history["TARGET"].tail(7).mean()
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
    return np.linalg.lstsq(X, history["TARGET"].to_numpy(float), rcond=None)[0]


def predict(state, history, today) -> float:
    assert "TARGET" not in today, "the model was shown today's answer"
    X = _features([today["date"]], [today["temp_forecast"]])
    return float(X[0] @ state)
"""

# Turn 3's idea: the regression with yesterday's temperature too. A close call against the
# regression, so the two models win some re-deals each.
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
    return np.linalg.lstsq(X, history["TARGET"].to_numpy(float), rcond=None)[0]


def predict(state, history, today) -> float:
    prev = history["temp_forecast"].iloc[-1] if len(history) else today["temp_forecast"]
    X = _features([today["date"]], [today["temp_forecast"]], [prev])
    return float(X[0] @ state)
"""
CODES = {"baseline": BASELINE, "regression": REGRESSION, "yesterday": WITH_YESTERDAY}

# The town's scores for those two models on its three periods under the as-of date 2025-12:
# the example run's (tasks/town/state/ledger.tsv), as tests/test_as_of.py pins them.
#                      practice  val    holdout
TOWNS_SCORES = {"baseline": (5.656, 5.782, 5.819), "regression": (3.036, 2.915, 2.751)}


def code(name) -> str:
    """The code of one of the models above, for a task whose target is demand."""
    return CODES[name].replace("TARGET", "demand")


@pytest.fixture(scope="module")
def models(tmp_path_factory) -> dict[str, Path]:
    """Save the three models above for a task whose target is demand.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        pytest's own fixture, which makes temporary folders.

    Returns
    -------
    dict[str, Path]
        Each model's file, by name: "baseline", "regression" and "yesterday".
    """
    folder = tmp_path_factory.mktemp("models")
    for name in CODES:
        (folder / f"{name}.py").write_text(code(name))
    return {name: folder / f"{name}.py" for name in CODES}


def practice_py(task, work, champion, model) -> subprocess.CompletedProcess:
    """Run practice.py in an agent sandbox, as the agent would, on two of the models above.

    Parameters
    ----------
    task : loop.Task
        The task whose months the sandbox gets, as a turn under the as-of date 2025-12 would.
    work : Path
        An empty folder, which becomes the sandbox's workspace. It gets practice.py and the
        settings.json the loop writes for the task, as a turn's workspace does.
    champion : str
        The name of the model saved as champion.py.
    model : str
        The name of the model saved as model.py.

    Returns
    -------
    subprocess.CompletedProcess
        The finished run, with what practice.py printed.
    """
    work.chmod(0o755)  # so the sandbox's user may read it on Linux too (see tests/test_loop.py)
    shutil.copy(ROOT / "agent" / "practice.py", work / "practice.py")
    loop.write_settings(task, work)
    (work / "champion.py").write_text(code(champion))
    (work / "model.py").write_text(code(model))
    # fmt: off
    return subprocess.run(
        [
            "docker", "run", "--rm", "--pull", "never", "--network", "none",
            "-v", f"{work}:/work",
            *store.mounts(task.store, loop.agent_months(task, "2025-12")),
            "autoresearch-agent-sandbox", "python", "practice.py", "champion.py", "model.py",
        ],
        capture_output=True,
        text=True,
    )
    # fmt: on


def numbers(printed) -> dict[str, float]:
    """The three numbers practice.py printed, by name, or its error text if it printed none."""
    lines = [line.split() for line in printed.stdout.splitlines() if ":" in line]
    return {words[0].rstrip(":"): float(words[1]) for words in lines} or {
        "error": printed.stderr[-300:]
    }


def judge_says(task, *command) -> dict:
    """Ask the judge a question about a task, as the loop or a person would.

    Parameters
    ----------
    task : loop.Task
        The task. The judge is told its folder, and reads its settings and store there.
    *command : str
        The judge's command and what follows it, as typed after `uv run judge/judge.py`.

    Returns
    -------
    dict
        What the judge printed, or {"stopped": ...} with its error text if it stopped.
    """
    asked = subprocess.run(
        [sys.executable, "judge/judge.py", *command, "--task", str(task.folder)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if asked.returncode != 0:
        return {"stopped": asked.stderr.strip()[-300:]}
    return json.loads(asked.stdout)


def ends(found) -> dict:
    """Each period's first month, last month and number of months, as the judge printed them."""
    return {name: (months[0], months[-1], len(months)) for name, months in found.items()}


# --- The target: the town's data under another column name scores as the town does -----------


@pytest.mark.parametrize("name", ["baseline", "regression"])
def test_the_town_under_another_target_name_gets_the_towns_scores_on_all_three_periods(
    renamed, models, name
):
    scores = tuple(
        judge_says(renamed, "score", period, str(models[name]), "--as-of", "2025-12").get("mae")
        for period in ("practice", "val", "holdout")
    )
    assert scores == TOWNS_SCORES[name]


def test_practice_py_prints_the_towns_numbers_for_the_town_under_another_target_name(
    renamed, tmp_path
):
    printed = practice_py(renamed, tmp_path, "baseline", "regression")
    assert numbers(printed) == {"champion_mae": 5.656, "model_mae": 3.036, "wins_pct": 100.0}


def test_practice_py_says_its_scores_are_in_the_tasks_unit(renamed, tmp_path):
    printed = practice_py(renamed, tmp_path, "baseline", "regression")
    assert "on the practice period, in GWh" in printed.stdout
    assert "MWh" not in printed.stdout


# --- The unit: every score the loop prints or writes for the agent reads in the task's unit ---


@pytest.fixture(scope="module")
def started(renamed) -> dict[str, str]:
    """Start the renamed task's research from its baseline, as `loop.py run` does first, then
    score the holdout period, as `loop.py holdout` does.

    Parameters
    ----------
    renamed : loop.Task
        The task. Its champion becomes the baseline above, reading the demand column.

    Returns
    -------
    dict[str, str]
        What the start printed, under "start", and what the holdout printed, under "holdout".
        Under "agent_ledger", the agent's ledger the start wrote.
    """
    renamed.champion.write_text(code("baseline"))
    printed = {}
    for name, command in (("start", loop.start), ("holdout", loop.holdout)):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            command(renamed)
        printed[name] = out.getvalue()
    return printed | {"agent_ledger": renamed.agent_ledger.read_text()}


def test_the_agent_ledger_gives_the_champions_practice_score_in_the_tasks_unit(started):
    assert started["agent_ledger"].splitlines()[0] == "# Champion: turn 0, practice 5.656 GWh"


def test_the_loop_prints_its_scores_in_the_tasks_unit(started):
    # the baseline's practice and validation scores, as the start's row prints them
    assert "5.656 GWh" in started["start"] and "5.782 GWh" in started["start"]
    assert "average miss in GWh" in started["holdout"]
    assert "MWh" not in started["start"] + started["holdout"]


@pytest.fixture(scope="module")
def misnamed(make_task) -> loop.Task:
    """The town, after its settings file was changed by hand to name a target its store has
    no column for: lod, not load."""
    task = make_task("misnamed")
    town = task.settings_file.read_text()
    assert town.count('target = "load"\n') == 1
    task.settings_file.write_text(town.replace('target = "load"\n', 'target = "lod"\n'))
    return task


@pytest.mark.parametrize(
    "command",
    [
        ["loop.py", "run"],
        ["loop.py", "advance"],
        ["loop.py", "holdout"],
        ["judge/judge.py", "periods", "--as-of", "2025-12"],
    ],
    ids=["run", "advance", "holdout", "the judge"],
)
def test_a_target_the_store_has_no_column_for_stops_a_command_with_one_line(misnamed, command):
    stopped = subprocess.run(
        [sys.executable, *command, "--task", str(misnamed.folder)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert stopped.returncode != 0
    assert len(stopped.stderr.strip().splitlines()) == 1, stopped.stderr[-300:]
    assert "no column 'lod'" in stopped.stderr


# --- The periods: counted back from the as-of date with the task's own lengths ---------------


def test_the_judge_counts_the_periods_back_with_the_lengths_in_the_tasks_settings(longer):
    found = judge_says(longer, "periods", "--as-of", "2025-12")
    assert found.pop("as_of", None) == "2025-12", found
    assert ends(found) == {
        "training": ("2023-01", "2023-09", 9),
        "practice": ("2023-10", "2024-03", 6),
        "val": ("2024-04", "2025-09", 18),
        "holdout": ("2025-10", "2025-12", 3),
    }


def test_the_brief_gives_the_agent_the_tasks_period_lengths_and_unit(longer):
    brief = loop.brief(longer, "2025-12")
    for words in (
        "(the newest 6 months of your data)",
        "prints both average misses (GWh)",
        "one month at a time over the 18 months",
        "The score is the average miss in GWh",
        "reshuffles of the judge's 78 weeks",  # 2024-04 to 2025-09 is 548 days: 78 whole weeks
        "counts 1/18 less for each",
        "nothing once all 18 months are new",
    ):
        assert words in brief


def test_the_judge_and_practice_py_print_the_same_numbers_under_settings_other_than_the_towns(
    longer, models, tmp_path
):
    # the practice period is 2023-10 to 2024-03: 183 days, so 26 blocks are re-dealt, not 52
    printed = numbers(practice_py(longer, tmp_path, "regression", "yesterday"))
    regression, yesterday = str(models["regression"]), str(models["yesterday"])
    judged = judge_says(longer, "practice", regression, yesterday, "--as-of", "2025-12")
    assert 0 < judged["win_pct"] < 100, judged  # a close call, so the re-deals decide it
    assert printed == {
        "champion_mae": judged["champion_mae"],
        "model_mae": judged["candidate_mae"],
        "wins_pct": judged["win_pct"],
    }


# --- The lengths: fixed once a ledger has been started, until a reset -------------------------


def loop_py(task, *command) -> subprocess.CompletedProcess:
    """Run one of the loop's commands on a task, as a person would.

    Parameters
    ----------
    task : loop.Task
        The task. The loop is told its folder, and reads its settings there.
    *command : str
        The command, as typed after `uv run loop.py`.

    Returns
    -------
    subprocess.CompletedProcess
        The finished run, with what it printed.
    """
    return subprocess.run(
        [sys.executable, "loop.py", *command, "--task", str(task.folder)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def lengths_changed(make_task) -> loop.Task:
    """A task whose ledger was started under the town's lengths, and whose settings file was
    then changed by hand to a holdout period of 3 months.

    Parameters
    ----------
    make_task : Callable[..., loop.Task]
        The fixture in conftest.py that makes tasks.

    Returns
    -------
    loop.Task
        The task, as it was read before its settings file changed.
    """
    task = make_task("fixed")
    task.champion.write_text(CODES["baseline"].replace("TARGET", "load"))
    with contextlib.redirect_stdout(io.StringIO()):
        loop.start(task)
    town = task.settings_file.read_text()
    assert town.count("holdout_months = 6\n") == 1
    task.settings_file.write_text(town.replace("holdout_months = 6\n", "holdout_months = 3\n"))
    return task


@pytest.fixture(scope="module")
def refused(lengths_changed) -> dict[str, subprocess.CompletedProcess]:
    """Run, advance and score the holdout period of that task.

    Returns
    -------
    dict[str, subprocess.CompletedProcess]
        Each command's finished run, by the command's name.
    """
    return {command: loop_py(lengths_changed, command) for command in ("run", "advance", "holdout")}


@pytest.fixture(scope="module")
def started_again(refused, lengths_changed) -> subprocess.CompletedProcess:
    """After those three, reset the task, start its research again and score its holdout period.

    Returns
    -------
    subprocess.CompletedProcess
        The holdout command's finished run, with what it printed.
    """
    reset = loop_py(lengths_changed, "reset")
    assert reset.returncode == 0, reset.stderr[-300:]
    with contextlib.redirect_stdout(io.StringIO()):
        loop.start(loop.Task(lengths_changed.folder))  # read again: its settings file changed
    return loop_py(lengths_changed, "holdout")


@pytest.mark.parametrize("command", ["run", "advance", "holdout"])
def test_a_command_refuses_lengths_other_than_the_ledger_was_started_under_and_names_reset(
    refused, lengths_changed, command
):
    stopped = refused[command]
    assert stopped.returncode != 0
    assert len(stopped.stderr.strip().splitlines()) == 1, stopped.stderr
    assert f"uv run loop.py reset --task {lengths_changed.folder}" in stopped.stderr


def test_after_a_reset_the_research_starts_again_under_the_new_lengths(started_again):
    assert started_again.returncode == 0, started_again.stderr[-300:]
    assert "validation is 2024-10 to 2025-09, holdout is 2025-10 to 2025-12" in started_again.stdout


@pytest.fixture(scope="module")
def from_before(make_task) -> loop.Task:
    """A task whose ledger was started before the loop recorded a ledger's period lengths.

    Parameters
    ----------
    make_task : Callable[..., loop.Task]
        The fixture in conftest.py that makes tasks.

    Returns
    -------
    loop.Task
        The task: a ledger, and no record of the lengths it was started under.
    """
    task = make_task("before")
    task.champion.write_text(CODES["baseline"].replace("TARGET", "load"))
    with contextlib.redirect_stdout(io.StringIO()):
        loop.start(task)
    task.lengths_file.unlink()  # as a ledger started before the record existed has none
    return task


def test_a_ledger_from_before_the_record_is_held_to_the_lengths_it_is_first_checked_under(
    from_before,
):
    # the store reaches no month after the as-of date, so an advance that gets past the
    # check stops on that
    first = loop_py(from_before, "advance")
    assert "Nothing to advance to" in first.stderr, first.stderr[-300:]
    town = from_before.settings_file.read_text()
    from_before.settings_file.write_text(
        town.replace("holdout_months = 6\n", "holdout_months = 3\n")
    )
    stopped = loop_py(from_before, "advance")
    assert f"uv run loop.py reset --task {from_before.folder}" in stopped.stderr, stopped.stderr
