"""Proves that every command must be told which task it works on, and that the brief an agent
reads is still the one it always read. Run it from the repo root:

    uv run pytest tests/test_task.py

A task is a folder (docs/adr/0004): tasks/town, or the temporary one each test file gets (the
task fixture in conftest.py). The other test files show that the loop, the judge and the
sandboxes work on such a folder. This file checks the edges: no task named, a folder that
is not there, the two files the brief is made of, and that the framework's code imports
nothing from a task. About 10 seconds.
"""

import ast
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import loop
import settings

ROOT = Path(__file__).resolve().parent.parent


def run(*command) -> subprocess.CompletedProcess:
    """Run one of the repo's programs from the repo root, the way a person would, but with no
    login token: nothing here may start a real agent turn.

    Parameters
    ----------
    *command : str
        The program and its arguments, as typed after `uv run`.

    Returns
    -------
    subprocess.CompletedProcess
        The finished run, with what it printed.
    """
    env = {name: value for name, value in os.environ.items() if name != "CLAUDE_CODE_OAUTH_TOKEN"}
    return subprocess.run(
        [sys.executable, *command], cwd=ROOT, env=env, capture_output=True, text=True
    )


# --- There is no default task ---------------------------------------------------------------
# Every command that works on a task, each with everything it needs but the task.

COMMANDS = [
    ["loop.py", "run", "1"],
    ["loop.py", "advance"],
    ["loop.py", "holdout"],
    ["loop.py", "reset"],
    ["judge/judge.py", "score", "val", "tasks/town/scripts/answer_key.py", "--as-of", "2025-12"],
    ["judge/judge.py", "compare", "a.py", "b.py", "3", "--as-of", "2025-12"],
    ["judge/judge.py", "practice", "a.py", "b.py", "--as-of", "2025-12"],
    ["judge/judge.py", "periods", "--as-of", "2025-12"],
    ["judge/judge.py", "bar", "3"],
    ["tasks/town/scripts/make_data.py"],
    ["tasks/town/scripts/ingest.py", "--through", "2026-06"],
    # it stops before it downloads anything: no test may use the network
    ["tasks/tepco/scripts/fetch.py"],
    ["tasks/tepco/scripts/check.py"],
]
names = pytest.mark.parametrize("command", COMMANDS, ids=lambda command: " ".join(command[:2]))


@names
def test_a_command_given_no_task_stops_with_one_line_that_asks_for_one(command):
    stopped = run(*command)
    assert stopped.returncode != 0
    assert stopped.stdout == ""
    assert len(stopped.stderr.strip().splitlines()) == 1, stopped.stderr.strip()[-300:]
    assert "--task" in stopped.stderr


@names
def test_a_command_given_a_folder_that_is_not_there_stops_with_one_line_that_names_it(
    command, tmp_path
):
    missing = tmp_path / "twon"  # a task's name, misspelt
    stopped = run(*command, "--task", str(missing))
    assert stopped.returncode != 0
    assert stopped.stdout == ""
    assert len(stopped.stderr.strip().splitlines()) == 1, stopped.stderr.strip()[-300:]
    assert str(missing) in stopped.stderr
    assert not missing.exists()  # and the command did not make it


# --- A folder is a task when it has a settings file, task.toml, with every setting in it ----------
# The town's settings, tasks/town/task.toml, with one setting left out, misspelt or given a
# value it cannot have. Each command is told a folder that holds nothing else, so the
# settings are the first thing it could stop on.

TOWNS_SETTINGS = (ROOT / "tasks" / "town" / "task.toml").read_text()
BROKEN = {
    "a missing setting": (TOWNS_SETTINGS.replace('unit = "MWh"\n', ""), "unit"),
    "a misspelt setting": (TOWNS_SETTINGS.replace('unit = "MWh"', 'unti = "MWh"'), "unti"),
    # the reveal lag counts days back from the predicted day: 0 would be the day's own answer
    "a reveal lag below 1": (
        TOWNS_SETTINGS.replace("reveal_lag = 1", "reveal_lag = 0"),
        "reveal_lag",
    ),
    "a reveal lag that is not a whole number": (
        TOWNS_SETTINGS.replace("reveal_lag = 1", "reveal_lag = 1.5"),
        "reveal_lag",
    ),
}


def test_the_towns_settings_are_load_in_mwh_periods_of_6_12_and_12_months_and_a_reveal_lag_of_1():
    # what the judge and the practice script had typed in before tasks had settings files
    assert settings.read(ROOT / "tasks" / "town") == {
        "target": "load",
        "unit": "MWh",
        "holdout_months": 6,
        "validation_months": 12,
        "practice_months": 12,
        "reveal_lag": 1,
    }


@names
def test_a_command_given_a_folder_with_no_settings_file_stops_with_one_line_that_names_the_file(
    command, tmp_path
):
    folder = tmp_path / "town"
    folder.mkdir()  # a folder, but not a task: it has no task.toml
    stopped = run(*command, "--task", str(folder))
    assert stopped.returncode != 0
    assert stopped.stdout == ""
    assert len(stopped.stderr.strip().splitlines()) == 1, stopped.stderr.strip()[-300:]
    assert "task.toml" in stopped.stderr


@names
@pytest.mark.parametrize("broken", BROKEN, ids=list(BROKEN))
def test_a_command_given_a_missing_misspelt_or_impossible_setting_stops_with_one_line_that_names_it(
    command, broken, tmp_path
):
    text, name = BROKEN[broken]
    assert text != TOWNS_SETTINGS  # the setting really was left out, misspelt or changed
    (tmp_path / "task.toml").write_text(text)
    stopped = run(*command, "--task", str(tmp_path))
    assert stopped.returncode != 0
    assert stopped.stdout == ""
    assert len(stopped.stderr.strip().splitlines()) == 1, stopped.stderr.strip()[-300:]
    assert name in stopped.stderr


def test_build_is_the_one_command_of_the_loop_that_takes_no_task():
    built = run("loop.py", "build")
    assert built.returncode == 0, built.stderr[-300:]


# --- The brief is two files, and joined they are the brief the agent always had ---------------
# The town's description is tasks/town/agent/program.md, and the loop's rules are
# agent/rules.md. Before tasks were folders the two were one file, agent/program.md. This is
# the SHA-256 of that file with the dates of the as-of date 2025-12 filled in. See it with:
#
#     git show 51ea0e9:agent/program.md | uv run python -c "import hashlib, sys; print(hashlib.sha256(
#         sys.stdin.read().format(data_first='2023-01', data_last='2024-06',
#         practice_first='2023-07', practice_last='2024-06', practice_months=12,
#         validation_months=12).encode()).hexdigest())"
OLD_BRIEF_SHA256 = "5f4974f611f2aa19f929f9a57c39c9853e777e7ee8c238cd7bd4114037f5945a"
# Two parts are new since. Tasks got settings files, and the loop writes the ones practice.py
# reads into the workspace (loop.write_settings()): the brief says what that file is.
SETTINGS_JSON_BULLET = """\
- `settings.json`: what `practice.py` knows about the task, written by the loop each turn.
  `target` is the column a model predicts, `unit` the unit of the scores,
  `practice_months` the practice period's length and `reveal_lag` how many days before a
  predicted day the model's history ends. Changing it changes only what `practice.py` prints.
"""
# And tasks got a reveal lag, so the brief's sentence on what fit() and predict() are handed
# became one that is right for any lag. For the town's lag of 1 it says the same thing.
WHAT_A_MODEL_IS_HANDED = """\
`predict()` is called once per day, with
the history up to the day before it and no later day, whatever the column. `fit()` is called
before each month's first day, with that day's history.
"""
WHAT_A_MODEL_WAS_HANDED = """\
`fit()` gets every day before the month;
`predict()` is then called once per day. """


def test_the_towns_brief_with_the_loops_rules_put_in_is_the_brief_the_agent_always_had(
    task, filled_store
):
    brief = loop.brief(task, "2025-12")  # the test file's task holds a copy of the town's brief
    assert brief.count(SETTINGS_JSON_BULLET) == 1
    assert brief.count(WHAT_A_MODEL_IS_HANDED) == 1
    old = brief.replace(SETTINGS_JSON_BULLET, "")
    old = old.replace(WHAT_A_MODEL_IS_HANDED, WHAT_A_MODEL_WAS_HANDED)
    assert hashlib.sha256(old.encode()).hexdigest() == OLD_BRIEF_SHA256


def test_the_loops_rules_are_in_the_brief_once_between_the_towns_data_and_its_ideas(
    task, filled_store
):
    brief = loop.brief(task, "2025-12")
    headings = [line for line in brief.splitlines() if line.startswith("#")]
    assert headings == [
        "# Research brief: tomorrow's electricity use for a small town",  # the town's
        "## What the model knows when it predicts",
        "## Your data",
        "## Your files",  # the loop's rules
        "## How you're judged",
        "## Each turn, step by step",
        "## Rules",
        "## Ideas worth trying (any order)",  # the town's again
    ]


def test_a_tasks_brief_with_no_rules_line_stops_the_turn_with_one_line(task, filled_store):
    whole = task.brief.read_text()
    task.brief.write_text(whole.replace("{rules}", ""))
    try:
        with pytest.raises(SystemExit) as stopped:
            loop.brief(task, "2025-12")
    finally:
        task.brief.write_text(whole)
    assert "{rules}" in str(stopped.value)
    assert len(str(stopped.value).splitlines()) == 1


# --- What is the same for every task, and what is the town's own ---------------------------------


def tracked(folder) -> list[str]:
    """The files git holds in a folder of the repo, by name. Not what a run leaves behind,
    such as Python's cache."""
    listed = subprocess.run(
        ["git", "ls-files", folder], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return sorted(Path(line).name for line in listed.stdout.splitlines())


def test_the_top_level_agent_folder_holds_only_the_practice_script_and_the_loops_rules():
    assert tracked("agent") == ["practice.py", "rules.md"]


def test_the_towns_agent_folder_holds_its_brief_its_champion_and_the_agents_ledger():
    assert tracked("tasks/town/agent") == ["ledger.tsv", "model.py", "program.md"]


def test_the_towns_data_is_not_in_git():
    assert tracked("tasks/town/data") == []
    ignored = subprocess.run(
        ["git", "check-ignore", "tasks/town/data/store"], cwd=ROOT, capture_output=True
    )
    assert ignored.returncode == 0  # 0: git ignores it


def test_the_towns_scripts_folder_holds_its_five_scripts_and_the_top_level_one_is_gone():
    assert tracked("tasks/town/scripts") == [
        "answer_key.py",
        "bundle_sim.py",
        "ingest.py",
        "loop_sim.py",
        "make_data.py",
    ]
    assert tracked("scripts") == []


# --- The framework imports nothing from a task -----------------------------------------------
# A task's scripts may import the framework: the town's simulations call the judge's own
# period rule, reshuffle and bar. The other way round would tie the framework to one task
# (docs/adr/0004). The files searched are every Python file git holds outside tasks/ and
# tests/. The tests are left out: they run the town's scripts as programs, and a test may
# need to import a task's script to check it. A task's modules are the scripts in its
# scripts/ folder, by name, and anything imported through the name `tasks`. A task's model.py
# is not one of them: the model sandbox and the practice script import the model they are
# handed, which is what they are for.
# The search reads `import` lines only: it does not find a module that is named in a string
# and imported with importlib.


def imported(code) -> set[str]:
    """List the modules a piece of Python code imports.

    Parameters
    ----------
    code : str
        The code, as text. It is read, never run.

    Returns
    -------
    set[str]
        The first part of each imported name: "tasks" for `from tasks.town.scripts import
        ingest`, "make_data" for `import make_data`.
    """
    modules = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def test_no_code_outside_tasks_and_tests_imports_from_a_tasks_folder():
    listed = subprocess.run(
        ["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    framework = [
        name for name in listed.stdout.splitlines() if not name.startswith(("tasks/", "tests/"))
    ]
    assert "loop.py" in framework and "judge/judge.py" in framework  # the search has files to read
    task_modules = {"tasks"} | {path.stem for path in ROOT.glob("tasks/*/scripts/*.py")}
    assert "make_data" in task_modules  # and names to look for
    imports_found = [
        f"{name} imports {module}"
        for name in framework
        for module in sorted(imported((ROOT / name).read_text()) & task_modules)
    ]
    assert imports_found == []


def test_the_search_itself_finds_both_ways_of_importing_a_module():
    code = "import os\nimport make_data as recipe\nfrom tasks.town.scripts import ingest\n"
    assert imported(code) == {"os", "make_data", "tasks"}
