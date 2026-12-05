"""Proves that every command must be told which task it works on, and that the brief an agent
reads is still the one it always read. Run it from the repo root:

    uv run pytest tests/test_task.py

A task is a folder (docs/adr/0004): tasks/town, or the temporary one each test file gets (the
task fixture in conftest.py). The other test files show that the loop, the judge and the
sandboxes work on such a folder. This file checks the edges: no task named, a folder that
is not there, and the two files the brief is made of. About 10 seconds.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import loop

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
    ["judge/judge.py", "score", "val", "scripts/answer_key.py", "--as-of", "2025-12"],
    ["judge/judge.py", "compare", "a.py", "b.py", "3", "--as-of", "2025-12"],
    ["judge/judge.py", "practice", "a.py", "b.py", "--as-of", "2025-12"],
    ["judge/judge.py", "periods", "--as-of", "2025-12"],
    ["judge/judge.py", "bar", "3"],
    ["scripts/make_data.py"],
    ["scripts/ingest.py", "--through", "2026-06"],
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


def test_the_towns_brief_with_the_loops_rules_put_in_is_the_brief_the_agent_always_had(
    task, filled_store
):
    brief = loop.brief(task, "2025-12")  # the test file's task holds a copy of the town's brief
    assert hashlib.sha256(brief.encode()).hexdigest() == OLD_BRIEF_SHA256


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
