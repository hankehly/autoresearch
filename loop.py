"""The research loop, for one task: a folder such as tasks/town (docs/adr/0004).

The loop explores, and the researcher confirms (docs/adr/0005). Exploring builds up a
challenger, agent/challenger.py beside the champion's agent/model.py, over many turns, using
the practice period alone. No turn is a try, no turn reads the validation period, and no turn
changes the champion. A confirmation, run by hand, has the judge compare the challenger with
the champion on the validation period: it is one try, and a challenger kept becomes the
champion (confirm() below). Each turn:
  1. put the agent's files in a fresh, empty workspace: practice.py from agent/ with the
     settings it needs, and the task's own challenger (as model.py), ledger and brief, the
     brief with the loop's rules and the dates put in
  2. a fresh Claude Code session reads program.md + ledger.tsv and changes model.py. It works
     in the agent sandbox: a container that sees only that workspace and the months of the
     data store up to the end of the practice period, and reaches only Claude's API.
     It finishes with a structured reply: its idea, a lesson and its practice numbers
  3. only model.py comes back, the candidate, and the loop measures it against the
     challenger on the practice period itself (the judge does the measuring, in the model
     sandbox)
  4. if its win share over the practice bootstrap resamples reached the task's
     challenge_pct, it replaces the challenger. Either way the verdict goes into both
     ledgers (ledger.py knows their formats and what each verdict means)

    uv run loop.py explore 5 --task tasks/town # five more turns (continues from the ledger and the challenger)
    uv run loop.py confirm --task tasks/town   # by hand: judge the challenger against the champion, one try
    uv run loop.py advance --task tasks/town   # by hand, between batches: move the as-of date to the store's newest month
    uv run loop.py advance --to MONTH --task tasks/town   # or to a month the store holds, short of the newest
    uv run loop.py holdout --task tasks/town   # score the holdout period once, at the end
    uv run loop.py reset --task tasks/town     # back to the baseline, and to the as-of date the research started under
    uv run loop.py build                       # build the Docker images (every other command but reset does this first anyway)

Every command but build works on one task and must be told which: there is no default task.
The Task class below says where each part of a task sits in its folder.

The data comes from the task's data store (store.py). For the town,
`uv run tasks/town/scripts/make_data.py --task tasks/town` builds it.
The periods (training, practice, validation, holdout) are counted back from the as-of date,
the one month in the task's state/as_of.txt. The judge works them out (periods() in judge.py),
but it never reads that file: each command here reads the as-of date once and tells the judge
with every question.
"""

import argparse
import calendar
import contextlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import jsonschema

import ledger
import settings
import store

ROOT = Path(__file__).parent.resolve()
# What every task's agent is shown, whatever the task: practice.py, and the loop's rules,
# which brief() puts into the task's own brief.
AGENT_FOLDER, JUDGE = ROOT / "agent", ROOT / "judge"


class Task:
    """Where each part of one task sits in its folder (docs/adr/0004), and its settings.

    Every function below that works on a task is handed one of these, so none of them works
    on a task it was not told about. Making one writes nothing. It reads one file, the
    task's settings, once, so the loop works under the settings it started with. The judge
    reads them again each time it is asked, so change them only between commands.

    Parameters
    ----------
    named : str or Path or None
        The task's folder as it was named on the command line, for example tasks/town. It
        may sit anywhere, inside this repo or outside it. None if no task was named.

    Attributes
    ----------
    named : str or Path
        The task's folder as it was named: what the loop's messages call it.
    folder : Path
        The task's folder, as a full path.
    settings_file : Path
        The task's settings, task.toml (settings.py). A folder is a task when it has one.
        The judge reads it too.
    settings : dict
        What it says: the target column's name, the unit, the three period lengths and
        the reveal lag.
    store : Path
        Its data store (store.py). The judge looks it up itself, as it does the settings:
        the models it scores are handed to it as paths.
    agent : Path
        What this task's agent is shown: the three files below.
    brief : Path
        The task's brief: what is predicted and with what data. brief() puts the loop's
        rules into it.
    champion : Path
        The current best model: the baseline, or a challenger a confirmation kept.
        Exploration never changes it; confirm() alone does.
    challenger : Path
        The model each exploration turn starts from (docs/adr/0005). A candidate that beats
        it on the practice period is copied over it.
    agent_ledger : Path
        The agent's copy of the ledger: rewritten from the full one after every row, without
        the validation columns.
    state : Path
        What the loop writes as the research runs: the four parts below. No sandbox is
        shown any of it.
    as_of_file : Path
        The as-of date: one line holding one month, the last month the research may use.
        Nothing but read_as_of() reads it; the judge is told the date. Only advance() and
        reset() write it.
    ledger : Path
        The full ledger (ledger.py). It holds every score and is never copied into the
        agent's workspace.
    lengths_file : Path
        The period lengths the ledger was started under, from the settings. start() writes
        it with the ledger's first row, reset() deletes it, and need_same_lengths() holds
        the ledger to it.
    history : Path
        Each turn's model and the agent's whole response.

    Raises
    ------
    SystemExit
        If no task was named, there is no such folder, it has no settings file, or a setting
        is missing or misspelt (settings.py says which, in one line).
    """

    def __init__(self, named) -> None:
        self.store = store.of(named)  # stops here if no task was named, or it is no task
        self.named = named
        self.folder = Path(named).resolve()
        self.settings_file = self.folder / settings.FILE
        self.settings = settings.read(named)  # stops here if a setting is missing or misspelt
        self.agent = self.folder / "agent"
        self.brief = self.agent / "program.md"
        self.champion = self.agent / "model.py"
        self.challenger = self.agent / "challenger.py"
        self.agent_ledger = self.agent / "ledger.tsv"
        self.state = self.folder / "state"
        self.as_of_file = self.state / "as_of.txt"
        self.ledger = self.state / "ledger.tsv"
        self.lengths_file = self.state / "period_lengths.json"
        self.history = self.state / "history"


# folders in docker/, each built as the Docker image autoresearch-<name>
IMAGES = ["model-sandbox", "agent-sandbox", "agent-proxy"]
NETWORK = "autoresearch-agent-net"  # the agent sandbox's network: its only way out is the proxy
PROXY = "autoresearch-agent-proxy"  # the proxy's container: squid, which lets through Claude's API alone

# The agent's reply: a JSON object in this shape, not free text. Claude Code gets the schema
# through --json-schema and returns the object as "structured_output"; turn() checks the
# object against the same schema again, because a run can end without a valid one.
REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "idea": {
            "type": "string",
            "minLength": 3,
            "maxLength": 100,
            "description": "The idea you tried, in under 12 words",
        },
        "lesson": {
            "type": "string",
            "minLength": 3,
            "maxLength": 300,
            "description": "One sentence: what this turn taught you",
        },
        "practice": {
            "description": "What practice.py printed for challenger.py vs model.py, or null if you couldn't run it",
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "challenger_mae": {"type": "number", "exclusiveMinimum": 0},
                        "model_mae": {"type": "number", "exclusiveMinimum": 0},
                        "wins_pct": {"type": "number", "minimum": 0, "maximum": 100},
                    },
                    "required": ["challenger_mae", "model_mae", "wins_pct"],
                    "additionalProperties": False,
                },
                {"type": "null"},
            ],
        },
    },
    # no "submit": the loop measures every candidate against the challenger itself, and the
    # agent aims at the challenger on practice, never at the judge (docs/adr/0005)
    "required": ["idea", "lesson", "practice"],
    "additionalProperties": False,
}

# The steps of a turn are in agent/rules.md, which brief() puts into the task's brief.
PROMPT = "Read program.md and follow its steps. Finish with the structured reply."
# fmt: off
# (the formatter leaves this list alone: each line is one setting, with its reason beside it)
AGENT = [
    "timeout", "1800",                                   # a turn still running after 30 minutes is stopped
    "claude", "-p", PROMPT,
    "--model", "sonnet",
    "--permission-mode", "acceptEdits",                  # may edit files in its own workspace only
    "--allowedTools", "Bash(python *),Bash(python3 *)",  # and run python; anything else is refused
    "--disallowedTools", "WebSearch,WebFetch",           # no web tools: its only sources are the agent's files
    "--output-format", "json",
    "--json-schema", json.dumps(REPLY_SCHEMA),           # the reply's shape; it comes back as "structured_output"
]
# fmt: on


def build(names=IMAGES) -> None:
    """Build Docker images. Quick when nothing has changed: Docker reuses its cache.

    Parameters
    ----------
    names : list[str]
        The images to build, each one of IMAGES. All three unless told otherwise.
    """
    for name in names:
        image = f"autoresearch-{name}"
        subprocess.run(
            ["docker", "build", "--quiet", "-t", image, str(ROOT / "docker" / name)],
            check=True,
            stdout=subprocess.DEVNULL,
        )


def need_login_token() -> None:
    """Stop with instructions if there's no login token to pass into the agent sandbox.

    (Your Mac keeps its own Claude login in the Keychain, which a container can't use.)
    """
    if not os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        sys.exit(
            "The agent sandbox needs a Claude login token. In your shell, run:\n"
            "    claude setup-token\n"
            "    export CLAUDE_CODE_OAUTH_TOKEN=<the token it prints>\n"
            "then run this command again."
        )


def start_proxy() -> None:
    """Start the proxy: the only way out of the agent sandbox's network.

    It leads to Claude's API alone. It keeps running after a run, and its log lists every
    request the agent sent through it (the next run or test starts a fresh proxy, with an
    empty log)::

        docker exec autoresearch-agent-proxy cat /var/log/squid/access.log
    """
    # remove an old proxy, if any
    subprocess.run(["docker", "rm", "--force", PROXY], capture_output=True)
    # and an old network, however it was made
    subprocess.run(["docker", "network", "rm", NETWORK], capture_output=True)
    # --internal: no way out of it but the proxy
    subprocess.run(
        ["docker", "network", "create", "--internal", NETWORK],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        # the container is named after its image
        ["docker", "run", "--detach", "--name", PROXY, "--network", NETWORK, PROXY],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    # the proxy's other side: the internet
    subprocess.run(["docker", "network", "connect", "bridge", PROXY], check=True)
    for _ in range(
        50
    ):  # wait up to 5 seconds for squid to start listening (it takes about half a second)
        logs = subprocess.run(["docker", "logs", PROXY], capture_output=True, text=True)
        if "Accepting HTTP Socket connections" in logs.stdout + logs.stderr:
            return
        time.sleep(0.1)
    raise RuntimeError(f"the proxy didn't start; see: docker logs {PROXY}")


def read_as_of(task) -> str:
    """Read a task's as-of date.

    start(), turn(), confirm(), advance() and holdout() each read it once and hand it to
    every function they call, so all of a turn is measured under one as-of date.

    Parameters
    ----------
    task : Task
        The task.

    Returns
    -------
    str
        The month in its state/as_of.txt, written as year-month.
    """
    return task.as_of_file.read_text().strip()


def record_lengths(task) -> None:
    """Record the period lengths a task's settings give, as those its ledger is held to.

    Parameters
    ----------
    task : Task
        The task.
    """
    task.lengths_file.write_text(json.dumps(settings.lengths(task.settings), indent=2) + "\n")


def need_same_lengths(task) -> None:
    """Stop if a task's settings give other period lengths than its ledger was started under.

    Every row of one ledger is measured under the same periods: start() records the lengths
    when it starts the ledger, and only reset() clears the record. A ledger started before
    the loop kept this record gets one the first time it is checked: the lengths the settings
    give then.

    Parameters
    ----------
    task : Task
        The task.

    Raises
    ------
    SystemExit
        If the lengths differ, with one line that names reset.
    """
    if not task.ledger.exists():
        return  # nothing to hold to: start() records the lengths with the ledger's first row
    if not task.lengths_file.exists():
        record_lengths(task)  # a ledger from before the record existed
    started = json.loads(task.lengths_file.read_text())
    now = settings.lengths(task.settings)
    if started != now:
        # each written as, for example, "holdout_months 6, validation_months 12, practice_months 12"
        was = ", ".join(f"{name} {n}" for name, n in started.items())
        gives = ", ".join(f"{name} {n}" for name, n in now.items())
        sys.exit(
            f"{task.named}: its ledger was started under {was}, but its {settings.FILE} gives "
            f"{gives}. A ledger's period lengths are fixed. To start again under the new ones: "
            f"uv run loop.py reset --task {task.named}"
        )


def judge(task, *args) -> dict:
    """Run the judge as a process of its own, on one task, and read its answer.

    Parameters
    ----------
    task : Task
        The task. The judge is told its folder, where it reads the settings and the data
        store.
    *args
        The judge's command and what follows it, as on the command line: for example
        `judge(task, "practice", champion, candidate, "--as-of", as_of)`. Every command but
        `bar` needs the as-of date: the judge never looks it up.

    Returns
    -------
    dict
        What the judge printed, a JSON object. If the judge failed, `{"error": ...}` with
        the last line of its error text.
    """
    run = subprocess.run(
        [sys.executable, str(JUDGE / "judge.py"), *map(str, args), "--task", str(task.folder)],
        capture_output=True,
        text=True,
        timeout=900,
    )
    if run.returncode != 0:
        lines = run.stderr.strip().splitlines()
        return {"error": lines[-1] if lines else "judge failed"}
    return json.loads(run.stdout)


def periods(task, as_of, judge=judge) -> dict:
    """Ask the judge for a task's periods, which it counts back from an as-of date.

    Parameters
    ----------
    task : Task
        The task.
    as_of : str
        The as-of date, written as year-month. It need not be the one in the task's
        state/as_of.txt: advance() asks about the date it is about to move to.
    judge : Callable[..., dict]
        Who is asked: judge() unless a command hands over the judge it was handed.

    Returns
    -------
    dict
        "as_of", and the months of "training", "practice", "val" and "holdout", oldest
        first, each written as year-month.

    Raises
    ------
    SystemExit
        If the judge can't work them out: the store doesn't reach the as-of date, or has no
        month before the practice period.
    """
    found = judge(task, "periods", "--as-of", as_of)
    if "error" in found:
        sys.exit(found["error"])
    return found


def agent_months(task, as_of) -> list[str]:
    """List the months of a task's data store the agent has.

    Parameters
    ----------
    task : Task
        The task.
    as_of : str
        The as-of date, written as year-month.

    Returns
    -------
    list[str]
        The training and practice periods: every month in the store up to the end of the
        practice period, oldest first. A month that arrived after the as-of date is not
        among them, and no sandbox gets it.
    """
    found = periods(task, as_of)
    return found["training"] + found["practice"]


def whole_weeks(months) -> int:
    """Count the whole weeks in some months: the 7-day blocks the judge's bootstrap resamples draw from.

    weeks() in judge.py numbers the blocks, and gives the days left over to the last one.

    Parameters
    ----------
    months : list[str]
        The months, each written as year-month.

    Returns
    -------
    int
        How many whole weeks their days make: 52 for any 12 months, 78 for any 18.
    """
    days = sum(calendar.monthrange(int(month[:4]), int(month[5:]))[1] for month in months)
    return days // 7


def known_until(reveal_lag) -> str:
    """Say which day is the newest in a model's history when it predicts a day.

    Parameters
    ----------
    reveal_lag : int
        The task's reveal lag, in days.

    Returns
    -------
    str
        "the day before it" for a lag of 1, "2 days before it" for a lag of 2: words that
        finish the brief's sentence "the history up to ...".
    """
    return "the day before it" if reveal_lag == 1 else f"{reveal_lag} days before it"


def brief(task, as_of) -> str:
    """Write a turn's brief: the task's brief, with the loop's rules and the dates put in.

    The brief is two files. The task's own (its agent/program.md) says what is predicted and
    with what data, and has a line that reads {rules}. The loop's rules (agent/rules.md) are
    the same for every task, and go where that line is. Both are templates: they name no date
    themselves, so they stay right when the as-of date advances.

    Parameters
    ----------
    task : Task
        The task.
    as_of : str
        The as-of date, written as year-month.

    Returns
    -------
    str
        The text of the two files as one, with each {name} replaced: the first and last
        month of the agent's data and of the practice period, the lengths of the practice
        and validation periods in months, the weeks the judge's bootstrap resamples draw from, the unit, and the
        newest day a model knows when it predicts one (known_until()).

    Raises
    ------
    SystemExit
        If the task's brief has no {rules} line, so the agent would never be told the steps
        of a turn.
    """
    found = periods(task, as_of)
    months = found["training"] + found["practice"]  # the agent's months
    names = dict(
        data_first=months[0],
        data_last=months[-1],
        practice_first=found["practice"][0],
        practice_last=found["practice"][-1],
        practice_months=task.settings["practice_months"],
        validation_months=task.settings["validation_months"],
        validation_weeks=whole_weeks(found["val"]),
        unit=task.settings["unit"],
        known_until=known_until(task.settings["reveal_lag"]),
    )
    own = task.brief.read_text()
    if "{rules}" not in own:
        sys.exit(f"{task.brief} has no {{rules}} line, which is where the loop's rules go.")
    rules = (AGENT_FOLDER / "rules.md").read_text().format(**names)
    # .strip(): the {rules} line already ends in a new line of its own
    return own.format(rules=rules.strip(), **names)


# The settings practice.py needs: it scores the target column, says the unit, counts the
# practice period back from the end of the agent's months, and holds each day back as long
# as the judge does.
PRACTICE_SETTINGS = ["target", "unit", "practice_months", "reveal_lag"]


def write_settings(task, work) -> None:
    """Write the settings practice.py needs into a workspace, as settings.json.

    practice.py runs in the agent sandbox, which has no copy of the task's settings file. So
    each turn the loop writes the values it needs beside it: values only, no code
    (docs/adr/0003). The agent may change them, but nothing recorded depends on them: the
    loop and the judge read the task's own settings file.

    Parameters
    ----------
    task : Task
        The task.
    work : Path
        The turn's workspace.
    """
    values = {name: task.settings[name] for name in PRACTICE_SETTINGS}
    (work / "settings.json").write_text(json.dumps(values, indent=2) + "\n")


def agent_sandbox(task, work, as_of) -> list[str]:
    """The docker command that starts the agent sandbox, up to the image name.

    The sandbox sees only the turn's workspace and the agent's months of the task's data
    store, and its only way out is the proxy.

    Parameters
    ----------
    task : Task
        The task.
    work : Path
        The turn's workspace.
    as_of : str
        The as-of date, written as year-month: it decides which months the agent has.

    Returns
    -------
    list[str]
        The command, ready for what should run in the sandbox to be added after it.
    """
    # fmt: off
    # (the formatter leaves this list alone: each line is one setting, with its reason beside it)
    return [
        "docker", "run", "--rm", "--pull", "never",
        "--network", NETWORK,                                # no internet, except through the proxy
        "-e", f"HTTPS_PROXY=http://{PROXY}:3128",            # so Claude Code sends its requests to the proxy
        "-e", "CLAUDE_CODE_OAUTH_TOKEN",                     # your login token, passed on by name from your shell
        "-e", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",  # no update checks or error reports
        "-v", f"{work}:/work",                               # the turn's workspace: the only folder it can change
        *store.mounts(task.store, agent_months(task, as_of)),  # the agent's months, read-only at /data
        "autoresearch-agent-sandbox",
    ]
    # fmt: on


def run_agent(task, work, as_of) -> dict:
    """Run one agent session in the agent sandbox, on the workspace.

    Parameters
    ----------
    task : Task
        The task.
    work : Path
        The turn's workspace.
    as_of : str
        The as-of date, written as year-month: it decides which months the agent has.

    Returns
    -------
    dict
        What Claude Code printed: a JSON object with the agent's "structured_output", its
        "result" text and the cost.
    """
    run = subprocess.run(agent_sandbox(task, work, as_of) + AGENT, capture_output=True, text=True)
    try:
        return json.loads(run.stdout)
    except json.JSONDecodeError:
        return {"result": run.stdout[-1000:] + run.stderr[-1000:]}


def check_reply(reported, measured) -> str:
    """Say whether the agent decided on the same practice numbers the ledger records.

    reported is the "practice" part of its reply; measured is the loop's own measurement
    (None if there is none).
    The loop's numbers are the record either way, so this never changes a verdict.
    """
    if reported is None:
        return "not run"  # the agent says it couldn't run practice.py
    if measured is None:
        return "-"  # nothing to compare with
    gaps = (
        # the judge calls the first model it measures the champion: in a turn, the challenger
        abs(reported["challenger_mae"] - measured["champion_mae"]),  # in the task's unit
        abs(reported["model_mae"] - measured["candidate_mae"]),
    )
    wins_gap = abs(reported["wins_pct"] - measured["win_pct"])  # in points
    # rounded, so floating-point error can't push a gap of exactly 0.001 over the line
    if round(max(gaps), 6) > 0.001 or round(wins_gap, 6) > 0.1:
        return "practice mismatch"
    return "ok"


def copy_candidate(work, candidate) -> bool:
    """Bring back the agent's model.py, but only if it's a plain file.

    A shortcut (symlink) would be followed here on your Mac, so it could point at any file.
    """
    submitted = work / "model.py"
    if submitted.is_symlink() or not submitted.is_file():
        return False
    shutil.copy(submitted, candidate)
    return True


def write_agent_ledger(task) -> None:
    """Write a task's agent ledger afresh from its full ledger and its settings.

    The agent reads the two lines on top as what it must beat: the challenger, and
    challenge_pct. So the copy is written from the newest of both, never trusted as it was
    left: a copy written by an older loop, or before challenge_pct was changed, would tell
    the agent the wrong thing.

    Parameters
    ----------
    task : Task
        The task. Its full ledger exists.
    """
    rows = ledger.read(task.ledger)
    unit = task.settings["unit"]
    task.agent_ledger.write_text(ledger.agent_copy(rows, task.settings["challenge_pct"], unit))


def log(task, turn, as_of, idea, verdict, **cells) -> None:
    """Add a row to a task's full ledger and print it, then rewrite the agent's copy.

    cells are the row's other columns by name; those left out show as "-". Every row records
    the as-of date it was measured under, as_of. The agent's copy is rewritten after every
    row, so the challenger on top of it is always the newest.

    Parameters
    ----------
    task : Task
        The task whose ledgers get the row.
    turn : int or str
        The turn's number, or "-" for a row that is no turn.
    as_of : str
        The as-of date the row was measured under, written as year-month.
    idea : str
        The idea, in a few words.
    verdict : str
        One of the verdicts in ledger.py.
    **cells
        The row's other columns, by name.
    """
    row = ledger.add(task.ledger, turn, as_of, idea, verdict, **cells)
    unit = task.settings["unit"]
    print(
        f"turn {turn}: {row['idea']} | practice MAE {row['practice_against']} -> {row['practice']} {unit},"
        f" win share {row['practice_wins']}% | {verdict}",
        flush=True,
    )
    write_agent_ledger(task)


def practice_mae(task, model, as_of, judge) -> float:
    """Measure one of a task's models on the practice period.

    Only judging an idea may score the validation period (docs/adr/0005), so this never
    does. It writes nothing, so advance() can measure under a date it has not moved to yet.

    Parameters
    ----------
    task : Task
        The task.
    model : Path
        The model's file, such as the task's champion or challenger.
    as_of : str
        The as-of date the practice period is counted back from, written as year-month.
    judge : Callable[..., dict]
        Who does the measuring: judge(), or a test's stand-in.

    Returns
    -------
    float
        Its MAE on the practice period, in the task's unit.

    Raises
    ------
    SystemExit
        If the judge can't score it.
    """
    score = judge(task, "score", "practice", model, "--as-of", as_of)
    if "error" in score:
        sys.exit(f"{model.name} could not be measured: {score['error']}")
    return score["mae"]


@contextlib.contextmanager
def put_back(*paths) -> Iterator[None]:
    """Put files back as they were if what runs inside is cut short.

    Each file is read before the block runs. If the block ends in an error, a timeout or
    Ctrl-C, each one is written back whole (ledger.replace_whole()), and one that did not
    exist before is removed. Then the error goes on. A block that ends normally keeps what
    it wrote.

    Parameters
    ----------
    *paths : Path
        The files the block may write.

    Yields
    ------
    None
        Nothing: the block runs.
    """
    before = {path: path.read_bytes() if path.exists() else None for path in paths}
    try:
        yield
    except BaseException:
        for path, content in before.items():
            if content is None:
                path.unlink(missing_ok=True)
            else:
                ledger.replace_whole(path, content)
        raise


def need_in_step(task) -> None:
    """Stop if a task's model files are not the models its ledger names (docs/adr/0005).

    The ledger is the record. The champion's file must hold the history file of the turn
    the ledger names as the champion (the newest `start` or `KEPT` row), and the challenger's
    file that of the turn it names as the challenger (the newest `start`, `KEPT` or `new
    challenger` row). A file edited by hand, or lost, stops the command before it writes
    anything, so no model is ever overwritten without a ledger row.

    A ledger started before the challenger existed, such as the town's, names no challenger
    but its champion: its missing challenger file is made as a copy of the champion, once
    both files have passed. If the ledger names another challenger, a missing file means
    the challenger was lost, and copying the champion would throw away what exploration
    built: that is a mismatch like any other.

    Parameters
    ----------
    task : Task
        The task. With no ledger yet there is nothing to check.

    Raises
    ------
    SystemExit
        On the first mismatch, with one line that names the history file to copy back.
        Nothing is written.
    """
    if not task.ledger.exists():
        return
    rows = ledger.read(task.ledger)
    champion, challenger = ledger.champion(rows)["turn"], ledger.challenger(rows)["turn"]
    need_model(task, task.champion, "champion", champion)
    if not task.challenger.exists() and challenger == champion:
        # the ledger names no challenger but the champion, which has just passed
        ledger.replace_whole(task.challenger, task.champion.read_bytes())
    need_model(task, task.challenger, "challenger", challenger)


def need_model(task, path, role, turn) -> None:
    """Stop if a model file is not the history file of the turn the ledger names for it.

    Parameters
    ----------
    task : Task
        The task.
    path : Path
        The model file: the task's champion or its challenger.
    role : str
        "champion" or "challenger", as the stop's line calls it.
    turn : str
        The turn the ledger names for it.

    Raises
    ------
    SystemExit
        If the file is missing or holds anything else, with one line that gives the cp that
        puts it back; or if the history file itself is missing. Nothing is written.
    """
    kept = task.history / f"turn_{turn}.py"
    if not kept.exists():
        sys.exit(
            f"{task.named}: the ledger names turn {turn} as the {role}, but its history file "
            f"{kept} is missing. Nothing was done."
        )
    if not path.exists() or path.read_bytes() != kept.read_bytes():
        state = "missing" if not path.exists() else "not the model the ledger names"
        sys.exit(
            f"{task.named}: {path.name} is {state}: the ledger names turn {turn} as the {role}."
            f" Nothing was done. To put it back: cp {shlex.quote(str(kept))} {shlex.quote(str(path))}"
        )


def start(task, judge) -> None:
    """Start a task's research from the baseline.

    Save it as turn 0, make the challenger a copy of it, and write its row, the first, to
    both ledgers. The baseline is measured on the practice period only, so its row has no
    validation number. It is measured before the ledger is made, so if it can't be measured,
    no half-made ledger is left behind.

    Parameters
    ----------
    task : Task
        The task. Its champion is the baseline: no idea has been kept yet.
    judge : Callable[..., dict]
        Asked the one question start() puts, the baseline's MAE: judge(), or a test's
        stand-in.
    """
    as_of = read_as_of(task)
    # the baseline is the champion until an idea is kept
    practice = practice_mae(task, task.champion, as_of, judge)
    task.history.mkdir(exist_ok=True)
    baseline = task.champion.read_bytes()
    written = (task.history / "turn_0.py", task.challenger, task.lengths_file)
    written += (task.ledger, task.agent_ledger)
    with put_back(*written):  # cut short, no file is left behind
        ledger.replace_whole(task.history / "turn_0.py", baseline)
        ledger.replace_whole(task.challenger, baseline)  # exploration starts from the baseline
        record_lengths(task)  # the lengths the ledger is started under: fixed until reset()
        log(  # the ledger's first row: a new ledger gets its header line with it
            task,
            0,
            as_of,
            "baseline: average of the last 7 days",
            ledger.START,
            practice=practice,
            event=ledger.START,
        )


def turn(task, t, agent, judge) -> None:
    """One exploration turn: steps 1-4 at the top of this file.

    The agent and the judge are handed over, so a test can hand over stand-ins and a turn
    never starts the real ones by accident.

    Parameters
    ----------
    task : Task
        The task the turn works on.
    t : int
        The turn's number.
    agent : Callable[[Task, Path, str], dict]
        Runs the agent on the workspace under the as-of date and returns Claude Code's
        response: run_agent(), or a test's stand-in.
    judge : Callable[..., dict]
        Answers the one question a turn asks, "practice", as judge() does: judge() itself,
        or a test's stand-in. Whatever is handed over here, brief() still asks judge() for
        the periods.
    """
    # the five files a turn writes, put back as they were if it is cut short (put_back()), so
    # the challenger file and the ledger never disagree
    written = [task.history / f"turn_{t}{suffix}" for suffix in (".py", ".json")]
    written += [task.challenger, task.ledger, task.agent_ledger]
    with put_back(*written):
        turn_steps(task, t, agent, judge)


def turn_steps(task, t, agent, judge) -> None:
    """Take the four steps of one exploration turn, at the top of this file.

    turn() runs them, and puts back what they wrote if they are cut short.

    Parameters
    ----------
    task : Task
        The task the turn works on.
    t : int
        The turn's number.
    agent : Callable[[Task, Path, str], dict]
        Runs the agent on the workspace, as turn() is handed it.
    judge : Callable[..., dict]
        Answers the question "practice", as turn() is handed it.
    """
    as_of = read_as_of(task)  # read once, so the whole turn is measured under one as-of date

    # 1. put the agent's files in a fresh, empty workspace (a new temp folder): the same five
    #    for every task, and nothing else of the task
    challenger = task.challenger
    against = ledger.challenger(ledger.read(task.ledger))["turn"]  # the challenger's turn number
    work = Path(tempfile.mkdtemp(prefix=f"agent-turn{t}-"))
    shutil.copy(AGENT_FOLDER / "practice.py", work / "practice.py")  # the same for every task
    write_settings(task, work)  # the settings practice.py needs, as values
    shutil.copy(challenger, work / "model.py")  # the agent changes the challenger
    write_agent_ledger(task)  # afresh: the copy on disk may be older than the settings
    shutil.copy(task.agent_ledger, work / "ledger.tsv")
    (work / "program.md").write_text(brief(task, as_of))  # the loop's rules and the dates put in

    # 2. the agent changes model.py in the agent sandbox, and finishes with a structured reply
    began = time.time()
    result = agent(task, work, as_of)
    reply = result.get("structured_output")  # missing if the run ended without a valid one
    valid = jsonschema.Draft202012Validator(REPLY_SCHEMA).is_valid(reply)

    # 3. bring back model.py, delete the workspace, and save the turn in the task's state/history/
    candidate = task.history / f"turn_{t}.py"
    if not copy_candidate(work, candidate):  # only model.py comes back
        shutil.copy(challenger, candidate)  # no plain model.py: the same as changing nothing
    shutil.rmtree(work)
    # the whole response, not picked fields: a run that fails has "errors" where "result" would be
    (task.history / f"turn_{t}.json").write_text(
        json.dumps({"seconds": round(time.time() - began), "response": result}, indent=2)
    )

    # the loop measures practice itself, so the ledger never depends on the agent's own numbers
    changed = candidate.read_bytes() != challenger.read_bytes()
    # the loop's practice numbers; None if model.py didn't change or didn't run
    measured, crashed = None, False
    if changed:
        measured = judge(task, "practice", challenger, candidate, "--as-of", as_of)
        if "error" in measured:
            measured, crashed = None, True
    # the row's cells so far. Every verdict's row is an exploration measured against the challenger
    row = {"event": ledger.EXPLORE, "against": against}
    if measured:
        row |= {
            "practice_against": measured["champion_mae"],
            "practice": measured["candidate_mae"],
            "practice_wins": measured["win_pct"],
        }

    # 4. the verdict. None of them is a try, and none changes the champion
    if reply is None or not valid:  # a missing reply is never valid; naming it tells pyright so
        # the practice numbers, if any, are still logged
        log(task, t, as_of, "-", ledger.INVALID_REPLY, **row)
        return
    idea = reply["idea"]
    row["lesson"] = reply["lesson"]
    row["reply_check"] = check_reply(reply["practice"], measured)
    if not changed:
        log(task, t, as_of, idea, ledger.NO_CHANGE, **row)
        return
    if crashed:
        # only the word: a model's error text could carry anything
        log(task, t, as_of, idea, ledger.CRASHED, **row)
        return
    assert measured is not None  # the model changed and ran, so the loop measured it
    # the loop goes by its own practice numbers, so a wrong number in the reply can't make a challenger
    if measured["win_pct"] < task.settings["challenge_pct"]:
        log(task, t, as_of, idea, ledger.DROPPED, **row)
        return
    ledger.replace_whole(challenger, candidate.read_bytes())  # swapped in whole
    log(task, t, as_of, idea, ledger.NEW_CHALLENGER, **row)


def explore(task, turns, agent, judge) -> None:
    """Play exploration turns, carrying on from the task's ledger and its challenger.

    With no ledger yet, the research starts from the baseline first (start()). A ledger from
    before the challenger existed gets its challenger file from the champion. Before any
    turn, both model files must be the models the ledger names (need_in_step()). The next
    turn is numbered one more than the ledger's highest.

    Parameters
    ----------
    task : Task
        The task.
    turns : int
        How many turns to play.
    agent : Callable[[Task, Path, str], dict]
        Runs the agent on a turn's workspace: run_agent(), or a test's stand-in.
    judge : Callable[..., dict]
        Asked every question exploring puts, the baseline's MAE and each candidate's
        practice numbers: judge(), or a test's stand-in.

    Raises
    ------
    SystemExit
        If a model file is not the model the ledger names, with one line that names the
        history file to copy back. No turn is played and nothing is written.
    """
    if not task.ledger.exists():
        start(task, judge)
    need_in_step(task)
    last = ledger.last_turn(ledger.read(task.ledger))
    for t in range(last + 1, last + 1 + turns):
        turn(task, t, agent, judge)


def confirm(task, judge) -> None:
    """Have the judge compare a task's challenger with its champion on the validation period.

    No agent is started. If the challenger is kept, it becomes the champion; the challenger
    stays as it is either way (docs/adr/0005). The steps, in order:
      1. refuse, writing nothing: no ledger; a model file that is not the model the ledger
         names (need_in_step()); a challenger whose contents are the champion's; or a
         challenger and champion with these contents already started under this as-of date
         (need_new_pair()), even if that confirmation crashed or was cut short
      2. ask the judge whether the setup is ready: Docker running and the model sandbox's
         image present. It scores nothing. If not, stop, writing nothing
      3. write the `started` row, on disk before the judge is asked: the confirmation's one
         try, so a crash or Ctrl-C after it never gives a free one
      4. the judge compares the two on the validation period, as number "the try count, this
         `started` row included"
      5. write the outcome row (KEPT, thrown away or crashed), and on KEPT copy the challenger
         over the champion
      6. print the MAE change, its margin of error, the confidence level and the verdict

    A confirmation cut short puts back the files it wrote, but never takes the `started` row
    back.

    Parameters
    ----------
    task : Task
        The task.
    judge : Callable[..., dict]
        Asked the two questions confirm() puts, "ready" and "compare": judge(), or a test's
        stand-in.

    Raises
    ------
    SystemExit
        On a refusal, or a setup that is not ready, with one line. Nothing is written.
    """
    need_confirmable(task)  # 1
    need_ready(task, judge)  # 2
    rows, as_of = ledger.read(task.ledger), read_as_of(task)
    champion, challenger = ledger.champion(rows)["turn"], ledger.challenger(rows)["turn"]

    # 3. the started row, the try: never put back from here on
    number = ledger.next_confirmation(rows)
    cells = {"event": ledger.CONFIRM, "against": champion, "confirmation": number}
    idea = f"confirmation {number}: the challenger (turn {challenger}) against the champion (turn {champion})"
    ledger.add(task.ledger, challenger, as_of, idea, ledger.STARTED, **cells)
    with put_back(task.agent_ledger):  # the agent's copy is whole, with the row or without it
        write_agent_ledger(task)
    validation_months = task.settings["validation_months"]
    count = ledger.try_count(ledger.read(task.ledger), as_of, validation_months)
    print(f"{idea}, under the as-of date {as_of}: started. Try count {count:.2f}", flush=True)

    # 4. the judge compares the two history files: the record, which nothing changes
    judged = judge(
        task,
        "compare",
        task.history / f"turn_{champion}.py",
        task.history / f"turn_{challenger}.py",
        count,
        "--as-of",
        as_of,
    )

    # 5. the outcome row. Cut short, the files are put back as they were after the started row
    with put_back(task.champion, task.ledger, task.agent_ledger):
        if "error" in judged:
            ledger.add(task.ledger, challenger, as_of, idea, ledger.CRASHED, **cells)
            write_agent_ledger(task)
            print(f"The judge could not compare the two: {judged['error']}: crashed", flush=True)
            return
        verdict = ledger.KEPT if judged["keep"] else ledger.THROWN_AWAY
        if judged["keep"]:
            ledger.replace_whole(task.champion, task.challenger.read_bytes())
        ledger.add(
            task.ledger,
            challenger,
            as_of,
            idea,
            verdict,
            val_mae=judged["candidate_mae"],
            win_pct=judged["win_pct"],
            bar_pct=judged["bar_pct"],
            margin=judged["margin"],
            **cells,
        )
        write_agent_ledger(task)

    # 6. how close it came: kept exactly when the MAE change plus its margin is below zero
    print(
        f"MAE change {judged['mae_change']:+.3f} ± {judged['margin']:.3f} {task.settings['unit']}"
        f" at a {judged['bar_pct']}% confidence level: {verdict}",
        flush=True,
    )


def need_confirmable(task) -> None:
    """Stop if a task has nothing to confirm: step 1 of confirm(). It asks the judge nothing.

    Parameters
    ----------
    task : Task
        The task.

    Raises
    ------
    SystemExit
        With one line, writing nothing, if there is no ledger, a model file is not the model
        the ledger names (need_in_step()), the challenger's contents are the champion's, or
        this pair was already started under the as-of date (need_new_pair()).
    """
    if not task.ledger.exists():
        sys.exit(
            f"{task.named}: there is no ledger, so there is nothing to confirm. Nothing was done."
            f" To build a challenger first: uv run loop.py explore 5 --task {task.named}"
        )
    rows = ledger.read(task.ledger)
    champion = ledger.champion(rows)["turn"]
    # the line issue #62 gives, word for word
    nothing = f"The challenger is the champion (turn {champion}): nothing to confirm."
    if ledger.challenger(rows)["turn"] == champion and not task.challenger.exists():
        # a ledger that names no challenger but the champion, as the town's: need_in_step()
        # would make challenger.py from the champion, a write. Check the champion alone
        need_model(task, task.champion, "champion", champion)
        sys.exit(nothing)
    need_in_step(
        task
    )  # both files exist here, or the ledger names another challenger: it writes nothing
    if task.challenger.read_bytes() == task.champion.read_bytes():
        sys.exit(nothing)
    need_new_pair(task, rows, read_as_of(task))


def need_ready(task, judge) -> None:
    """Stop if the judge says a comparison could not run now: step 2 of confirm().

    Parameters
    ----------
    task : Task
        The task.
    judge : Callable[..., dict]
        Asked "ready", which scores nothing: judge(), or a test's stand-in.

    Raises
    ------
    SystemExit
        With one line, writing nothing, if Docker is not running, the model sandbox's image
        is missing, or the judge can't work out the periods of the as-of date.
    """
    ready = judge(task, "ready", "--as-of", read_as_of(task))
    if not ready.get("ready"):
        sys.exit(
            f"{task.named}: the setup is not ready: {ready.get('why') or ready.get('error')}."
            " Nothing was done, and no try was spent."
        )


def need_new_pair(task, rows, as_of) -> None:
    """Stop if this challenger was already confirmed against this champion under this as-of date.

    The same validation months never judge the same pair twice. A pair is the two models'
    contents, not their turn numbers: a challenger rebuilt as an earlier one is the same
    pair. A confirmation that crashed or was cut short counts: its `started` row is there.

    Parameters
    ----------
    task : Task
        The task. Both model files are the models its ledger names.
    rows : list[dict[str, str]]
        Its full ledger's rows.
    as_of : str
        Its as-of date, written as year-month.

    Raises
    ------
    SystemExit
        If such a `started` row exists, or a history file a `started` row names is missing
        so the pair can't be told, with one line. Nothing is written.
    """
    pair = (task.challenger.read_bytes(), task.champion.read_bytes())
    for row in ledger.started(rows, as_of):
        files = [task.history / f"turn_{row[column]}.py" for column in ("turn", "against")]
        for file in files:
            if not file.exists():
                sys.exit(
                    f"{task.named}: confirmation {row['confirmation']} names {file}, which is"
                    " missing. Nothing was done."
                )
        if tuple(file.read_bytes() for file in files) == pair:
            sys.exit(
                f"{task.named}: this challenger was already confirmed against this champion under"
                f" the as-of date {as_of} (confirmation {row['confirmation']}). Nothing was done."
                " To confirm again, explore for a new challenger or advance the as-of date."
            )


def advance(task, judge, to=None) -> None:
    """Move a task's as-of date forward: to a month chosen, or to the newest month in its data store.

    The months up to the new date become part of the research. Run it by hand, between
    batches. Months the store holds beyond the as-of date are months the research has not
    spent yet: choosing a month short of the newest spends only some of them, and leaves the
    rest for later advances.

    The four periods move with the as-of date, by whole months: one or many, depending on
    the month moved to. The challenger is measured on the new practice period only, and one
    `advanced` row in the ledgers records its MAE: the number the agent's next candidate
    has to beat. That row is not a try, and has no validation number: only judging an idea
    may score the validation period (docs/adr/0005). No model changes, no old row is
    measured again, and nothing is scored on the holdout period. The tries from before the
    advance now count for less (try_count() in ledger.py).

    The challenger is measured first, under the new date, while as_of.txt still holds the old
    one: the judge is told the date, so nothing has to be written to ask. Only then are the
    three files written: as_of.txt and the two ledgers.

    Parameters
    ----------
    task : Task
        The task. No other task's as-of date or ledgers change.
    judge : Callable[..., dict]
        Asked every question advance() puts, the periods and the challenger's MAE: judge(),
        or a test's stand-in. A start() it needs first is handed it too.
    to : str | None
        The month to move to, written year-month. It must be in the store and later than
        the as-of date. None moves to the store's newest month.

    Raises
    ------
    SystemExit
        If the store has no month later than the as-of date, the month chosen is not in the
        store or not later than the as-of date, a model file is not the model the ledger
        names (need_in_step()), or the challenger can't be measured. A month
        refused writes nothing, not even a ledger's first row. An advance happens whole or
        not at all, however it is cut short (the judge's error, a timeout, Ctrl-C). While
        the challenger is measured nothing has been written. While the three files are
        written, about a second, they are put back first.
    """
    old, months = read_as_of(task), store.months(task.store)
    new = months[-1] if to is None else to
    if to is None and new <= old:
        sys.exit(
            f"Nothing to advance to: the as-of date is {old}, and the data store's newest month is {new}."
        )
    if new not in months:
        sys.exit(f"Can't advance to {new}: the data store holds {months[0]} to {months[-1]}.")
    if new <= old:
        sys.exit(
            f"Can't advance to {new}: the as-of date is {old}, and an advance only moves forward."
        )
    if not task.ledger.exists():
        # as `explore` does: the baseline's row records the as-of date the research started under
        start(task, judge)
    need_in_step(task)  # and a ledger from before the challenger gets its file
    try:
        # the measuring writes nothing, so cut short here, there is nothing to put back
        found = periods(task, new, judge)
        practice = practice_mae(task, task.challenger, new, judge)
        print(
            f"as-of date {old} -> {new}: "
            + ", ".join(
                f"{period} {found[period][0]} to {found[period][-1]}"
                for period in ("training", "practice", "val", "holdout")
            )
        )
        challenger = ledger.challenger(ledger.read(task.ledger))
        # the three files an advance writes, put back as they were if it is cut short
        with put_back(task.as_of_file, task.ledger, task.agent_ledger):
            ledger.replace_whole(task.as_of_file, new + "\n")
            log(
                task,
                "-",
                new,
                f"as-of date advanced from {old} to {new}: the challenger (turn {challenger['turn']}) measured again",
                ledger.ADVANCED,
                practice=practice,
                event=ledger.ADVANCE,
            )
    except BaseException:  # the challenger can't be measured, a timeout or Ctrl-C
        print(f"Not advanced: the as-of date is still {old}.", file=sys.stderr)
        raise


def holdout(task, judge) -> None:
    """Score a task's baseline and every kept model on the holdout period.

    The holdout period is the newest months, which no decision about any idea has used. Only
    the holdout period is scored: only judging an idea may score the validation period
    (docs/adr/0005).

    Parameters
    ----------
    task : Task
        The task.
    judge : Callable[..., dict]
        Asked every question holdout() puts, the periods and each model's MAE: judge(), or a
        test's stand-in.

    Raises
    ------
    SystemExit
        If a model file is not the model the ledger names (need_in_step()). Nothing is
        scored.
    """
    need_in_step(task)
    as_of = read_as_of(task)
    found = periods(task, as_of, judge)
    print(f"as-of date {as_of}: holdout is {found['holdout'][0]} to {found['holdout'][-1]}")
    print(f"{'model, MAE in ' + task.settings['unit']:<58}{'holdout':>9}")
    for r in ledger.champions(ledger.read(task.ledger)):
        model = task.history / f"turn_{r['turn']}.py"
        holdout_mae = judge(task, "score", "holdout", model, "--as-of", as_of)["mae"]
        print(f"{'turn ' + r['turn'] + ': ' + r['idea']:<58.58}{holdout_mae:>9.2f}")


def reset(task) -> None:
    """Take a task back to the baseline, and to the as-of date its research started under.

    That as-of date is the one in the ledger's `start` row. The ledgers, the record of the
    period lengths they were started under and the task's state/history/ are cleared, so the
    next start may use other lengths. The data store is left alone, so months that have
    arrived stay.

    It is never refused because a model file is not the model the ledger names
    (need_in_step()): it puts the baseline into both files whatever they hold. A reset cut
    short puts back every file it wrote. The history is moved aside in one step (a rename)
    with the other writes, and deleted only once the reset is done: so a reset cut short
    never leaves the history beside no ledger, where the next start would reuse its turn
    numbers. Cut short while the moved history is deleted, the reset is already whole, and
    at worst a hidden state/.history-removed-* folder is left to delete by hand. If the
    history can't be moved back after a reset cut short, it stays in that folder, never
    deleted.

    Parameters
    ----------
    task : Task
        The task. Its champion and its challenger both become the baseline again, from its
        history's turn 0.
    """
    started_under = ledger.start_as_of(ledger.read(task.ledger))
    baseline = (task.history / "turn_0.py").read_bytes()
    written = (task.as_of_file, task.champion, task.challenger)
    written += (task.ledger, task.agent_ledger, task.lengths_file)
    # an empty folder beside the history, which it is moved into
    aside = Path(tempfile.mkdtemp(dir=task.state, prefix=".history-removed-")) / "history"
    try:
        with put_back(*written):
            ledger.replace_whole(task.as_of_file, started_under + "\n")
            ledger.replace_whole(task.champion, baseline)
            ledger.replace_whole(task.challenger, baseline)
            for path in (task.ledger, task.agent_ledger, task.lengths_file):
                path.unlink(missing_ok=True)
            task.history.rename(aside)
    except BaseException:  # cut short: put_back() put the files back
        if aside.exists():
            # the history comes back too. If that fails, it stays in the hidden folder
            aside.rename(task.history)
        aside.parent.rmdir()  # empty again
        raise
    shutil.rmtree(aside.parent)  # the reset is done: delete the history it moved aside


def arguments() -> argparse.Namespace:
    """Read the command line: one of the six commands at the top of this file.

    Returns
    -------
    argparse.Namespace
        "command"; "turns" for explore; "to" for advance: None if it was left out; and "task"
        for every command but build: None if it was left out, which Task() stops on with one
        line.
    """
    parser = argparse.ArgumentParser(description="The research loop, for one task.")
    commands = parser.add_subparsers(dest="command", required=True)
    # every command but build works on one task
    tasked = argparse.ArgumentParser(add_help=False)
    tasked.add_argument("--task", metavar="TASK", help="the task's folder, for example tasks/town")
    explore_parser = commands.add_parser(
        "explore", parents=[tasked], help="play more exploration turns"
    )
    explore_parser.add_argument(
        "turns", type=int, nargs="?", default=5, help="how many (default 5)"
    )
    advance_parser = commands.add_parser(
        "advance", parents=[tasked], help="move the as-of date forward, to the store's newest month"
    )
    advance_parser.add_argument(
        "--to",
        metavar="MONTH",
        help="move to this month instead, written year-month: one the store holds, later than the as-of date",
    )
    for name, does in [
        ("confirm", "judge the challenger against the champion on the validation period: one try"),
        ("holdout", "score the holdout period"),
        ("reset", "go back to the baseline"),
    ]:
        commands.add_parser(name, parents=[tasked], help=does)
    commands.add_parser("build", help="build the Docker images")
    return parser.parse_args()


if __name__ == "__main__":
    asked = arguments()
    if asked.command == "build":  # the one command that works on no task
        build()
        sys.exit()
    task = Task(asked.task)
    # reset puts the baseline into both files, and may change the lengths. confirm checks in
    # an order of its own, below, so that a refusal writes nothing at all
    if asked.command not in ("reset", "confirm"):
        # first, so a refused command writes nothing: need_same_lengths() may record the
        # lengths of an older ledger. explore(), advance() and holdout() check again themselves
        need_in_step(task)
        need_same_lengths(task)
    if asked.command == "explore":
        store.need(task.store, task.settings["target"])
        need_login_token()
        build()
        start_proxy()
        explore(task, asked.turns, run_agent, judge)
    elif asked.command == "confirm":
        store.need(task.store, task.settings["target"])
        # refused, or Docker stopped, it says so in one line, writing nothing and building nothing
        need_confirmable(task)
        need_ready(task, judge)
        need_same_lengths(task)  # last: on an older ledger it records the lengths, a write
        build(["model-sandbox"])  # the one image a comparison runs in, as the files describe it
        confirm(task, judge)  # which checks both again, then writes its started row
    elif asked.command == "advance":
        store.need(task.store, task.settings["target"])
        build()
        advance(task, judge, asked.to)
    elif asked.command == "holdout":
        store.need(task.store, task.settings["target"])
        build()
        holdout(task, judge)
    elif asked.command == "reset":
        reset(task)
