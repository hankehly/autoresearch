"""The research loop, for one task: a folder such as tasks/town (docs/adr/0004).

Each turn:
  1. put the agent's files in a fresh, empty workspace: practice.py from agent/ with the
     settings it needs, and the task's own champion, ledger and brief, the brief with the
     loop's rules and the dates put in
  2. a fresh Claude Code session reads program.md + ledger.tsv and changes model.py. It works
     in the agent sandbox: a container that sees only that workspace and the months of the
     data store up to the end of the practice period, and reaches only Claude's API.
     It finishes with a structured reply: its idea, a lesson, its practice numbers, submit or not
  3. only model.py comes back, and the loop measures it against the champion on the practice
     period itself (the judge does the measuring, in the model sandbox)
  4. if the agent submitted it and its win share on the practice period reached SUBMIT_PCT,
     the judge compares it with the champion on the validation period, at a confidence
     level that rises with the try count, a multiple-testing correction (see try_count() in
     ledger.py, and judge.py)
  5. keep it (new champion) or throw it away, and write the verdict into both ledgers
     (ledger.py knows their formats and what each verdict means). One more line is printed
     for a judged idea, "MAE change -0.068 ± 0.141 MWh at a 99.69% confidence level:
     thrown away": the MAE change (the idea's MAE minus the champion's, below zero when the
     idea is better), and its margin of error, which is how much of it could be chance at
     that confidence level

    uv run loop.py run 5 --task tasks/town     # five more turns (continues from the ledger)
    uv run loop.py advance --task tasks/town   # by hand, between batches: move the as-of date to the store's newest month
    uv run loop.py advance --to MONTH --task tasks/town   # or to a month the store holds, short of the newest
    uv run loop.py holdout --task tasks/town   # score the holdout period once, at the end
    uv run loop.py reset --task tasks/town     # back to the baseline, and to the as-of date the research started under
    uv run loop.py build                       # build the Docker images (run, advance and holdout do this first anyway)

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
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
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
        The current best model. An idea that is kept is copied over it.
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
            "description": "What practice.py printed for champion.py vs model.py, or null if you couldn't run it",
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "champion_mae": {"type": "number", "exclusiveMinimum": 0},
                        "model_mae": {"type": "number", "exclusiveMinimum": 0},
                        "wins_pct": {"type": "number", "minimum": 0, "maximum": 100},
                    },
                    "required": ["champion_mae", "model_mae", "wins_pct"],
                    "additionalProperties": False,
                },
                {"type": "null"},
            ],
        },
        "submit": {
            "type": "boolean",
            "description": "true asks for model.py to be judged; false logs it as dropped on practice",
        },
    },
    "required": ["idea", "lesson", "practice", "submit"],
    "additionalProperties": False,
}

# An idea goes to the judge only if its win share (in %) over the practice bootstrap
# resamples reaches this, by the loop's own measurement. The agent is told the same: the loop
# writes the number on top of the agent's ledger, and step 4 of the brief points there.
# A win share of 90% means the MAE change is below zero by about 0.8 times its margin of
# error at a 95% confidence level, whatever the units. That margin is 1.645 standard
# deviations of a measured MAE change: in the town, where it is about 0.08 MWh, the MAE
# change is about -0.064 MWh. So the same setting fits
# a noisier or a quieter problem without retuning.
SUBMIT_PCT = 90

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

    start(), turn(), advance() and holdout() each read it once and hand it to every function
    they call, so all of a turn is measured under one as-of date.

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
        abs(reported["champion_mae"] - measured["champion_mae"]),  # in the task's unit
        abs(reported["model_mae"] - measured["candidate_mae"]),
    )
    wins_gap = abs(reported["wins_pct"] - measured["win_pct"])  # in points
    # rounded, so floating-point error can't push a gap of exactly 0.001 over the line
    if round(max(gaps), 6) > 0.001 or round(wins_gap, 6) > 0.1:
        return "practice mismatch"
    return "ok"


def copy_submission(work, candidate) -> bool:
    """Bring back the agent's model.py, but only if it's a plain file.

    A shortcut (symlink) would be followed here on your Mac, so it could point at any file.
    """
    submitted = work / "model.py"
    if submitted.is_symlink() or not submitted.is_file():
        return False
    shutil.copy(submitted, candidate)
    return True


def try_count(task, as_of) -> float:
    """Work out a task's try count under an as-of date. The bar rises with this number.

    The ledger does the counting (try_count() in ledger.py: a try counts for less as the
    months it was judged on leave the validation period). The task's settings supply the one
    other value it needs: the validation period's length.

    Parameters
    ----------
    task : Task
        The task.
    as_of : str
        The as-of date, written as year-month.

    Returns
    -------
    float
        The try count. The next idea is judged as number try count + 1.
    """
    validation_months = task.settings["validation_months"]
    return ledger.try_count(ledger.read(task.ledger), as_of, validation_months)


def log(task, turn, as_of, idea, verdict, judge=judge, **cells) -> None:
    """Add a row to a task's full ledger and print it, then rewrite the agent's copy.

    cells are the row's other columns by name; those left out show as "-". Every row records
    the as-of date it was measured under, as_of. The agent's copy is rewritten after every
    row, so the champion, the try count and the bar on top of it are always the newest.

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
    judge : Callable[..., dict]
        Who is asked for the next idea's confidence level: judge() unless a command hands
        over the judge it was handed.
    **cells
        The row's other columns, by name.
    """
    row = ledger.add(task.ledger, turn, as_of, idea, verdict, **cells)
    unit = task.settings["unit"]
    print(
        f"turn {turn}: {row['idea']} | practice MAE {row['practice_against']} -> {row['practice']} {unit},"
        f" win share {row['practice_wins']}% | validation MAE {row['val_mae']} {unit},"
        f" win share {row['win_pct']}% (confidence level {row['bar_pct']}%) | {verdict}",
        flush=True,
    )
    count = try_count(task, as_of)
    # the next idea is judged as number try count + 1
    bar_pct = judge(task, "bar", count + 1)["bar_pct"]
    task.agent_ledger.write_text(
        ledger.agent_copy(ledger.read(task.ledger), count, bar_pct, SUBMIT_PCT, unit)
    )


def champion_practice_mae(task, as_of, judge) -> float:
    """Measure a task's champion, its agent/model.py, on the practice period.

    Only judging an idea may score the validation period (docs/adr/0005), so this never
    does. It writes nothing, so advance() can measure under a date it has not moved to yet.

    Parameters
    ----------
    task : Task
        The task.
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
    score = judge(task, "score", "practice", task.champion, "--as-of", as_of)
    if "error" in score:
        sys.exit(f"The champion could not be measured: {score['error']}")
    return score["mae"]


def start(task, judge) -> None:
    """Start a task's research from the baseline.

    Save it as turn 0 and write its row, the first, to both ledgers. The baseline is measured
    on the practice period only, so its row has no validation number. It is measured before
    the ledger is made, so if it can't be measured, no half-made ledger is left behind.

    Parameters
    ----------
    task : Task
        The task. Its champion is the baseline: no idea has been kept yet.
    judge : Callable[..., dict]
        Asked every question start() puts, the baseline's MAE and the next idea's confidence
        level: judge(), or a test's stand-in.
    """
    as_of = read_as_of(task)
    # the baseline is the champion until an idea is kept
    practice = champion_practice_mae(task, as_of, judge)
    task.history.mkdir(exist_ok=True)
    shutil.copy(task.champion, task.history / "turn_0.py")
    record_lengths(task)  # the lengths the ledger is started under: fixed until reset()
    log(  # the ledger's first row: a new ledger gets its header line with it
        task,
        0,
        as_of,
        "baseline: average of the last 7 days",
        ledger.START,
        judge,
        practice=practice,
        event=ledger.START,
    )


def turn(task, t, agent, judge) -> None:
    """One turn of the loop: steps 1-5 at the top of this file.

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
        Answers the two questions a turn asks, "practice" and "compare", as judge() does:
        judge() itself, or a test's stand-in. Whatever is handed over here, brief() and
        log() still ask judge() for the periods and the next bar.
    """
    as_of = read_as_of(task)  # read once, so the whole turn is measured under one as-of date

    # 1. put the agent's files in a fresh, empty workspace (a new temp folder): the same five
    #    for every task, and nothing else of the task
    champion = task.champion
    against = ledger.champion(ledger.read(task.ledger))["turn"]  # the champion's turn number
    work = Path(tempfile.mkdtemp(prefix=f"agent-turn{t}-"))
    shutil.copy(AGENT_FOLDER / "practice.py", work / "practice.py")  # the same for every task
    write_settings(task, work)  # the settings practice.py needs, as values
    shutil.copy(champion, work / "model.py")
    shutil.copy(task.agent_ledger, work / "ledger.tsv")
    (work / "program.md").write_text(brief(task, as_of))  # the loop's rules and the dates put in

    # 2. the agent changes model.py in the agent sandbox, and finishes with a structured reply
    began = time.time()
    result = agent(task, work, as_of)
    reply = result.get("structured_output")  # missing if the run ended without a valid one
    valid = jsonschema.Draft202012Validator(REPLY_SCHEMA).is_valid(reply)

    # 3. bring back model.py, delete the workspace, and save the turn in the task's state/history/
    candidate = task.history / f"turn_{t}.py"
    if not copy_submission(work, candidate):  # only model.py comes back
        shutil.copy(champion, candidate)  # no plain model.py: the same as changing nothing
    shutil.rmtree(work)
    # the whole response, not picked fields: a run that fails has "errors" where "result" would be
    (task.history / f"turn_{t}.json").write_text(
        json.dumps({"seconds": round(time.time() - began), "response": result}, indent=2)
    )

    # the loop measures practice itself, so the ledger never depends on the agent's own numbers
    changed = candidate.read_bytes() != champion.read_bytes()
    # the loop's practice numbers; None if model.py didn't change or didn't run
    measured, crashed = None, False
    if changed:
        measured = judge(task, "practice", champion, candidate, "--as-of", as_of)
        if "error" in measured:
            measured, crashed = None, True
    # the row's cells so far. Every verdict's row is an exploration measured against the champion
    row = {"event": ledger.EXPLORE, "against": against}
    if measured:
        row |= {
            "practice_against": measured["champion_mae"],
            "practice": measured["candidate_mae"],
            "practice_wins": measured["win_pct"],
        }

    # the verdicts that never reach the judge. None of them counts as a try, so the bar stays put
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
    # the loop goes by its own practice numbers, so a wrong number in the reply can't get an idea judged
    if not reply["submit"] or measured["win_pct"] < SUBMIT_PCT:
        log(task, t, as_of, idea, ledger.DROPPED, **row)
        return

    # 4. the judge compares it with the champion on the validation period; the bar rises with the try count
    # the idea is judged as number try count + 1
    number = try_count(task, as_of) + 1
    judged = judge(task, "compare", champion, candidate, number, "--as-of", as_of)

    # 5. keep it (new champion) or throw it away, and write the verdict into both ledgers
    if "error" in judged:
        log(task, t, as_of, idea, ledger.CRASHED, **row)
        return
    if judged["keep"]:
        shutil.copy(candidate, champion)
    verdict = ledger.KEPT if judged["keep"] else ledger.THROWN_AWAY
    log(
        task,
        t,
        as_of,
        idea,
        verdict,
        val_mae=judged["candidate_mae"],
        win_pct=judged["win_pct"],
        bar_pct=judged["bar_pct"],
        margin=judged["margin"],  # to the full ledger only, like the three above it
        **row,
    )
    # How close the idea came: it is kept exactly when its MAE change plus its margin of
    # error is below zero. The margin is how much of the change could be chance at this
    # confidence level (margin_of_error() in judge.py). If good ideas keep losing to their margins, the
    # validation period is too short.
    print(
        f"MAE change {judged['mae_change']:+.3f} ± {judged['margin']:.3f} {task.settings['unit']}"
        f" at a {judged['bar_pct']}% confidence level: {verdict}",
        flush=True,
    )


def advance(task, judge, to=None) -> None:
    """Move a task's as-of date forward: to a month chosen, or to the newest month in its data store.

    The months up to the new date become part of the research. Run it by hand, between
    batches. Months the store holds beyond the as-of date are months the research has not
    spent yet: choosing a month short of the newest spends only some of them, and leaves the
    rest for later advances.

    The four periods move with the as-of date, by whole months: one or many, depending on
    the month moved to. The champion is measured on the new practice period only, and one
    `advanced` row in the ledgers records its MAE. That row is not a try, and has no
    validation number: only judging an idea may score the validation period
    (docs/adr/0005). No model changes, no old row is measured again, and nothing is scored
    on the holdout period. The tries from before the advance now count for less
    (try_count()), so the bar on top of the agent's ledger eases a little.

    The champion is measured first, under the new date, while as_of.txt still holds the old
    one: the judge is told the date, so nothing has to be written to ask. Only then are the
    three files written: as_of.txt and the two ledgers.

    Parameters
    ----------
    task : Task
        The task. No other task's as-of date or ledgers change.
    judge : Callable[..., dict]
        Asked every question advance() puts, the periods, the champion's MAE and the next
        idea's confidence level: judge(), or a test's stand-in. A start() it needs first is handed it too.
    to : str | None
        The month to move to, written year-month. It must be in the store and later than
        the as-of date. None moves to the store's newest month.

    Raises
    ------
    SystemExit
        If the store has no month later than the as-of date, the month chosen is not in the
        store or not later than the as-of date, or the champion can't be measured. A month
        refused writes nothing, not even a ledger's first row. An advance happens whole or
        not at all, however it is cut short (the judge's error, a timeout, Ctrl-C). While
        the champion is measured nothing has been written. While the three files are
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
        # as `run` does: the baseline's row records the as-of date the research started under
        start(task, judge)
    # the three files an advance writes, as they were. Empty until just before the first write
    before = {}
    try:
        found = periods(task, new, judge)  # the measuring writes nothing,
        practice = champion_practice_mae(task, new, judge)  # so cut short here, nothing to put back
        print(
            f"as-of date {old} -> {new}: "
            + ", ".join(
                f"{period} {found[period][0]} to {found[period][-1]}"
                for period in ("training", "practice", "val", "holdout")
            )
        )
        champion = ledger.champion(ledger.read(task.ledger))
        written = (task.as_of_file, task.ledger, task.agent_ledger)
        before = {path: path.read_bytes() for path in written}
        task.as_of_file.write_text(new + "\n")
        log(
            task,
            "-",
            new,
            f"as-of date advanced from {old} to {new}: the champion (turn {champion['turn']}) measured again",
            ledger.ADVANCED,
            judge,
            practice=practice,
            event=ledger.ADVANCE,
        )
    except BaseException:  # the champion can't be measured, a timeout or Ctrl-C
        # put the three files back as they were. Cut short while measuring, there are none to put back
        for path, content in before.items():
            path.write_bytes(content)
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
    """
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

    Parameters
    ----------
    task : Task
        The task. Its champion becomes the baseline again, from its history's turn 0.
    """
    task.as_of_file.write_text(ledger.start_as_of(ledger.read(task.ledger)) + "\n")
    shutil.copy(task.history / "turn_0.py", task.champion)
    shutil.rmtree(task.history)
    task.ledger.unlink()
    task.agent_ledger.unlink()
    task.lengths_file.unlink(missing_ok=True)


def arguments() -> argparse.Namespace:
    """Read the command line: one of the five commands at the top of this file.

    Returns
    -------
    argparse.Namespace
        "command"; "turns" for run; "to" for advance: None if it was left out; and "task"
        for every command but build: None if it was left out, which Task() stops on with one
        line.
    """
    parser = argparse.ArgumentParser(description="The research loop, for one task.")
    commands = parser.add_subparsers(dest="command", required=True)
    # every command but build works on one task
    tasked = argparse.ArgumentParser(add_help=False)
    tasked.add_argument("--task", metavar="TASK", help="the task's folder, for example tasks/town")
    run = commands.add_parser("run", parents=[tasked], help="play more turns")
    run.add_argument("turns", type=int, nargs="?", default=5, help="how many (default 5)")
    advance_parser = commands.add_parser(
        "advance", parents=[tasked], help="move the as-of date forward, to the store's newest month"
    )
    advance_parser.add_argument(
        "--to",
        metavar="MONTH",
        help="move to this month instead, written year-month: one the store holds, later than the as-of date",
    )
    for name, does in [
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
    if asked.command != "reset":  # reset is the way to change the lengths
        need_same_lengths(task)
    if asked.command == "run":
        store.need(task.store, task.settings["target"])
        need_login_token()
        build()
        start_proxy()
        if not task.ledger.exists():
            start(task, judge)
        last = ledger.last_turn(ledger.read(task.ledger))
        for t in range(last + 1, last + 1 + asked.turns):
            turn(task, t, run_agent, judge)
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
