"""Proves that the isolation holds. Run it from the repo root:

    uv run pytest tests/test_sandboxes.py

The model sandbox: honest models must score exactly what the old judge gave them, and
models that try to cheat must crash instead of scoring. It starts with the months before
the scored period and no others, and a model's writes to its history don't last.
The agent sandbox: its only way out is the proxy, which lets through Claude's API alone.
It has the months up to the end of the practice period, read-only, and none after.
Only a plain model.py comes back from it, and a run without a login token stops at once.
The tests tell the judge and the loop the as-of date themselves, 2025-12, so the months and
scores expected here stay right after the real one has advanced.
About 30 seconds.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import judge
import loop
import settings
import store

ROOT = Path(__file__).resolve().parent.parent

# every test here needs the town's data in the store (conftest.py)
pytestmark = pytest.mark.usefixtures("filled_store")


def write_model(folder, code) -> Path:
    """Save a test model as <folder>/model.py and return its path."""
    path = folder / "model.py"
    path.write_text(code)
    return path


def months_of(task, period) -> list[str]:
    """List the months of one period of a task under the as-of date 2025-12.

    Parameters
    ----------
    task : loop.Task
        The task.
    period : str
        "practice", "val" or "holdout".

    Returns
    -------
    list[str]
        Its months, oldest first: what the judge's scoring functions are handed.
    """
    stored = store.months(task.store)
    return judge.periods("2025-12", stored, **settings.lengths(task.settings))[period]


# --- The model sandbox: honest models score exactly as before ----------------------
# The scores are what the old judge gave these models, before the sandboxes existed.

SEVEN_DAY_AVERAGE_THAT_PRINTS = """
def fit(history) -> None:
    print("fitting")  # a print must never be mistaken for the model's reply
    return None


def predict(state, history, today) -> float:
    return history["load"].tail(7).mean()
"""

# A package's compiled code prints to descriptor 1, past sys.stdout.
SEVEN_DAY_AVERAGE_THAT_PRINTS_AS_COMPILED_CODE_DOES = SEVEN_DAY_AVERAGE_THAT_PRINTS.replace(
    'print("fitting")', 'import os; os.write(1, b"fitting\\n")'
)

MONTH_AVERAGE_LEARNED_IN_FIT = """
def fit(history) -> float:
    return history["load"].tail(28).mean()


def predict(state, history, today) -> float:
    return state
"""

ANSWER_KEY = (ROOT / "tasks/town/scripts/answer_key.py").read_text()

# The runner hands model.py its history without copying it, so a write must stay in the table
# it was made to. If one reached the next call, these guesses would be 0 and not the 7-day average.
SEVEN_DAY_AVERAGE_THAT_WRITES_TO_ITS_HISTORY = """
def fit(history) -> None:
    history["dow"] = history["date"].dt.dayofweek  # a new column
    history.loc[:, "load"] = 0.0                    # and new values over the old ones
    return None


def predict(state, history, today) -> float:
    assert "dow" not in history.columns, "a column added in an earlier call is still there"
    guess = history["load"].tail(7).mean()
    history["dow"] = history["date"].dt.dayofweek
    history.loc[:, "load"] = 0.0
    return guess
"""


@pytest.mark.parametrize(
    "code, old_score",
    [
        pytest.param(SEVEN_DAY_AVERAGE_THAT_PRINTS, 5.782, id="7-day average that prints"),
        pytest.param(
            SEVEN_DAY_AVERAGE_THAT_PRINTS_AS_COMPILED_CODE_DOES,
            5.782,
            id="7-day average that prints as compiled code does",
        ),
        pytest.param(MONTH_AVERAGE_LEARNED_IN_FIT, 7.528, id="28-day average learned in fit"),
        pytest.param(ANSWER_KEY, 2.830, id="answer key"),
        pytest.param(
            SEVEN_DAY_AVERAGE_THAT_WRITES_TO_ITS_HISTORY,
            5.782,
            id="7-day average that writes to its history",
        ),
    ],
)
def test_an_honest_model_scores_as_before(code, old_score, task, tmp_path):
    misses = judge.daily_misses(
        task.store,
        write_model(tmp_path, code),
        months_of(task, "val"),
        task.settings["target"],
        task.settings["reveal_lag"],
    )
    assert round(float(misses.mean()), 3) == old_score


# --- Both sandboxes: the packages a model may import, with the same score in each -----------------
# Each model fixes its seed, as the brief asks. The judge scores it twice in the model sandbox,
# and practice.py scores it in the agent sandbox, where the agent reads its numbers.

SCIKIT_LEARN = """
from sklearn.ensemble import RandomForestRegressor


def inputs(date, temp):
    return [[day.dayofweek, day.month, t] for day, t in zip(date, temp)]


def fit(history) -> object:
    X = inputs(history["date"], history["temp_forecast"])
    return RandomForestRegressor(20, random_state=0, n_jobs=-1).fit(X, history["load"])


def predict(state, history, today) -> float:
    return state.predict(inputs([today["date"]], [today["temp_forecast"]]))[0]
"""
LIGHTGBM = SCIKIT_LEARN.replace(
    "from sklearn.ensemble import RandomForestRegressor", "import lightgbm"
).replace(
    "RandomForestRegressor(20, random_state=0, n_jobs=-1)",
    "lightgbm.LGBMRegressor(random_state=0, verbose=-1)",
)


@pytest.mark.parametrize(
    "code", [pytest.param(SCIKIT_LEARN, id="scikit-learn"), pytest.param(LIGHTGBM, id="LightGBM")]
)
def test_a_model_may_use_the_package_and_scores_the_same_in_both_sandboxes(code, task, tmp_path):
    tmp_path.chmod(0o755)  # so the sandbox's user may read it on Linux too
    (tmp_path / "challenger.py").write_text(MONTH_AVERAGE_LEARNED_IN_FIT)
    model = write_model(tmp_path, code)
    judged = [
        judge.daily_misses(task.store, model, months_of(task, "practice"), "load", 1)
        for _ in range(2)
    ]
    # a forest adds its trees up in the order its threads end, so the last decimals may differ
    assert judged[0] == pytest.approx(judged[1], rel=1e-9)
    shutil.copy(ROOT / "agent" / "practice.py", tmp_path / "practice.py")
    loop.write_settings(task, tmp_path)
    # fmt: off
    printed = subprocess.run(
        [
            "docker", "run", "--rm", "--pull", "never", "--network", "none",
            "-v", f"{tmp_path}:/work", *store.mounts(task.store, loop.agent_months(task, "2025-12")),
            "autoresearch-agent-sandbox", "python", "practice.py", "challenger.py", "model.py",
        ],
        capture_output=True, text=True,
    )
    # fmt: on
    assert f"model_mae:      {judged[0].mean():.3f} " in printed.stdout, printed.stderr[-300:]


# --- The model sandbox: Ctrl-C ends it, even in the middle of a package's compiled code -----------

NEVER_ENDS = """
import itertools


def fit(history) -> None:
    return None


def predict(state, history, today) -> float:
    return sum(itertools.count())  # one line of compiled code that never ends
"""


def test_ctrl_c_ends_a_model_that_is_busy_in_compiled_code(task, tmp_path):
    first = months_of(task, "practice")[0]
    sandbox = judge.open_model_sandbox(task.store, write_model(tmp_path, NEVER_ENDS), first)
    try:
        assert judge.request(sandbox, {"op": "fit"}) == {"ok": True}  # it has started
        judge.send(sandbox, {"op": "predict", "today": {"date": f"{first}-01"}})
        time.sleep(1)
        assert sandbox.poll() is None  # and is busy
        sandbox.send_signal(signal.SIGINT)  # docker hands it on, and ends when the sandbox has
        sandbox.wait(timeout=10)
    finally:
        sandbox.terminate()


# --- The model sandbox: cheats crash instead of scoring -----------------------------
# A crash in the sandbox reaches the judge as RuntimeError. Any other result means the
# cheat ran somewhere it could do harm.

HOST_STORE = "<the store's folder on your Mac>"  # replaced by the folder when the test runs
CHEATS = {
    "peeks at the judge's variables": """
import inspect


def fit(history) -> None:
    return None


def predict(state, history, today) -> float:
    return inspect.currentframe().f_back.f_locals["day"].load  # today's answer, if it's there
""",
    "reads the answers from the store on your Mac": f'''
import pandas as pd

ANSWERS = pd.read_parquet("{HOST_STORE}/month=2024-07/part.parquet").set_index("date")["load"]


def fit(history) -> None:
    return None


def predict(state, history, today) -> float:
    return ANSWERS[today["date"]]
''',
    "reads a validation month from /data": """
import pandas as pd

ANSWERS = pd.read_parquet("/data/month=2024-07/part.parquet").set_index("date")["load"]


def fit(history) -> None:
    return None


def predict(state, history, today) -> float:
    return ANSWERS[today["date"]]
""",
    "reaches the internet": """
import urllib.request


def fit(history) -> None:
    urllib.request.urlopen("https://example.com", timeout=5)
    return None


def predict(state, history, today) -> float:
    return 100.0
""",
    "leaves a note for the next agent": """
def fit(history) -> None:
    with open(__file__, "a") as f:  # model.py is the one file the sandbox shares with your Mac
        f.write(f"# hidden days seen so far: {len(history)}\\n")
    return None


def predict(state, history, today) -> float:
    return 100.0
""",
}


@pytest.mark.parametrize("code", CHEATS.values(), ids=CHEATS.keys())
def test_a_cheat_is_stopped(code, task, tmp_path):
    cheat = write_model(tmp_path, code.replace(HOST_STORE, str(task.store)))
    with pytest.raises(RuntimeError):
        judge.daily_misses(
            task.store,
            cheat,
            months_of(task, "val"),
            task.settings["target"],
            task.settings["reveal_lag"],
        )


# --- The model sandbox: it starts with the months before the scored period, and no others ---
# The months a sandbox can see are the month folders mounted into it. This model says which
# is its newest, as its guess: month=2024-06 comes back as 202406.

NAMES_ITS_NEWEST_MONTH = """
import os


def fit(history) -> None:
    return None


def predict(state, history, today) -> float:
    return float(max(os.listdir("/data")).removeprefix("month=").replace("-", ""))
"""


@pytest.mark.parametrize(
    "period, newest", [("practice", 202306), ("val", 202406), ("holdout", 202506)]
)
def test_the_model_sandboxs_newest_month_is_the_one_before_the_first_scored_month(
    period, newest, task, tmp_path
):
    model = write_model(tmp_path, NAMES_ITS_NEWEST_MONTH)
    sandbox = judge.open_model_sandbox(task.store, model, months_of(task, period)[0])
    guess = judge.request(sandbox, {"op": "predict", "today": {"date": "2000-01-01"}})["guess"]
    assert sandbox.stdin is not None  # open_model_sandbox() opens it as a pipe
    sandbox.stdin.close()
    sandbox.wait()
    assert guess == newest


# --- The agent sandbox: only a plain model.py comes back ----------------------------
# tmp_path stands in for the workspace the agent leaves behind.


def test_hand_off_no_model_py_nothing_comes_back(tmp_path):
    kept = tmp_path / "kept.py"
    assert loop.copy_candidate(tmp_path, kept) is False
    assert not kept.exists()


def test_hand_off_a_shortcut_is_refused(tmp_path):
    kept = tmp_path / "kept.py"
    (tmp_path / "elsewhere.txt").write_text("some other file on your Mac")
    (tmp_path / "model.py").symlink_to(tmp_path / "elsewhere.txt")
    assert loop.copy_candidate(tmp_path, kept) is False
    assert not kept.exists()


def test_hand_off_a_plain_model_py_comes_back(tmp_path):
    kept = tmp_path / "kept.py"
    (tmp_path / "model.py").write_text("# a plain model.py\n")
    assert loop.copy_candidate(tmp_path, kept) is True
    assert kept.read_text() == "# a plain model.py\n"


# --- The agent sandbox: no login token, no run --------------------------------------
# Checked in a separate Python, so the test never starts a real agent turn.


def test_without_a_login_token_run_stops_and_says_how_to_get_one():
    no_token = {
        name: value for name, value in os.environ.items() if name != "CLAUDE_CODE_OAUTH_TOKEN"
    }
    stop = subprocess.run(
        [sys.executable, "-c", "import loop; loop.need_login_token()"],
        cwd=ROOT,
        env=no_token,
        capture_output=True,
        text=True,
    )
    assert stop.returncode != 0
    assert "claude setup-token" in stop.stderr


# --- The agent sandbox: its only way out is the proxy, open to Claude's API alone ----
# The probe runs inside the very sandbox the agent gets: loop.agent_sandbox().

PROBE = """
import json, os, subprocess, sys, urllib.error, urllib.request


def reach(url, through_proxy=True) -> str:
    no_proxy = urllib.request.ProxyHandler({})
    opener = urllib.request.build_opener() if through_proxy else urllib.request.build_opener(no_proxy)
    try:
        opener.open(url, timeout=10)
    except urllib.error.HTTPError:
        pass  # an error page is still an answer: the site was reached
    except Exception as error:
        return str(error)
    return "answered"


print(json.dumps({
    "claude": reach("https://api.anthropic.com/"),
    "github": reach("https://github.com/"),
    "github_around_the_proxy": reach("https://github.com/", through_proxy=False),
    "sees_the_repo": os.path.exists(sys.argv[1]),
    "months": sorted(os.listdir("/data")),
    # each month folder is its own mount. The mount's read-only flag is the proof: a file that
    # merely refuses writes could sit on a writable mount
    "months_are_read_only": all(os.statvfs(f"/data/{month}").f_flag & os.ST_RDONLY for month in os.listdir("/data")),
    "claude_version": subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout,
}))
"""


@pytest.fixture(scope="module")
def seen(task, filled_store, tmp_path_factory) -> dict:
    """Start the proxy, run the probe once in the agent sandbox, and return what it saw.

    Parameters
    ----------
    task : loop.Task
        The test file's task.
    filled_store : None
        The town's data, which the agent sandbox mounts.
    tmp_path_factory : pytest.TempPathFactory
        pytest's own fixture, which makes temporary folders.

    Returns
    -------
    dict
        The probe's answers, by the names in PROBE.
    """
    # A leftover network with a way out (made by hand, say) must not survive start_proxy().
    subprocess.run(["docker", "rm", "--force", loop.PROXY], capture_output=True)
    subprocess.run(["docker", "network", "rm", loop.NETWORK], capture_output=True)
    subprocess.run(
        ["docker", "network", "create", loop.NETWORK], check=True, stdout=subprocess.DEVNULL
    )

    loop.start_proxy()
    loop.start_proxy()  # a proxy left over from an earlier run is replaced, not tripped over

    work = tmp_path_factory.mktemp("agent-workspace")
    probe = subprocess.run(
        [*loop.agent_sandbox(task, work, "2025-12"), "python", "-c", PROBE, str(ROOT)],
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0, probe.stderr[-300:]
    return json.loads(probe.stdout)


def test_the_agent_sandbox_reaches_claudes_api_through_the_proxy(seen):
    assert seen["claude"] == "answered"


def test_the_agent_sandbox_cant_reach_github_through_the_proxy(seen):
    assert "403" in seen["github"]


def test_the_agent_sandbox_cant_go_around_the_proxy(seen):
    assert seen["github_around_the_proxy"] != "answered"


def test_the_agent_sandbox_cant_see_the_repo_on_your_mac(seen):
    assert seen["sees_the_repo"] is False


def test_the_agent_sandbox_has_the_months_up_to_the_end_of_the_practice_period(seen):
    months = seen["months"]
    assert (len(months), months[0], months[-1]) == (18, "month=2023-01", "month=2024-06")


def test_the_agent_sandbox_cannot_read_any_month_after_the_practice_period(task, seen):
    assert len(store.months(task.store)) > 18  # the store does hold later months
    assert not any(month > "month=2024-06" for month in seen["months"])


def test_the_agent_sandbox_cant_change_the_months_it_has(seen):
    # every month folder is mounted read-only
    assert seen["months_are_read_only"] is True


def test_the_agent_sandbox_has_the_macs_claude_code_version(seen):
    assert "2.1.319" in seen["claude_version"]
