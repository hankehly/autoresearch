"""The model sandbox's only program. It loads model.py and answers the judge's messages.

It starts by loading the month folders the judge mounted at /data, which hold only days the
model may know already. Then each message is one line of JSON text, arriving on stdin:
  fit      learn from every day known so far. Reply {"ok": true}.
  predict  today: its date and every other column except the target, the column the model
           predicts (the town's load). Reply {"guess": <a number, in the target's unit>}.
  reveal   these days are now known (every column, the target included). No reply.

The sandbox knows only the months it started with and what the messages have told it. The
judge reveals a day only once the task says its answer is known: after this program has sent
back its guess for that day, or some days later if the task's reveal lag is longer
(daily_misses() in judge.py). Until then the day is not in this sandbox at all, so this
program needs no rule of its own: model.py is handed every day it has.
"""

import json
import os
import signal
import sys
from pathlib import Path

import pandas as pd

# Copy-on-write: model.py is handed the past without a copy being made. If it writes to that
# table, pandas copies only the part it writes to, so the next call still sees the original.
pd.options.mode.copy_on_write = True

# Ctrl-C ends this program at once. Python's own way waits for the line it is on, and a fit in a
# package's compiled code can be one line that runs for minutes.
signal.signal(signal.SIGINT, signal.SIG_DFL)

# Anything model.py prints goes to the log, never to the judge. A package's compiled code prints
# to descriptor 1 and not through sys.stdout, so the judge gets a copy of that descriptor for
# itself, and then 1 leads to the log too.
to_judge = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
sys.stdout = sys.stderr

# Imported only now, so even its prints at import time go to the log. The judge mounts it
# beside this file when the sandbox starts, so the type checker finds no model.py here.
import model  # noqa: E402  # pyright: ignore[reportMissingImports]

files = sorted(Path("/data").glob("month=*/part.parquet"))  # one file per month, oldest first
# Every day known so far, as one table: all model.py is ever handed. It starts empty when no
# month was mounted, and then the judge's first message reveals the days known so far, which
# gives it its columns before model.py is asked anything.
past = (
    pd.concat([pd.read_parquet(file) for file in files], ignore_index=True)
    if files
    else pd.DataFrame()
)
state = None  # whatever model.fit() returned

for line in sys.stdin:
    message = json.loads(line)

    if message["op"] == "reveal":
        days = pd.DataFrame(message["days"])
        days["date"] = pd.to_datetime(days["date"])
        past = pd.concat([past, days], ignore_index=True)

    elif message["op"] == "fit":
        # deep=False: a new table on the same memory, not a copy
        state = model.fit(past.copy(deep=False))
        print(json.dumps({"ok": True}), file=to_judge, flush=True)

    elif message["op"] == "predict":
        today = message["today"]
        today["date"] = pd.Timestamp(today["date"])
        guess = float(model.predict(state, past.copy(deep=False), today))
        print(json.dumps({"guess": guess}), file=to_judge, flush=True)
