# Autoresearch

An agent improves a forecasting model one idea per turn, and a judge it cannot reach decides
what is kept. This glossary fixes the words used for the data and how it moves over time.

## Language

### The task

**Task**:
One thing to predict, together with its data and its rule for what is known when a
prediction is made. Each task has its own ledger. The made-up town's daily electricity use
is one task.
_Avoid_: problem, use case, dataset, project

**Prediction time**:
The moment by which a day's prediction must be finished. A model may use only what is known
by then.
_Avoid_: send time, decision time, cutoff, deadline

**Reveal lag**:
How many days before a predicted day the newest day in a model's history is. It is a
setting of the task, and it follows from the prediction time and from when a day's answer
is published. The town's is 1: each day's answer is known before the next day is predicted.
The TEPCO task's is 2: the prediction for 2026-12-06 is finished at 10:00 on 2026-12-05,
when the newest peak TEPCO has posted is that of 2026-12-04. It is not how late the data
arrives: TEPCO posts each peak the next morning, and the lag is still 2.
_Avoid_: data delay, publication delay, embargo

### Models

**Baseline**:
The model the research started from, before any idea from the agent.
_Avoid_: starting model, turn 0

**Reference**:
A forecast made outside the research, by someone else, that a task's scores are compared
with. It is never an input and no model is shown it. The TEPCO task's is TEPCO's own
forecast of each day's peak.
_Avoid_: benchmark, baseline, target

**Champion**:
The best model so far: the last idea the judge kept, or the baseline if none has been kept.
_Avoid_: current model, best model

### The loop

**Turn**:
One agent's work on one idea, from reading the brief to the verdict on what it changed.
_Avoid_: run, iteration, round, experiment

**Batch**:
The turns run one after another with no person stepping in between them. No rule depends
on where a batch ends: what a try counts depends on the as-of date alone.
_Avoid_: night, session, run, bundle

### The ledger

**Ledger**:
The record of the research: the baseline's row, one row per turn, and one row per advance.
It holds every score.
_Avoid_: log, history, journal

**Agent's ledger**:
The copy of the ledger the agent reads: practice numbers, verdicts and lessons, and no number
from the validation period.
_Avoid_: public ledger, summary

**Verdict**:
What a ledger row says became of the idea, for example `KEPT` or `thrown away`.
_Avoid_: decision, status, result

### Scoring

**Try**:
An idea the judge compared with the champion on the validation period.
_Avoid_: attempt, submission, test

**Try count**:
How many tries count against the current validation period. A try counts for less as the
months it was judged on leave that period.
_Avoid_: k, number of ideas

**Bundle**:
Several ideas submitted together as one try.
_Avoid_: batch, stack, combination

**Margin of error**:
How much of a measured gain could be chance, at the bar the idea is judged against. An idea
is kept exactly when its gain is bigger than its margin of error.
_Avoid_: luck, chance, noise

**False positive**:
An idea the judge kept that is not truly better than the champion it replaced.
_Avoid_: lucky keep, fluke

**Holdout score**:
A model's average miss on the holdout period.
_Avoid_: report card, test score

### Periods

**Period**:
A run of whole months that plays one role in the research. The four periods do not overlap
and are counted back from the as-of date.
_Avoid_: split, window, fold

**Training period**:
The months before the practice period. Every model learns from them and nothing is scored on them.
_Avoid_: warm-up

**Practice period**:
The months whose answers the agent has, where it scores its own ideas before submitting one.
_Avoid_: dev set

**Validation period**:
The months the judge scores to decide whether an idea is kept. The agent never has them.
_Avoid_: dev, scored year, test set

**Holdout period**:
The newest months, which no decision about any idea has used.
_Avoid_: vault, test set

### Time

**As-of date**:
The last month the research is allowed to use. It stays fixed until a person advances it.
_Avoid_: cutoff, snapshot date

**Advance**:
To move the as-of date forward so that months which have arrived since become part of the research.
It moves to the store's newest month, or to an earlier month a person chooses, which leaves the
months after it for later advances.
_Avoid_: roll, slide, shift
