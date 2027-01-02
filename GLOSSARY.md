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
The model the judge kept last, or the baseline if none has been kept. Only a confirmation
changes it.
_Avoid_: current model, best model, production model

**Challenger**:
The model exploration builds on. Every turn starts from it, and a candidate replaces it when
it beats it on the practice period. It starts as a copy of the champion. It may hold several
ideas, none of them proven on the validation period.
_Avoid_: working model, exploratory champion, staging model

**Candidate**:
The model one turn produced: the challenger with the turn's idea in it.
_Avoid_: submission, proposal

### The loop

**Turn**:
One agent's work on one idea, from reading the brief to the verdict on its candidate.
_Avoid_: run, iteration, round, experiment

**Exploration**:
Turns that each score a candidate against the challenger on the practice period alone. No
turn of exploration is a try, and none reads the validation period.
_Avoid_: search, research run

**Confirmation**:
A comparison of the challenger with the champion on the validation period, started by a
person. It is a try. If the judge keeps the challenger, it becomes the champion. A
challenger thrown away at a confirmation shows that the model as a whole was not proven
better, not that any idea in it is wrong.
_Avoid_: submission, promotion, validation run

**Batch**:
The turns run one after another with no person stepping in between them. No rule depends
on where a batch ends: what a try counts depends on the as-of date alone.
_Avoid_: night, session, run, bundle

### The ledger

**Ledger**:
The record of the research: the baseline's row, and one row per turn, per confirmation and
per advance.
It holds every score.
_Avoid_: log, history, journal

**Agent's ledger**:
The copy of the ledger the agent reads: practice numbers, verdicts and lessons, and no number
from the validation period.
_Avoid_: public ledger, summary

**Verdict**:
What a ledger row says became of a model, for example `new challenger` or `KEPT`.
_Avoid_: decision, status, result

### Scoring

**MAE**:
A model's mean absolute error over a period: the average size, in the task's unit, of the
gap between its prediction and the answer.
_Avoid_: miss, average miss, score, loss

**MAE change**:
A new model's MAE minus the champion's MAE on the same days. MAE is something to reduce, so
below zero means the new model is better: an MAE change of -0.099 GW is an improvement.
_Avoid_: gain, improvement, lift, MAE reduction (it reads positive as better)

**Bootstrap resample**:
One redrawing of the practice period's weeks: as many weeks as the period has, drawn at random
with repeats, and the MAE change measured over them.
_Avoid_: reshuffle, re-deal, dealt year

**Win share**:
The share of bootstrap resamples in which the new model has the lower MAE. It decides whether a
candidate replaces the challenger. A confirmation has none.
_Avoid_: win rate, win percentage

**Confidence level**:
How sure the judge must be that an idea is better before it keeps it: 1 − 5% ÷ (try count + 1).
It sets the size of the margin of error.
_Avoid_: bar, keep bar, threshold

**Multiple-testing correction**:
The rule that raises the confidence level as the try count grows, so that trying more ideas
does not make keeping a false positive much more likely.
_Avoid_: rising bar, bar raise

**Try**:
A model the judge compared with the champion on the validation period: each confirmation.
_Avoid_: attempt, submission, test

**Try count**:
How many tries the multiple-testing correction counts against the current validation period.
A try counts for less as the months it was judged on leave that period.
_Avoid_: k, number of ideas

**Bundle**:
A model holding several ideas, judged as one try. A challenger that has gathered more than
one idea since the champion is one.
_Avoid_: batch, stack, combination

**Block**:
One of the 6 equal parts the judge cuts the validation period into, each of whole neighbouring
weeks. It is meant to be much longer than a spell of linked weeks.
_Avoid_: fold, chunk, window

**Margin of error**:
How much of a measured MAE change could be chance, at the idea's confidence level: the
distance from the MAE change up to the upper bound of its one-sided confidence interval. It is
read off how much the MAE changes of the blocks differ from one another. An idea is kept exactly when its MAE change plus its margin of error is below
zero.
_Avoid_: luck, chance, noise

**Smallest detectable improvement**:
The true drop in MAE that the judge keeps 80% of the time. It depends on the two models, the
length of the validation period and the try count. It is written above zero.
_Avoid_: minimum detectable effect, sensitivity

**Linked weeks**:
Weeks in which one week's difference between two models says something about the next week's.
They hold less evidence than the same number of separate weeks.
_Avoid_: autocorrelation

**False positive**:
An idea the judge kept that is not truly better than the champion it replaced. In a
simulation: one that is truly worse than the champion or equivalent to it.
_Avoid_: lucky keep, fluke, false promotion

**Exploratory false positive**:
A candidate that replaced the challenger on the practice gate and is not truly better than
it. In a simulation: one that is truly worse than the challenger or equivalent to it.
_Avoid_: lucky challenger

**False negative**:
A challenger the judge threw away that is truly better than the champion.
_Avoid_: missed confirmation, missed improvement

**Exploratory false negative**:
A candidate the practice gate turned away that is truly better than the challenger.
_Avoid_: missed exploratory improvement

**Holdout MAE**:
A model's MAE on the holdout period.
_Avoid_: holdout score, report card, test score

### Periods

**Period**:
A run of whole months that plays one role in the research. The four periods do not overlap
and are counted back from the as-of date.
_Avoid_: split, window, fold

**Training period**:
The months before the practice period. Every model learns from them and nothing is scored on them.
_Avoid_: warm-up

**Practice period**:
The months whose answers the agent has, where each candidate is scored against the challenger.
_Avoid_: dev set

**Validation period**:
The months the judge scores at a confirmation. The agent never has them, and nothing else
scores them.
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

### Simulation

**Parallel town**:
A copy of the made-up town made from the same recipe with fresh weather and noise. No
decision in a simulated research run reads one; they exist only to measure true MAE.
_Avoid_: universe, multiverse, truth town

**True MAE**:
A model's MAE averaged over the parallel towns, on the same months in each. It is an
estimate, with a standard error across the towns, and two models are compared on the same
towns.
_Avoid_: truth, real error, genuine performance

**Truly better**:
A model whose true MAE change against the model it was compared with is below minus two
standard errors of the paired change across the parallel towns. A rule of thumb, not proof.
_Avoid_: genuinely better, really better

**Truly worse**:
A model whose true MAE change against the model it was compared with is above plus two
standard errors of the paired change.
_Avoid_: harmful

**Too close to call**:
A model whose true MAE change falls between those two bounds. It is reported on its own and
counted neither as truly better nor as truly worse.
_Avoid_: neutral, uncertain, tie

**Equivalent**:
A model whose predictions match the other model's on every day in every parallel town. This is
observed equivalence: it shows the two agree in those towns, not in every possible town.
_Avoid_: neutral, no-op, identical

**Development bank**:
The parallel towns that simulated research policies are compared on while they are being chosen.
_Avoid_: search bank, truth towns

**Verification bank**:
A second, separate set of parallel towns, used only to check a policy after it has been chosen.
Once its results have been seen, a further choice of policy needs a fresh verification bank.
_Avoid_: test bank, holdout towns

**Generalization gap**:
A model's practice MAE change minus its true MAE change on later months, against the same model.
Below zero means practice overstated the gain.
_Avoid_: practice-to-truth gap, optimism

**Model evaluation**:
One model scored on one period of the research town, the practice or the validation period,
counted each time a research strategy asks for it. Measuring true MAE is not one.
_Avoid_: computation, scoring call

**Accumulation**:
A research strategy in which each turn starts from the challenger, an idea that passes the
practice gate becomes the new challenger, and the challenger is confirmed against the
champion at set intervals. It is today's loop.
_Avoid_: challenger strategy, batched

**Direct**:
A research strategy in which each turn starts from the champion, and an idea that passes the
practice gate is judged on validation at once, each judgement a try. It copies the loop as it
was before the challenger existed.
_Avoid_: pre-60, greedy, stepwise

**Accumulation with reset**:
Accumulation, except that a challenger thrown away at a confirmation is replaced by a copy of
the champion. A refused confirmation leaves it as it is.
_Avoid_: resetting accumulation, restart

**Random agent**:
The program that stands in for the agent in a simulated research run. It picks each idea at
random, tries a few versions of it on practice, and learns nothing from one turn to the next.
_Avoid_: robot, fake agent, simulated agent

**Weak baseline**:
The baseline of a simulated research run that leaves a lot to improve.
_Avoid_: today, rich start

**Strong baseline**:
The baseline of a simulated research run that is already near the best the random agent can
reach, so little is left to improve.
_Avoid_: best-lags, scarce start
