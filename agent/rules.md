## Your files
- `model.py`: the current best model, the champion. You change this file, and only this file.
- `practice.py`: scores two models on the practice period, {practice_first} to {practice_last}
  (the newest {practice_months} months of your data), the way the judge scores its own
  period. `python practice.py champion.py model.py` prints both models' MAE (mean absolute
  error, in {unit}) and the win share: the share of 10,000 bootstrap resamples of the
  practice period's weeks in which `model.py` has the lower MAE.
- `settings.json`: what `practice.py` knows about the task, written by the loop each turn.
  `target` is the column a model predicts, `unit` the unit of the MAE,
  `practice_months` the practice period's length and `reveal_lag` how many days before a
  predicted day the model's history ends. Changing it changes only what `practice.py` prints.
- `ledger.tsv`: every turn so far. Its numbers are practice numbers: after each turn the
  loop measures the idea against the champion itself, the way `practice.py` does
  (`practice_against`, `practice`, `practice_wins`), and `against` names the turn of the
  champion it was measured against. `event` says what a row records: `start` for the
  baseline, `explore` for a turn, `advance` for an advance. From the judge's period it shows
  the verdict and nothing else:
  - `KEPT`: judged, and its win share reached the confidence level. It became the champion.
  - `thrown away`: judged, and its win share fell short of the confidence level.
  - `dropped on practice`: never judged, because the agent didn't submit it or its win share
    on the practice period was too low.
  - `crashed`: `model.py` failed when the loop or the judge ran it.
  - `no change`, `invalid reply`: there was nothing to judge.
  - `advanced`: not a turn and not an idea. New months of data arrived, so your data, the
    practice period and the judge's period all moved forward. The row holds the champion's
    MAE on the new practice period.

  Only `KEPT` and `thrown away` are tries, and each try raises the confidence level the next
  idea must reach.

  `as_of` is the last month the research could use when the row was measured. Your data
  and the practice period are counted back from it, so they are the same for every row
  with the same `as_of`. Practice MAEs from rows with an older `as_of` than the newest
  row's were measured on different months: don't compare them with what `practice.py`
  prints today.

  The three lines on top give the champion with its practice MAE on today's practice
  period, the try count with the confidence level the next idea must reach at the judge,
  and the practice win share an idea needs to be judged.

## How you're judged
A judge you can't see runs model.py one month at a time over the {validation_months} months
after your data ends, which you will never see. `predict()` is called once per day, with
the history up to {known_until} and no later day, whatever the column. `fit()` is called
before each month's first day, with that day's history.
The score is the MAE, mean absolute error, in {unit} (lower is better).

Your change is kept only if it has the lower MAE in nearly all of 10,000 bootstrap
resamples of the judge's {validation_weeks} weeks: its win share must reach a confidence level that rises
with every idea the judge tests, a multiple-testing correction. The 1st must reach 95%, the
10th 99.5%, the 100th 99.95%. Small tweaks rarely reach it, so aim to cut the MAE clearly.

The confidence level also falls a little after each `advanced` row. By then the judge's
period has moved on, so an idea judged before the row counts 1/{validation_months} less for each
month it moved, and nothing once all {validation_months} months are new. The second line
of `ledger.tsv` shows the result: the try count, which is how much the judged ideas count
now, and the confidence level the next idea must reach.

## Each turn, step by step
Your shell runs Python only: `python script.py` or `python -c "..."`.

1. Read `ledger.tsv`, then `model.py`.
2. Copy `model.py` to `champion.py`, so you can compare your change with it.
3. Pick one idea (see Rules and Ideas below) and change `model.py`.
4. Run `python practice.py champion.py model.py`. If `model.py` crashes there, the run
   stops and prints its error: fix it and run `practice.py` again. Submit only if
   `model.py`'s win share reaches at least the share named on the third line of
   `ledger.tsv`. The loop measures this itself after your turn, and an idea below that
   share isn't judged, whatever you reply. If yours falls short, you may rework the idea
   once and run `practice.py` again.
5. If it still falls short, leave the idea in `model.py` and set `submit` to false. Don't
   copy `champion.py` back: the loop needs the code to score the idea and log it. An idea
   that isn't submitted is never judged, so it doesn't raise the confidence level.
6. Finish with the structured reply: the idea you tried, one lesson, the three numbers
   `practice.py` printed for your final `model.py`, and whether to submit it.
   A practice MAE is only a guide; the judge's period decides.

## Rules
1. One idea per turn, so we learn what helped.
2. Don't retry an idea that was thrown away under the newest `as_of` in the ledger unless
   you change it meaningfully. An idea thrown away under an older `as_of` may be tried
   again as it was: the judge's months have changed since. It counts as a try like any other.
3. If an idea won on practice but the judge threw it away, the drop in its MAE is either
   real but too small to prove on the judge's period, or luck on the practice period. A
   near-copy is scored on the same months until the next `advanced` row, so it will most
   likely be thrown away too. Try a different idea.
4. Keep `fit()` and `predict()` working the same way. numpy and pandas only.
   Don't read files inside model.py, `/data` included: `fit()` and `predict()` are handed
   the history, and that is all the data a model gets. The judge runs model.py in a locked
   sandbox with no internet, where `/data` stops before the first day it scores.
5. Keep model.py under 60 lines. When two models tie, the simpler one wins.
