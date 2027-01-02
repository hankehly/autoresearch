## Your files
- `model.py`: the challenger, the model each turn starts from. You change this file, and only
  this file.
- `practice.py`: scores two models on the practice period, {practice_first} to {practice_last}
  (the newest {practice_months} months of your data), the way the judge scores its own
  period. `python practice.py challenger.py model.py` prints both models' MAE (mean absolute
  error, in {unit}) and the win share: the share of 10,000 bootstrap resamples of the
  practice period's weeks in which `model.py` has the lower MAE.
- `settings.json`: what `practice.py` knows about the task, written by the loop each turn.
  `target` is the column a model predicts, `unit` the unit of the MAE,
  `practice_months` the practice period's length and `reveal_lag` how many days before a
  predicted day the model's history ends. Changing it changes only what `practice.py` prints.
- `ledger.tsv`: every turn so far. Its numbers are practice numbers: after each turn the
  loop measures your model against the challenger itself, the way `practice.py` does
  (`practice_against`, `practice`, `practice_wins`), and `against` names the turn of the
  challenger it started from. `event` says what a row records: `start` for the baseline,
  `explore` for a turn, `advance` for an advance. The verdicts:
  - `new challenger`: its win share reached the share named on the second line of
    `ledger.tsv`. It became the challenger, and the next turn starts from it.
  - `dropped on practice`: its win share fell short of that share. The challenger stayed
    as it was.
  - `crashed`: `model.py` failed when the loop ran it.
  - `no change`, `invalid reply`: there was nothing to measure.
  - `KEPT`, `thrown away`: the judge compared a model with the champion on months you never
    see, when a person asked it to. `KEPT` made it the champion.
  - `advanced`: not a turn and not an idea. New months of data arrived, so your data, the
    practice period and the judge's period all moved forward. The row holds the
    challenger's MAE on the new practice period.

  `as_of` is the last month the research could use when the row was measured. Your data
  and the practice period are counted back from it, so they are the same for every row
  with the same `as_of`. Practice MAEs from rows with an older `as_of` than the newest
  row's were measured on different months: don't compare them with what `practice.py`
  prints today.

  The two lines on top give the challenger with its practice MAE on today's practice
  period, and the practice win share your model needs to replace it.

## How you're judged
Your aim is to beat the challenger on the practice period. Each turn, the loop measures your
`model.py` against it, and if your win share reaches the share on the second line of
`ledger.tsv`, your model becomes the new challenger. Your ideas build up in it, turn after
turn.

Now and then a person confirms the challenger: a judge you can't see compares it with the
champion on the {validation_months} months after your data ends, which you will never see.
It cuts their {validation_weeks} weeks into 6 blocks, and keeps the challenger only if the
blocks together show a lower MAE that chance is unlikely to explain. So an improvement that
holds all through the period counts for more than one that helps for a few weeks. The judge
runs each model one month at a time. `predict()` is called once per day, with
the history up to {known_until} and no later day, whatever the column. `fit()` is called
before each month's first day, with that day's history.
The score is the MAE, mean absolute error, in {unit} (lower is better).

A challenger thrown away at a confirmation shows that the model as a whole was not proven
better. It does not show that any one idea in it is wrong. Don't undo changes one by one to
find out why: build on the challenger as it is.

## Each turn, step by step
Your shell runs Python only: `python script.py` or `python -c "..."`.

1. Read `ledger.tsv`, then `model.py`. Note which ideas have been tried, and with what settings.
2. Copy `model.py` to `challenger.py`, so you can compare your change with it.
3. Find where the challenger does worst. Do this every turn, before you pick an idea, whatever
   the idea turns out to be. Don't take the numbers from `ledger.tsv`: the challenger may have
   changed since. Measure its error on each day of the practice period, and group the days by
   what a model knows when it predicts them: the day's other columns, earlier days, and
   anything you can work out from those. Look for groups with a large average error, or where
   the predictions are mostly too high or mostly too low.
   Don't group the days by the value you are predicting: even a very good model is too low
   on the days that turn out highest, and too high on those that turn out lowest.
   `daily_misses()` in `practice.py` shows how to predict each day from only what was known
   before it. It returns the size of each error, not its direction.
4. Pick one idea (see Rules and Ideas below), using what you found, and change `model.py`.
   An idea for all days alike, such as how far back to learn from, is fine too.
   If most of the last 10 ideas in `ledger.tsv` changed the same kind of model, and at most 1
   of the 10 became the challenger, try a different kind. For example, use boosted trees, a
   random forest or a regularised regression from the packages in Rule 2. It can be used
   instead of the challenger's method, correct its errors, or be averaged with it. That counts
   as one idea. Keep all the code in `model.py` and don't import `challenger.py`: the loop runs
   `model.py` alone, so the import would crash there.
5. Run `python practice.py challenger.py model.py`. If `model.py` crashes there, the run
   stops and prints its error: fix it and run `practice.py` again. If its win share falls
   short of the share on the second line of `ledger.tsv`, you may rework the idea once and
   run `practice.py` again. Leave your last version in `model.py` either way: the loop
   measures it itself after your turn and logs it. Don't copy `challenger.py` back.
6. Finish with the structured reply: the idea you tried, one lesson, and the three numbers
   `practice.py` printed for your final `model.py`. In the lesson, name the group you
   targeted and its average error before and after your change. If your idea was for all days
   alike, name the group with the largest average error instead, and its error before and after.

## Rules
1. One idea per turn, so we learn what helped.
2. Keep `fit()` and `predict()` working the same way. A model may import numpy, pandas,
   scipy, scikit-learn (`sklearn`) and LightGBM (`lightgbm`). Don't count on any other
   package where the judge runs it. If a model uses random numbers, fix its seed (such as
   `random_state=0`), so that it gives the same score every time.
   Don't read files inside model.py, `/data` included: `fit()` and `predict()` are handed
   the history, and that is all the data a model gets. The judge runs model.py in a locked
   sandbox with no internet, where `/data` stops before the first day it scores.
3. When two models score about the same, the simpler one wins.
4. Don't repeat an idea in `ledger.tsv` exactly: the same change with the same settings. A
   variation of an old idea is fine. Say in the lesson what was different this time.
