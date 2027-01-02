---
status: accepted
---

# The verdict is a t-test on 6 blocks of weeks

Until issue #86 the judge drew 10,000 bootstrap resamples of the validation period's single
weeks and kept an idea whose win share reached the confidence level. That treats each week as a
separate piece of evidence. On TEPCO the weeks are linked: a model that is better this week
tends to stay better for some weeks. With weeks linked that way the old judge kept a model that
was no better 25% of the time on the 1st try, and the confidence level says 5% (finding 14).

Now the judge cuts the validation period into 6 blocks of neighbouring weeks, works out the MAE
change in each, and runs a one-sided t-test on the 6. An idea is kept exactly when its MAE change
plus its margin of error is below zero:

| Part | How it is worked out |
|---|---|
| MAE change | The idea's MAE minus the champion's, over the whole period |
| Standard error | The standard deviation of the 6 blocks' MAE changes, over the square root of 6 |
| Margin of error | Standard error x the t value for 5 degrees of freedom at the confidence level: 2.015 for the 1st try, 4.032 for the 10th, 4.773 for the 20th |

Both tasks have 24 months of validation instead of 12, because in simulation no method was safe
with 12. Blocks of 17 or 18 weeks are much longer than a spell of 8, so they are nearly
separate pieces of evidence.

## Decisions

- **One method for every task, with no setting to choose another.** A setting could be changed
  until the judge gives a wanted answer.
- **A confirmation has no win share.** A t-test has none. The ledger lost its `win_pct` column.
  The MAE change, its margin and the confidence level say how close an idea came.
- **The practice gate is unchanged.** It still reads a win share off resamples of single weeks.
  It is a rule of thumb and promises no false-positive rate (ADR 0005).
- **The multiple-testing correction is unchanged** (ADR 0002).

## Considered options

The seven methods and their false positives are in finding 14.

- **Resample longer blocks.** Rejected: with so few blocks a bootstrap is too sure of itself,
  even where no weeks are linked.
- **Blocks of a fixed 4 or 8 weeks.** Rejected: a longer validation period gives more blocks and
  not longer ones, so more months never make them safe.
- **Widen the old margin by the link measured in the validation period.** Rejected: a link read
  off one or two years is too rough.
- **Keep 12 months with the new method.** It missed the limit narrowly, with 2.02 and 2.11 times
  the nominal rate against a limit of 2. The rule was fixed before the run, and it was kept.

## Consequences

- Small improvements are harder to confirm, and each try costs more than it did. From the 1st
  try to the 20th the t value more than doubles. Confirm rarely, with many ideas gathered in the
  challenger.
- The validation period takes 12 more months from a task's data. The town's store now starts at
  2022-01. TEPCO's as-of date must move to 2026-11 before its next batch: under 2025-11 the
  validation period would take in the practice period that 40 turns and finding 15 used.
- Spells much longer than 8 weeks would need a longer period. `detect.py` measures only the link
  between neighbouring weeks so far (issue #86).
- Findings 1 to 12 were measured with the old judge and 12 months. `loop_sim.py` and
  `research_sim.py` still simulate that judge, so those findings can be measured again.
