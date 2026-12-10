---
status: accepted
---

# Exploration and confirmation are separate

Until 2026-12, each turn both explored an idea and, if the agent submitted it, had the judge
test it on the validation period at once. We split the two (issues #50 to #53, specified in
#56). Exploration turns build up a **challenger** using the practice period alone and never
count as tries. A **confirmation**, started by a person, tests the challenger against the
champion on the validation period. It is a try, and only a confirmation can change the
champion. The two activities have different jobs. Exploration looks for changes that may help. Confirmation
checks whether the model as a whole is better.

The loop now has two ways of accepting a model, and they mean different things:

| | Exploration | Confirmation |
|---|---|---|
| Aim | Find changes that may help | Show that the model as a whole is better |
| What a model must reach | A practice win share fixed by the task (90% to start) | A validation win share that rises with the try count |
| What passing means | A heuristic choice, no more | Statistical evidence, as far as the judge's assumptions hold |
| False positives | Tolerated | Kept rare |
| How often | Without limit | Rarely, on purpose |

The confirmation's confidence level is provisional. Whether it still holds when the same
validation data is reused adaptively without end is an open research question
(`docs/open-threads.md`).

Why: small real improvements can't be proven one at a time on a 12-month validation period,
but several together can. Ten real changes, each an MAE change of -0.018 against a margin of
error of 0.035, add up to -0.181 against 0.109 (finding 6). Turn 33 bundled three pieces that
had each been thrown away and reached an MAE change of -0.063 against a margin of 0.064
(finding 9). Judging every idea also steered the agent: it held back ideas whose practice win
share fell short of the judge's confidence level, which the brief never asked (finding 10).

## Decisions

- Only an explicit confirmation may score a real task's validation period. Simulations on
  parallel towns they make themselves (`tasks/town/scripts/loop_sim.py`) are exempt: they
  never read a task's data.

  | Operation | Period it scores |
  |---|---|
  | `explore` | Practice |
  | `confirm` | Validation |
  | `holdout` | Holdout |
  | `start` | Practice |
  | `advance` | Practice |
  | The TEPCO task's `check.py` | Practice |

- A confirmation's two rows share a number in the ledger's `confirmation` column: 1, 2, 3
  and so on, never reused in a ledger. It is not the try count, which an advance lowers.

- A candidate replaces the challenger when its practice win share against the challenger
  reaches 90%. That number is a heuristic and a starting point, not a statistical guarantee.
  It stays fixed however many turns run, and it is a setting of the task.
- Every confirmation that reaches the validation period uses up a try, whether the
  challenger is kept, thrown away or crashes. A confirmation writes two rows, and the
  ledger stays append-only: a `started` row, saved to disk before the validation period is
  read, which is the try, and then a row with the outcome, which is not. A confirmation cut
  short leaves its `started` row, so its try is never refunded. Putting files back after an
  interruption never removes a `started` row. This closes issue #2 by design.
- A confirmation is refused when the challenger is identical to the champion, since it
  could only waste a try. It is also refused when the same challenger has already been
  confirmed against the same champion under the same as-of date, which means on the same
  validation months. Here "the same" means the same file contents. A pair whose
  confirmation crashed or was cut short counts as confirmed, because its `started` row
  exists and the validation period may have been scored. To keep a broken setup from using
  up a try, `confirm` first checks that Docker is running, that the model sandbox's image
  exists and that both model files match the ledger. Only then does it write `started`.
- The champion stays in `agent/model.py`, and the challenger is a second file,
  `agent/challenger.py`. Neither is ever overwritten without a ledger row. When one doesn't
  match the turn the ledger names for it, every command stops. A missing `challenger.py` is
  created from the champion only when the ledger names no challenger other than the
  champion, as when a task starts or an existing ledger meets this change. Otherwise it is
  an error like any other mismatch.
- The brief's 60-line limit on a model is gone. The brief still prefers the simpler of two
  models that score about the same.

## Consequences

- The challenger may hold false positives: changes that won on practice by chance, or that
  fit the practice period rather than the town. Exploration can run without limit, but the
  number of confirmations that are statistically valid is still limited. Each one is a try,
  and each try raises the confidence level the next must reach (the multiple-testing
  correction, ADR 0002).
- A confirmation that keeps the challenger shows that the model as a whole has a lower MAE.
  It does not show that each idea in it helps. A challenger that is thrown away shows that the
  whole was not proven better, not that any idea in it is wrong. The agent is told not to undo
  changes one by one to find out why a confirmation failed.
- The agent no longer sees the try count or the confidence level, and no longer submits.
- Not built, because confirmation is started by hand and neither failure has been seen:
  refusing a challenger that is nearly, not exactly, the same as one already judged on the
  same validation months, and refusing confirmations that test a thrown-away challenger with
  one piece removed at a time (`docs/open-threads.md`).

## Considered options

- **Keep the old turn alongside exploration** (`run` next to `explore`). Rejected: two ways to
  spend a try, and a rule needed for what the challenger becomes when `run` keeps an idea.
- **Accept any candidate with a lower practice MAE.** Rejected: a candidate that is truly no
  better wins on practice about half the time, so over many turns the challenger would gather
  hundreds of changes that don't help. The 90% gate stopped 10 of the 11 not-better ideas in
  turns 9 to 33 and passed 13 of the 14 truly better ones (finding 9).
- **One confirmation row, written as `unfinished` and replaced with the outcome.** Rejected:
  it would be the first code to change a row after writing it. An extra row per
  confirmation is cheap next to a ledger that is never rewritten.
- **Work out both models from the ledger and `state/history/`, with no model files.** Possible
  later. Not done now because it changes how the champion is kept too.
