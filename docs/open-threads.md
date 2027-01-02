# Open threads

What is undecided or unproven. The findings cited by number are in `docs/findings.md`.

- The judge's limit (finding 9): under as-of date 2025-12 it can certify no drop in MAE
  that is left in this town. Measure the smallest drop in MAE a judge can certify before
  running batches, here and on the real data: `detect.py` estimates it (finding 13). In simulation a longer validation period kept
  more of the good changes, but the final model was not clearly better (finding 12). Since
  issue #32 the loop prints and records each judged idea's margin of error, which is that
  measurement for one idea at its own confidence level. The town's old run had none (its 16 judged rows were written
  before), and the town was reset on 2026-12-13. Unproven: how many judged ideas it takes before the margins in a ledger say
  whether a validation period is long enough, since a margin read off one period is rough
  itself. On the TEPCO task the small ideas' margins ran 0.025 to 0.123 GW at confidence
  levels near 99.5%, 1.5% to 7.6% of the champion's MAE (finding 10).
- Practice-period bundles: the agent already submits them without being asked (finding 9),
  and the best one (turn 33) holds turn 3's real drop in MAE and was still thrown away. Open: no
  rule says how a bundle of pieces that were each judged alone should count as a try.
- The agent's ledger shows practice numbers and verdicts only (issue #1). Practice numbers
  do steer the agent, and they run high (finding 9). What still leaks is one fact per judged
  idea, whether it reached the confidence level, and the agent uses it: it held back four ideas as
  near-copies of thrown-away ones.
- A candidate replaces the challenger only if its win share on the practice period is at
  least 90%: `challenge_pct` in each task's `task.toml` (until issue #60 it was `SUBMIT_PCT`
  in `loop.py`, the share an idea needed to be judged), enforced by the loop and written on
  top of the agent's ledger. 90% means an MAE change below zero by about 0.8 times
  its margin of error at a 95% confidence level, in any units. In the first real batch 14 of 25
  ideas cleared it, and it stopped 10 ideas that were truly not better and 1 that was
  (finding 9). In simulation no gate from 50% to 95% did better (finding 11). Unproven with a
  real agent: revisit it once the full ledger has a few dozen judged ideas; it has 16.
- Near-misses: until issue #60 the brief (rule 2) let the agent try again, as it was, an
  idea thrown away under an older as-of date, and the retry counted as a try. Rules 2 and 3
  are gone (ADR 0005): no turn is thrown away now, and the brief tells the agent not to undo
  a thrown-away challenger's changes one by one. In simulation a retry was
  about as likely to be a false positive as a new idea (finding 8). Unproven with a real agent:
  whether it picks turn 3's idea up again after an advance (under 2026-07 its win share on the
  practice period is 95.17%). Never bundle near-misses and re-test them on the same validation
  months.
- The TEPCO task (`tasks/tepco`) has had two batches, turns 1 to 40 (finding 10), and was
  then reset to its baseline on 2026-12-10. Starting another is Hank's decision. Undecided
  or unproven:
  - How fast to spend its 12 unspent months (2025-12 to 2026-11, `tasks/tepco/README.md`):
    how many ideas to judge before each `advance --to`, and how many months each moves.
    The more ideas judged for each month moved, the higher the confidence level settles.
  - Whether 12 months of validation are enough. For an MAE change of about -0.04 GW they are not
    (finding 10), and the store has too few months for a period long enough to certify it. A
    judge that is safe on linked weeks needs about -0.28 GW with 24 months (finding 14).
  - Whether the confidence level is too strict. Finding 10: a lower one would have kept one
    more idea at most, worth about 0.04 GW. Decide a rule by simulation, not by picking one
    that keeps a known near-miss: that would choose the rule on the validation period.
  - The agent submits only when its practice win share reaches the judge's confidence level,
    which the brief does not ask (finding 10). The record backs it on three cases. Unproven
    whether ideas that win 90% to 99% on practice ever clear the judge.
  - Whether its ledgers and history go into git once a batch has run. The town's do, and
    this repo is public.
  - TEPCO's and the Cabinet Office's terms of use have not been read.
- The judge on linked weeks (finding 14, issue #86). On TEPCO one week's difference between two
  models says something about the next weeks', and with weeks linked that way today's judge
  keeps models that are no better 25% of the time on the 1st try, not 5%. A t-test on 6 equal
  blocks with 24 months of validation was safe in simulation. Undecided: where the 12 extra
  months come from in each task (on TEPCO the training period can probably spare them, but under
  the as-of date 2025-11 the validation period would take in today's practice period, finding
  15), and what replaces the win share in a confirmation. Start no
  TEPCO batch or confirmation until the judge is changed. Not examined: the practice gate,
  which resamples single weeks too.
- The reveal lag (issue #28) is not fixed for a ledger. The period lengths are: the loop
  refuses to run if they change under a ledger that has rows. A reveal lag changed by hand
  in `task.toml` is not refused, and the rows before and after would be measured under
  different rules. It has not been seen to go wrong.
- Port the judge to the real load-forecasting data. For racing, score by log loss against the
  market's odds rather than by ROI.
- Nothing stops an advance during a batch; add a guard only if it goes wrong.
- Finding 11's recommendation is not in production: 36 months of practice, and a reset of the
  challenger after a thrown-away confirmation. Undecided or unproven:
  - Whether to lengthen each task's `practice_months`. A ledger's lengths are fixed until
    `reset`, and TEPCO has too few months for 36.
  - Whether to build the reset. At 36 months it changed 1 of 20 simulated runs. Build it if a
    real challenger is seen to keep failing confirmation.
  - Whether longer practice without the reset passes a final check. It has had none.
  - Whether more than 36 months helps, and how far back practice may go on real data that
    drifts. The town never changes, so it cannot say.
- Finding 12 recommends no change to the validation length. Undecided or unproven:
  - Whether a longer validation period frees a real loop whose challengers keep being thrown
    away. In simulation it left no run stuck. Try it only if that is seen.
  - When to confirm with a real agent. In simulation every 50 and every 100 turns did equally
    well, and no schedule has had a final check.
  - Whether a practice-only trigger (for example, a large enough practice MAE change) beats a
    schedule. Not simulated. It would have little to add if the timing matters as little as it
    did between 50 and 100 turns.
- Not built (ADR 0005), because confirmation is started by hand and neither failure has
  been seen: refusing a challenger that is nearly, not exactly, the same as one already
  judged on the same validation months, and refusing confirmations that test a thrown-away
  challenger with one piece removed at a time. Add them if either happens.
- `reset` deletes the ledger, and with it every try: the record of how often the validation
  period has been exposed. That breaks ADR 0005's rule that exposure is never erased, and it
  has already happened once. The TEPCO task was reset on 2026-12-10, and its saved ledger
  (`scratch/2026-12-10-tepco-record-before-reset/`) holds 14 tries, 12 of them under the
  as-of date 2025-11, which is its as-of date again. Undecided: whether `reset` should add a
  row instead of deleting the ledger, which would fix the period lengths for a task's whole
  life and need tries to fade whichever way the as-of date moves, and whether to put TEPCO's
  record back before its next batch.
- The confirmation's confidence level, 1 - 5% / (try count + 1) with tries fading after an
  advance, is provisional. Whether it still holds when the same validation data is reused
  adaptively without end is an open research question (ADR 0005).
- The 60-line limit on `model.py` was removed (ADR 0005); the brief still prefers the
  simpler of two models that score about the same. Stronger controls on a model's
  complexity are not designed.
- `tasks/town/scripts/loop_sim.py`'s random agent submits every idea that looks better on its practice period:
  it has no practice gate, as the loop had (`SUBMIT_PCT`) before issue #60. So about 200 of its 300 ideas are judged, far more than the real
  loop would judge, and its try counts run higher than a real ledger's will.
