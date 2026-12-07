# Open threads

What is undecided or unproven. The findings cited by number are in `docs/findings.md`.

- The judge's limit (finding 9): under as-of date 2025-12 it can certify no gain that is
  left in this town. Measure the smallest gain a judge can certify before running batches,
  here and on the real data, and try a longer validation period: the pretend future has
  the months, after an advance. Since issue #32 the loop prints and records each judged
  idea's margin of error, which is that measurement for one idea at its own bar. The
  town's ledger has none yet: its 16 judged rows were written before. Unproven: how many
  judged ideas it takes before the margins in a ledger say whether a validation period is
  long enough, since a margin read off one period is rough itself.
- Practice-period bundles: the agent already submits them without being asked (finding 9),
  and the best one (turn 33) holds turn 3's real gain and was still thrown away. Open: no
  rule says how a bundle of pieces that were each judged alone should count as a try.
- The agent's ledger shows practice numbers and verdicts only (issue #1). Practice numbers
  do steer the agent, and they run high (finding 9). What still leaks is one fact per judged
  idea, whether it cleared the bar, and the agent uses it: it held back four ideas as
  near-copies of thrown-away ones.
- An idea is judged only if it wins at least 90% of practice reshuffles: `SUBMIT_PCT` in
  `loop.py`, enforced by the loop and written on top of the agent's ledger, where step 4 of
  program.md points. 90% means a gain of about 0.8 times its margin of error at a 95% bar,
  in any units. In the first real batch 14 of 25 ideas cleared it, and it stopped 10 ideas
  that were truly not better and 1 that was (finding 9). Revisit it once the full ledger
  has a few dozen judged ideas; it has 16.
- Near-misses: the brief (rule 2) now lets the agent try again, as it was, an idea thrown
  away under an older as-of date, and the retry counts as a try. In simulation a retry was
  about as likely to be a false positive as a new idea (finding 8). Unproven with a real agent:
  whether it picks turn 3's idea up again after an advance (under 2026-07 it wins 95.17% of
  practice reshuffles). Never bundle near-misses and re-test them on the same validation
  months.
- The TEPCO task (`tasks/tepco`) is ready for its first turn, and no batch has been run on
  it: starting one is Hank's decision. Undecided or unproven:
  - How fast to spend its 12 unspent months (2025-12 to 2026-11, `tasks/tepco/README.md`):
    how many ideas to judge before each `advance --to`, and how many months each moves.
    The more ideas judged for each month moved, the higher the bar settles.
  - Whether 12 months of validation are enough. The first short batch's margins of error
    in the full ledger will say. If not: `reset`, longer lengths, start again. A daily
    peak is one hour's value, so it may move more by chance than the town's daily total.
  - Whether its ledgers and history go into git once a batch has run. The town's do, and
    this repo is public.
  - The brief's four ideas were written when the task was set up, and no agent has read
    the brief yet.
  - TEPCO's and the Cabinet Office's terms of use have not been read.
- The reveal lag (issue #28) is not fixed for a ledger. The period lengths are: the loop
  refuses to run if they change under a ledger that has rows. A reveal lag changed by hand
  in `task.toml` is not refused, and the rows before and after would be measured under
  different rules. It has not been seen to go wrong.
- Port the judge to the real load-forecasting data. For racing, score by log loss against the
  market's odds rather than by ROI.
- Nothing stops an advance during a batch; add a guard only if it goes wrong.
- `tasks/town/scripts/loop_sim.py`'s robot submits every idea that looks better on its practice period:
  it has no `SUBMIT_PCT`. So about 200 of its 300 ideas are judged, far more than the real
  loop would judge, and its try counts run higher than a real ledger's will.
