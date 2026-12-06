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
- The TEPCO task (`tasks/tepco`) has its settings, with a reveal lag of 2, and its data
  store. Before the loop runs on it, it needs a brief, a baseline and an as-of date.
  TEPCO's and the Cabinet Office's terms of use have not been read.
- The reveal lag (issue #28) leaves two things open. Neither has been seen to go wrong.
  - It is not fixed for a ledger. The period lengths are: the loop refuses to run if they
    change under a ledger that has rows. A reveal lag changed by hand in `task.toml` is
    not refused, and the rows before and after would be measured under different rules.
  - Under a lag above 1, the newest days before a scored period are in the model sandbox's
    month folders, and the runner holds them back, not the judge. A model that reads
    `/data` itself, which the brief forbids, would find them: under a lag of 2, one day's
    answer, a day early, for the first of the period's days. Every later held-back day is
    kept out of the sandbox by the judge.
- Port the judge to the real load-forecasting data. For racing, score by log loss against the
  market's odds rather than by ROI.
- Nothing stops an advance during a batch; add a guard only if it goes wrong.
- `tasks/town/scripts/loop_sim.py`'s robot submits every idea that looks better on its practice period:
  it has no `SUBMIT_PCT`. So about 200 of its 300 ideas are judged, far more than the real
  loop would judge, and its try counts run higher than a real ledger's will.
