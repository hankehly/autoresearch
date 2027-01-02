---
status: accepted
---

# No code the judge runs is in the agent's folder

The agent scores its own ideas with `agent/practice.py`, which walks the practice period and
draws bootstrap resamples of its weeks the way the judge does on the validation period.
Those two rules are written twice: once in `judge/judge.py`, and once, typed out again, in
`practice.py`. We decided to keep the second copy rather than put the rules in one file that
both the judge and the agent use, so that one line stays true and easy to check: nothing the
judge runs is ever in the agent's folder.

Example: the bootstrap resampling is three short functions, `weeks()`, `re_deals()` and
`win_share()`, in `practice.py`, and the same rule again in `judge.py`. Since issue #32 the
judge's third function is in two parts, `resampled_mae_changes()` and `win_share()`, because the
margin of error reads the same bootstrap resamples. The agent's copy gets no margin of error
and was left as it was. Five tests score the same models both ways and compare the numbers
(two in `tests/test_loop.py`, one in `tests/test_as_of.py` after an advance, and two in
`tests/test_settings.py` under settings other than the town's: other period lengths, and a
reveal lag of 2), so a copy that drifts fails a test.

Since issue #86 only the practice period is resampled. The verdict on the validation period is a
t-test that exists in `judge.py` alone (ADR 0006), so the copy is of the practice measurement.

## Considered options

- **One shared file, copied into the agent's folder each turn.** The walk and the bootstrap
  resampling would be written once. The agent would read nothing it cannot read today, and it could
  not change the judge's copy. But a later edit to that file, made for the judge's sake,
  would reach the agent's folder without anyone deciding that it should. Agents cheat far
  more often when they can read the scoring code (`docs/research.md`, pitfall 3), so what
  the agent can read should change only on purpose.
- **Keep the copy, and keep it in step with tests.** Chosen. The cost is about 40 lines
  written twice and a comment in each file that says to change them together.

## Consequences

- A change to the walk or the bootstrap resampling is made in two places: `judge/judge.py` (with
  `docker/model-sandbox/runner.py`) and `agent/practice.py`. The tests above fail if only one
  is changed.
- The task's settings reach `practice.py` as values, never as code: each turn the loop
  writes the four it needs (the target column, the unit, the practice period's length and
  the reveal lag) into the workspace as `settings.json`, and `practice.py` reads them. The agent may change
  that file, but nothing recorded depends on it. Until tasks had settings files (issue #31),
  the practice period's length was typed into both files (`PRACTICE_MONTHS`) for the same
  reason.
- Code that never reaches the agent's folder has no such limit.
  `tasks/town/scripts/loop_sim.py` calls the judge's own period rule, bootstrap resampling
  and confidence level. It keeps a walk of its own only because it scores settings in bulk,
  not a `model.py`.
- `check.py` in the agent's folder, a crash check on the newest two months, was deleted on
  2026-12-01.
  `practice.py` runs the same model on those two months and ten more, and stops with the
  model's own error, so it is the crash check too. On the town's data `check.py` saved under
  a tenth of a second. If a practice run on real data takes minutes, a quick crash check
  may be worth having again.
