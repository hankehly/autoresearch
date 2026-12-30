# What we learned

The project started in a Claude chat (2026-11-05 to 2026-11-08). These findings carry
over what was learned there and in the work since (through 2026-12-07, finding 10).
Other files cite them by number.

Numbers are in MWh per day, except finding 10's, which are in GW (the TEPCO task). A margin
of error here is at a 95% confidence level unless another confidence level is named, and it
is 1.645 times the standard deviation of a measured MAE change. An MAE change is the idea's
MAE minus the champion's, so below zero is better. For example, an MAE change whose
standard deviation is 0.039 has a margin of error of 0.064: the idea reaches a win share of
95% when its MAE change is below -0.064. Until 2026-12-05 these
findings gave the standard deviation itself, so dividing a margin of error by 1.645 gives
the older number back.

1. Run 1, old rules (the agent had the scored year; a fixed 95% confidence level, with bootstrap
   resamples of single days): it found
   weekday effects and temperature. In one turn the agent tried 7 thresholds on the scored
   year and submitted the best; it looked better there and worse on the holdout, and the keep
   rule threw it out.
2. Simulated 300-idea batches (half setting tweaks, half pure-noise inputs), old rules: about
   9 false positives kept per batch; the ledger claimed an MAE change of -0.45 while the truth
   was -0.22, and real progress stopped after about 30 ideas. From an already-optimal model:
   12 noise inputs kept, ledger -0.21, truth +0.03. Hiding the scored year cut false
   positives to under 1 per batch; adding the multiple-testing correction made it 0 (ledger
   -0.24, truth -0.20), at a small cost: the true MAE fell a little less.
3. Neighbouring days are only weakly linked in this town (about +0.1), so bootstrap
   resampling whole weeks barely matters here. It is kept for real data (weather spells,
   same-day race conditions).
4. Run 2, new rules (turns 1 to 8 in the ledger and history): turn 1 went straight to a weekday
   plus heating/cooling regression (validation 2.92, holdout 2.75), and the next 5 ideas judged
   (turns 2 to 6) were thrown away. Checked on 50 parallel towns, turns 2, 4 and 5 were truly
   no better, but turn 3 (add yesterday's temperatures) was truly better by 0.039, while one
   scored year's margin of error was 0.081. Turn 6 was truly no better too (finding 9).
   A small validation set cannot detect small drops in MAE.
5. The margin of error shrinks with the square root of the size of the scored set. A
   pure-noise input (best of 7) clears the old rule 11% / 5% / 0% of the time with 1 / 10 /
   100 scored years. That is why Karpathy's autoresearch (about 21 million scored tokens)
   gets away without these guards, and why a year of races (about 3,450 JRA races; a margin
   of error of about 8 points of ROI at odds of 10) needs them more.
6. Bundles: ten real small changes (each an MAE change of -0.018 against a margin of error
   of 0.035; alone, one reaches the confidence level 20% of the time) add up to -0.181 against
   0.109 (reaches it 89% of the time), because MAE changes add while the margin of error
   grows only with the square root. Ten noise inputs that came close to being kept, picked on
   the scored year and bundled, reached the confidence level 45% of the time while truly 0.025
   worse; picked on the practice year, 0%.
   Pick the pieces on data the final test doesn't use.
7. Before the sandboxes, the judge ran `model.py` in its own process, next to the answers. A
   6-line model that read today's load from the judge's loop variable was kept as the 6th
   idea (win share 100%; validation 2.14 and holdout 2.06 with noise added, 0.00 without),
   and it passed `check.py`. The holdout agreed, so every statistical guard failed at once.
   Isolation, not statistics, stops this; the model sandbox now makes it crash
   (`tests/test_sandboxes.py`).
8. What a try counts after an advance (`tasks/town/scripts/loop_sim.py advance`: the same 300 ideas in
   one batch, and in 12 batches of 25 with a one-month advance between them; 30 runs, each
   judged on a town of its own). Each cell: from turn 2's model / from an already-optimal
   one. From turn 2's model a false positive is a kept change that did not make the true
   MAE smaller. From the already-optimal model every kept change counts as one.

   | 300 ideas | False positives per run | The same with retries | Ledger MAE change | True MAE change | Confidence level after the 300 ideas |
   |---|---|---|---|---|---|
   | One batch, no advance | 0.07 / 0.10 | | -0.15 / 0 | -0.13 / 0 | 99.97% |
   | 12 batches, keep the count | 0.10 / 0.03 | 0.07 / 0.07 | -0.22 / 0 | -0.18 / 0 | 99.98% |
   | 12 batches, reset the count | 0.60 / 0.60 | 0.43 / 0.53 | -0.25 / -0.01 | -0.21 / 0 | 99.70% |
   | 12 batches, tries fade (the loop's rule) | 0.10 / 0.03 | 0.10 / 0.07 | -0.22 / 0 | -0.18 / 0 | 99.95% |

   MAE changes and confidence levels are without retries. A retry tries again, as it
   was, an idea thrown away under an older as-of date: 3 turns in 10 after each advance,
   the idea picked at random.
   - Fading kept about one false positive in ten runs: far under one per 300 ideas, and
     about as many as never forgetting a try. It kept one more in the 120 runs of each: an
     idea with a win share of 99.94%, enough as number 74 (confidence level 99.93%) and not
     as number 103 (99.95%).
   - Resetting kept one false positive in about every two runs, several times as many, for a
     true MAE a little lower (by 0.03; the gap's margin of error is 0.023).
   - A retry can be a false positive like any other try, and is about as likely to be one as
     a new idea. Over 200 runs of the two fading rows (`SEEDS = 200`): 14 false positives
     with retries and 15 without from turn 2's model, 27 and 21 from the already-optimal one
     (0.03 more per run, a gap no bigger than its margin of error, 0.03). Retries were 27%
     of the turns and 10 of the 41 false positives. One of the 10 was judged three times:
     its win share was 80%, then 99.44%, then 99.92%, against a confidence level of 99.89%,
     as the validation period moved on a month each time. For that idea, a retry after a
     one-month advance was far from the same test again.
   - Why: each judged idea may be a false positive with a chance of at most
     5% / (try count + 1). With about 17 ideas judged in each batch, those chances add up
     over the 12 batches to 0.30 with a kept count, 0.33 with fading and 2.1 with a reset.
     The measured counts are a third of that or less, in the same order, as expected when a
     made-up input truly hurts a little.
   - In the first year fading and keeping the count are nearly the same rule, because new
     tries arrive faster than old ones fade. They part later: at this pace the fading count
     levels off near 100 (a confidence level of 99.95%, and by the same sum at most 0.1
     false positives a year), a kept count grows for good, and when the research pauses the
     confidence level under fading comes back down. The gap is wider at a slower pace: with
     3 ideas judged for each one-month advance, the fading count levels off at 20 (99.76%),
     where a kept count reaches 108 in three years (99.95%).
   - The same 300 ideas lowered the true MAE more over 12 batches than in one (-0.18 against
     -0.13; the gap's margin of error is 0.028). In one batch every idea meets the same
     validation months: in 9 of the 30 single batches nothing was kept, against 1 with
     advances. (Truth is measured on the months of each run's last as-of date, so on later
     months for the 12 batches. That moves it little: the ideas kept on the first batch, the
     same in both, measure -0.087 on the earlier months and -0.089 on the later ones.)
   - Two checks were made once, with throwaway scripts that are not in this repo (the pull
     request for issue #5 has the numbers). Judged on the real town alone, the false
     positives were alike (fading 0 to 0.07, keeping 0 to 0.07, resetting 0.27 to 0.70), but
     the single batch reduced the MAE more than the 12 batches (-0.19 against -0.14): every run met
     the same validation months, which is why each run now gets its own town. And when the
     random agent retried the same few ideas after every advance, up to 12 times in the year,
     fading kept 0.07 / 0.10 false positives per run.
9. The first batch with a real agent under these rules (turns 9 to 33, on 2026-11-24, as-of
   date 2025-12; about 10 minutes and $1.28): 10 ideas judged, none kept. Each idea was
   then measured against the champion on 100 parallel towns, which gives its true MAE
   change to about 0.003. "Truly better" means a true MAE change clearly below zero.

   | Turns 9 to 33 | Truly better | Not better |
   |---|---|---|
   | Judged and thrown away | 9 | 1 |
   | Cleared the practice gate, but the agent chose not to submit | 4 | 0 |
   | Under the 90% practice gate | 1 | 10 |
   | Kept | 0 | 0 |

   - The judge kept no false positive and no truly better idea. Of turns 2 to 6, judged
     before the practice gate existed, one was truly better (turn 3) and four were not; all
     five were thrown away.
   - The truly better ideas are three pieces and their bundles, and each is small against
     the champion's MAE of 2.9:

     | Piece | Turns | True MAE change | One validation year's margin of error | Drop in MAE / margin |
     |---|---|---|---|---|
     | Temperature of the last 1 to 7 days | 3, 12, 16, 17 | -0.025 to -0.040 | 0.046 to 0.056 | 0.5 to 0.7 |
     | The recipe's own thresholds, 16C and 22C | 31 | -0.017 | 0.048 | 0.4 |
     | Monday to Friday pooled into one level | 19 | -0.008 | 0.018 | 0.4 |
     | All three together | 33 | -0.063 | 0.064 | 1.0 |

   - Why none was kept: at a confidence level of 99.7% the margin of error is about 1.7
     times as wide as at 95%. So an idea reaches a confidence level of 99.7% when its drop in
     MAE is about 1.7 times the margin in the table, and the best ratio here is 1.0.
     On 200 towns, turn 33 would reach a 95% confidence level in 48% of them and the 99.71%
     confidence level in 15%; turn 19 in 12% and 1%. (These shares use a normal
     approximation of the bootstrap resamples of weeks.) "Thrown away" means "not
     proven on one validation year", not "wrong".
   - Under this as-of date the judge can no longer keep the data's own recipe. Scored as the
     next idea, `tasks/town/scripts/answer_key.py` reaches a win share of 97.89% (MAE 2.830
     against 2.915): enough for the 1st or 2nd idea judged, and for none after. Most of that
     gap of 0.085 comes from this one validation year. On parallel towns the recipe truly
     beats the champion by 0.017, and turn 33 beats the recipe: fitted numbers and lagged
     temperatures make up for part of the forecast's error.
   - The practice gate and the agent's own judgement filtered well: 10 of the 11 ideas the
     gate stopped were truly not better, and 9 of the 10 that reached the judge were truly
     better. The four the agent held back were truly better too; it called them near-copies
     of ideas the judge had thrown away, which they were.
   - Practice numbers steer the agent (every lesson cites them), and they run high. Turn
     33's MAE change on practice (-0.251) is four times its true MAE change. Turn 16's
     win share was 99.99% on practice and 29.94% on validation.
   - The agent bundles without being asked: turns 20, 21, 24, 25, 29, 30, 32 and 33 each
     combine pieces that helped on practice. Each bundle that was submitted was a try on
     the same validation months.
   - Methods that are strong on real load data were truly worse here, because the recipe
     has no such effect: holidays treated like Sundays (turn 26, 0.278 worse), a correction
     from the last 7 or 14 days' errors (turn 15, 0.045 worse), a linear trend (turn 23,
     0.009 worse). The gate stopped all three. This project's verdict on a method says nothing
     about that method on real data. What carries over is the judge's limit.
   - That limit, for the real data: before running batches, measure the smallest drop in MAE
     the judge can certify. Here it is 1% to 4% of the champion's MAE, depending on how much an idea
     changes the predictions. The margin of error shrinks with the square root of the
     validation period's length (finding 5), so three years in place of one would lift turn
     33's ratio from 1.0 to about 1.7. That is worked out, not simulated.
   - The parallel towns were scored with a throwaway script that is not in this repo (the
     pull request for this finding has every turn's numbers). On the real town it gives
     the judge's own validation MAEs for the six models checked.
10. The TEPCO task's first two batches (turns 1 to 40, on 2026-12-07; about 15 minutes and
    $1.59 in all). Batch 1 ran under the as-of date 2025-11. Then `advance --to 2026-02`
    moved it 3 months, and batch 2 ran under 2026-02. Numbers are in GW, and each margin of
    error is at the idea's own confidence level, as the full ledger records it. The record
    was `tasks/tepco/state/ledger.tsv`, which is not in git (`docs/open-threads.md`). The
    task was reset on 2026-12-10, and the record, with each turn's model and reply and turn
    12's champion, was copied first to `scratch/2026-12-10-tepco-record-before-reset/`. The
    runs' output is in `scratch/2026-12-07-tepco-first-batch/` and
    `scratch/2026-12-07-tepco-second-batch/`.

    | | Batch 1 (2025-11) | Batch 2 (2026-02) |
    |---|---|---|
    | Kept | 2 (turns 1 and 12) | 0 |
    | Judged and thrown away | 10 | 2 (turns 34 and 40) |
    | Cleared the 90% practice gate, but the agent chose not to submit | 3 | 10 |
    | Under the 90% practice gate | 5 | 8 |
    | Try count at the end | 12.00 | 11.00 |
    | Cost | $0.68 | $0.91 |

    - The champion's validation MAE fell from 3.759 (the baseline) to 1.618: turn 1, a
      regression on the temperature forecast, the day of the week and holidays (MAE
      change -2.043 ± 0.383), then turn 12, the same regression fitted on the log of the
      peak (MAE change -0.099 ± 0.072). TEPCO's own forecast has an MAE of 0.398 on the
      same months.
    - The kept ideas' drops in MAE on practice carried over to validation, and the
      thrown-away ideas' did not:

      | Ideas judged | Practice MAE change | Validation MAE change |
      |---|---|---|
      | Turn 1 | -1.703 | -2.043 |
      | Turn 12 | -0.088 | -0.099 |
      | The 12 thrown away, on average | -0.162 | -0.019 |

      Four of them had a practice win share of at least 98.75% and lost or tied on
      validation: turn 3 (recent days weighted more in the fit), 10 (a fit that large errors
      pull on less), 14 (the last 7 days' average as an input) and 17 (a fit on the last 365
      days only, practice MAE change -0.252, validation MAE change +0.002 ± 0.045).
      Those are not unlucky validation draws: 0.252 is more than 5 times that margin. The
      ideas that reduced the practice MAE most were fit windows, recency weights and
      corrections from recent errors, which the agent's lessons say follow drift in demand
      levels, and the agent tuned their settings (windows, half-lives, weights) against
      practice.
    - One idea kept showing a small drop in MAE: correcting each prediction with recent
      errors (turns 2, 13, 15, 19, 20 and 40). All six judged versions reduced the validation
      MAE, by 0.037 to 0.065, and each drop was smaller than its margin of error (0.047
      to 0.123). The two
      validation periods share 9 of their 12 months (2024-09 to 2025-05), so the second
      batch's repeat is not an independent check. The drop is likely real, an MAE change of
      about -0.04, or 2.5% of the champion's MAE. That is below what a 12-month validation period
      can certify at these confidence levels.
    - A lower confidence level would have kept one more idea at most. By each idea's own numbers,
      against the champion it met:

      | Confidence level | At the 10th idea | Ideas kept beyond turns 1 and 12 |
      |---|---|---|
      | 1 - 5% / (try count + 1), the loop's | 99.5% | None |
      | 1 - 20% / (try count + 1) | 98.0% | Turn 15 (98.85%) |
      | 95%, fixed | 95% | Turn 15 |
      | 90%, fixed | 90% | Turns 13, 15, 20 and 40, all versions of the same idea |

      Keeping one would have changed the champion the later ones met. So the strict
      confidence level cost these batches about 0.04 at most. The practice-to-validation drop
      above cost more.
    - The confidence level steers the agent's submissions. The agent's ledger shows the
      judge's next confidence level on top (issue #1; during these batches the ledger and
      the brief called it the bar), and the brief said "Small tweaks rarely clear it, so aim
      for clear gains." The agent turned that into a rule of its own: submit only if the
      practice win share reaches the judge's confidence level, where the brief says 90%. Of
      the 13 ideas that cleared the 90% gate and were not submitted, nearly every lesson
      says so, for example turn 31: "won only 98.1% of reshuffles, again short of the 99.5%
      bar, so I'm not submitting it." (Its "reshuffles" are bootstrap resamples.) In batch 2
      that held back 10 of the 12 ideas that cleared the gate. The record so far backs the
      rule: each of the three judged ideas whose practice win share was under its confidence
      level was thrown away (turns 14, 34 and 40: 98.75%, 99.35% and 98.79% on practice,
      against 99.38%, 99.50% and 99.55%), and both kept ideas won at least 99.84% on
      practice. Three cases are few.
    - The advance did what it was for. The try count fell from 12.00 to 9.00 and the
      confidence level from 99.62% to 99.50%. On the new practice months the idea that came
      close to being kept won less often than before: a 365-day fit plus a correction from
      recent errors had a practice win share of 99.92% in batch 1 (turn 19), and the same
      with a window of 365 or 450 days had 70.88% to 90.99% in batch 2 (turns 21, 28 and 33).
      Part of its drop in practice MAE belonged to the old practice months.
