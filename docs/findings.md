# What we learned

The project started in a Claude chat (2026-11-05 to 2026-11-08). These findings carry
over what was learned there and in the work since (through 2027-01-02, finding 15).
Other files cite them by number.

Numbers are in MWh per day, except finding 10's, which are in GW (the TEPCO task). A margin
of error here is at a 95% confidence level unless another confidence level is named, and it
is 1.645 times the standard deviation of a measured MAE change. An MAE change is the idea's
MAE minus the champion's, so below zero is better. For example, an MAE change whose
standard deviation is 0.039 has a margin of error of 0.064: the idea reaches a win share of
95% when its MAE change is below -0.064. Until 2026-12-05 these
findings gave the standard deviation itself, so dividing a margin of error by 1.645 gives
the older number back. Finding 11 gives standard errors across seeds, and says so.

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
11. Which of the loop's settings gives a better final model (issue #71, run on 2026-12-30 to
    2027-01-01 with `tasks/town/scripts/research_sim.py` at commit `acd9014`; about 37 hours
    on a 10-core Mac). "Today's loop" is accumulation, a 90% practice gate and 12 months of
    practice. The recommendation is **36 months of practice, a 90% gate, and accumulation
    with reset**. Nearly all of the gain comes with the longer practice period alone, so
    lengthen practice first, and build the reset if a real loop is seen to get stuck. No
    production setting was changed.

    How it was measured: every setting ran for 1,000 turns with a confirmation every 50, on
    20 seeds, from a weak and a strong baseline. True MAE is measured on 100 parallel towns.
    Changes are paired by seed, with standard errors across the seeds in brackets. The
    decision rule was fixed before any run (`docs/how-it-works.md`, "Comparing settings").

    From the weak baseline, on the development bank. Practice and training are in months.
    Today's loop is the first row. Training length is not a setting (it is every month before
    practice), so rows with other than 24 are for reference:

    | Strategy | Gate | Practice / training | True MAE, turn 100 | True MAE, turn 1,000 | Change against today's loop | False positives, 40 runs | Verdict |
    |---|---|---|---|---|---|---|---|
    | Accumulation | 90% | 12 / 24 | 2.967 | 2.967 | | 0 | |
    | With reset | 90% | 12 / 24 | 2.948 | 2.880 | -0.087 (0.026) | 0 | Wins |
    | With reset | 50% | 12 / 24 | 2.972 | 2.915 | -0.052 (0.035) | 0 | Does not win |
    | With reset | 70% | 12 / 24 | 2.926 | 2.911 | -0.056 (0.029) | 0 | Does not win |
    | With reset | 80% | 12 / 24 | 2.945 | 2.897 | -0.070 (0.026) | 0 | Wins |
    | With reset | 95% | 12 / 24 | 2.957 | 2.887 | -0.080 (0.030) | 2 | Wins |
    | With reset | 90% | 24 / 24 | 2.889 | 2.871 | -0.096 (0.032) | 1 | Wins |
    | **With reset** | **90%** | **36 / 24** | **2.854** | **2.848** | **-0.119 (0.028)** | **1** | **Wins, the lowest that can be chosen** |
    | Accumulation | 90% | 36 / 24 | 2.854 | 2.854 | -0.113 (0.027) | 0 | Meets the rule, but run after the final check |
    | With reset | 90% | 12 / 36 | 2.918 | 2.860 | -0.107 (0.028) | 1 | Reference only |
    | With reset | 90% | 36 / 12 | 2.860 | 2.837 | -0.131 (0.029) | 1 | Reference only |
    | Direct (before #60) | 90% | 12 / 24 | 2.999 | 2.958 | -0.009 (0.034) | 6 | Reference only |

    - From the strong baseline no setting kept a change that was truly better. The largest
      difference from today's loop was +0.0003, so those runs show no harm and no help.
    - **The final check passed.** It ran once, on the verification bank, which had not been
      used before, and on seeds 20 to 39, used before only to try the commands (10 turns, on 5
      development towns). The recommended setting ended at 2.833 against today's 2.959: -0.126
      (0.031), better in 18 seeds, the same in 1 and worse in 1. From the strong baseline the
      difference was +0.0001 (0.0001). It kept 2 false positives in 40 runs, against 0.
    - **What each change adds.** At 36 months of practice the reset changed the final model's
      true MAE in 1 of 20 seeds. How the gain splits differs between the banks:

      | Step, weak baseline | Development bank | Verification bank |
      |---|---|---|
      | Add the reset, at 12 months | -0.087 (0.026) | -0.026 (0.016) |
      | Then 12 to 36 months of practice | -0.032 (0.019) | -0.100 (0.028) |
      | 12 to 36 months, without a reset | -0.113 (0.027) | Not run |
      | Add the reset, at 36 months | -0.006 (0.006) | Not run |

      The last two rows were added after the final check, so they explain the result and
      were not part of the choice. Longer practice without a reset has had no final check.
    - **Why both help.** With 12 months of practice the challenger gathers made-up inputs that
      looked good on practice by chance, and then fails every confirmation. Today's loop never
      improved the weak baseline in 9 of 20 seeds on the development bank. With a reset, with 36
      months, or with both, that was 1. On the verification bank it was 7 for today's loop, 5
      with a reset and 1 with both. The generalization gap at confirmations shows the cause
      (practice MAE change minus true MAE change, development bank; further below zero means
      practice promised more than was there):

      | Weak baseline | Practice MAE change | True MAE change | Generalization gap |
      |---|---|---|---|
      | Today's loop | -0.390 | -0.025 | -0.365 |
      | With reset, 12 months | -0.089 | -0.026 | -0.063 |
      | Accumulation, 36 months | -0.142 | -0.030 | -0.110 |
      | With reset, 36 months | -0.057 | -0.033 | -0.024 |

    - **Practice gate: keep one fixed value, 90%.** No other gate had a lower true MAE, though
      each is within 2 standard errors of 90%. A looser gate lets through more truly better
      ideas and many more truly worse ones: per run from the weak baseline, 47 and 378 at 50%,
      8 and 72 at 90%, 6 and 37 at 95%. Nothing here supports a different gate for each task.
      The gate is a rule of thumb, not a guarantee: at 90%, most ideas that pass it are truly
      worse, and the confirmation is what stops them.
    - **Practice length: up to 36 months, keeping at least 12 for training.** With a reset, 12
      to 36 months lowered the true MAE by 0.032 (0.019) on the development bank and 0.100
      (0.028) on the verification bank. More training gave no clear gain: -0.020 (0.016) with
      12 months of practice, +0.011 (0.006) with 36. Of the three ways to split 48 months, 36
      for practice and 12 for training did best, but not clearly. 36 was the longest tried.
      - What is traded: more practice months cover each season more often, so chance matters
        less. They leave fewer months to train on, and the oldest are further from today. Each
        practice evaluation also costs three times as much at 36 months as at 12.
      - The town never changes, so old months never mislead in it. On real data they can, so
        use fewer practice months after a known change.
      - TEPCO cannot have 36 yet. Its store starts at 2021-04, so under the as-of date 2025-11
        there are 38 months before validation: 36 of practice would leave 2 for training. 24
        would leave 14. At its newest month, 2026-11, there are 50, so 36 would leave 14, but
        that spends every month kept for advances. Its practice gains have also followed drift
        in demand (finding 10), which the town cannot test. The lengths are fixed once a ledger
        is started.
    - **The gain lasts, and long runs add little.** Over 5,000 turns (5 seeds, so no verdict)
      the lead from the weak baseline was -0.127 (0.062) at turn 1,000 and the same at 5,000.
      Neither loop kept anything after turn 250. In the 1,000-turn runs of the recommended
      setting, on both banks, 1 of the 45 kept changes from the weak baseline came later than
      that. Without a reset the challenger kept getting worse: at turn 5,000 it held over 100
      made-up inputs and was on average truly worse than the champion, from both baselines.
    - **What still holds it back is the validation period, not the try count.** From the weak
      baseline the recommended setting turned down 7.4 truly better challengers per run on the
      development bank, against 1.05 kept. Of those 147 false negatives only 8 had a win share
      of 95% or more, so even the lowest confidence level would have kept few of them. Half
      were truly better by 0.021 or less, which 12 months of validation cannot certify
      (findings 4 and 9).
    - What each run cost, per run from the weak baseline. Runtime is the median, is mostly the
      cost of measuring the truth, and is rough: other work shared the Mac.

      | 1,000 turns | Tries | False negatives at the gate | False negatives at confirmation | Model evaluations | Months scored | Runtime |
      |---|---|---|---|---|---|---|
      | Today's loop | 17.5 | 153 | 7.0 | 6,425 | 77,095 | 55 min |
      | With reset, 12 months | 19.8 | 139 | 3.8 | 6,399 | 76,783 | 14 min |
      | With reset, 36 months | 19.3 | 82 | 7.4 | 6,380 | 228,755 | 11 min |
      | Accumulation, 36 months | 16.0 | 77 | 6.1 | 6,377 | 228,821 | 37 min |

    - An idea that drops an input was tried in a probe first (500 turns, 3 seeds from each
      baseline) and left out: 0 of 90 drops passed the gate. An input that got in by looking
      good on the practice months looks like a loss when it is dropped on the same months.
    - Limits:
      - The random agent does not learn or plan, so this measures the loop, not the agent.
        A real agent may gather fewer useless inputs, and gain less from either change.
      - One setting was changed at a time. Other gates were not tried with 36 months, and other
        gates were tried only with a reset (Parts 2 and 3 were cut to that on 2026-12-30, after
        Part 1's result and before their own).
      - Several settings were compared and the lowest picked, so the development bank's
        numbers may flatter it. The final check is the number to quote.
      - A reset lets a validation verdict decide where exploration continues from, which
        today's loop never does.
      - The amounts in MWh belong to this town.

    The plan and the results are in issue #71's comments. The runs are in four folders of
    `scratch/` that are not in git (`2026-12-30-71-part-1/`, `2026-12-30-71-parts-2-3-reset/`,
    `2026-12-31-71-final-check/` and `2026-12-31-71-after-check/`). The same command at the same
    commit writes the same results. This one is the recommended setting's final check:

        uv run tasks/town/scripts/research_sim.py run --out FOLDER --bank verification \
            --strategies accumulation-with-reset --challenge-pct 90 --practice-months 36 \
            --first-seed 20 --seeds 20 --turns 1000

12. How often to confirm a challenger, and how long the validation period should be (issue
    #74, run on 2027-01-01 and 2027-01-02 with `tasks/town/scripts/research_sim.py` at commit
    `9fcfbac`; about 16 hours on a 10-core Mac). The answer is **no change recommended**: 12
    months of validation and a confirmation every 50 turns. A 36-month validation period
    passed the decision rule on the development bank and then failed its final check.

    How it was measured: as in finding 11, for 1,000 turns. The reference is finding 11's
    recommended setting (accumulation with reset, a 90% gate, 36 months of practice, 24 of
    training). Extra validation months were added to the data, so practice and training kept
    their lengths and moved to earlier months. True MAE is measured on the same 18 months in
    every run. The decision rule was fixed before any run (`docs/how-it-works.md`, "Comparing
    settings").

    From the weak baseline, on the development bank with 40 seeds (0 to 39). Changes are
    paired by seed, with standard errors in brackets:

    | Validation | A confirmation every | True MAE, turn 1,000 | Change against the reference | False positives, 80 runs | Verdict |
    |---|---|---|---|---|---|
    | 12 months | 10 turns | 2.884 | +0.045 (0.014) | 3 | Does not win |
    | 12 months | 50 turns | 2.838 | | 3 | Reference |
    | 12 months | 100 turns | 2.840 | +0.002 (0.007) | 1 | Does not win |
    | 12 months | 500 turns | 2.881 | +0.043 (0.017) | 0 | Does not win |
    | 24 months | 50 turns | 2.821 | -0.017 (0.013) | 0 | Does not win |
    | 36 months | 50 turns | 2.815 | -0.023 (0.011) | 0 | Wins, by 2.07 standard errors |

    From the strong baseline every setting, here and in the final check, was within 0.0001 of
    the reference.

    - **The final check failed.** It ran once, on the second verification bank, with 80 new
      seeds (120 to 199). 36 months of validation ended at 2.805 against the reference's
      2.819: -0.0146 (0.0084), 1.7 standard errors where the rule needs more than 2. It kept 2
      false positives in 160 runs, against 5. So a small gain is possible and not shown. It
      would be about 0.5% of the MAE, for 24 more months of data.
      - The number of seeds was raised from 40 to 80 after the main runs' results and before
        the check, because 40 would have passed a true change of -0.023 only about half the
        time.
    - **A longer period does make the judge miss less.** These are the confirmations of truly
      better challengers in the final check, from the weak baseline. One challenger can be
      confirmed more than once:

      | True improvement | 12 months: kept / tested | 36 months: kept / tested |
      |---|---|---|
      | Under 0.02 | 5 / 206 | 9 / 180 |
      | 0.02 to 0.05 | 1 / 204 | 13 / 69 |
      | 0.05 to 0.10 | 5 / 110 | 9 / 67 |
      | Over 0.10 | 79 / 166 | 90 / 90 |

    - **Most misses cost little in the end.** With 12 months, 16 of the 80 runs had an
      improvement of over 0.10 turned down at least once, and 13 of those 16 still ended more
      than 0.10 better than the weak baseline. The other 3 never kept anything in 1,000
      turns. With 36 months every run kept something. In the main runs that was 2 of 40 runs with 12 months,
      and none with 24 or 36. So what a longer period clearly buys is fewer stuck runs.
    - **Schedule: every 50 or 100 turns.** The two cannot be told apart, and 100 uses half the
      tries. This rests on the development bank only.
      - Every 10 turns used 63 tries a run, which raises the confidence level to 99.9%, and a
        reset after each thrown-away one leaves few turns for small gains to add up. Which of
        the two matters more was not tested.
      - Every 500 turns gives two chances in 1,000 turns. The first kept a change in 31 of 40
        runs and the second in 2. Every 100 turns kept one in 37 of 40 at its first.
    - **Later confirmations add little.** With a confirmation every 10 to 100 turns, 89% to 98%
      of the kept changes came by turn 250, at every validation length.
    - What each setting cost, per run from the weak baseline. The improvement is the drop in the
      champion's true MAE from the baseline's. Every setting made about 6,400 model evaluations,
      so improvement per evaluation ranks them as true MAE does:

      | Main runs | Tries | Improvement | Improvement per try | Improvement per 1,000 evaluations | False negatives at confirmation |
      |---|---|---|---|---|---|
      | Every 10 turns | 63.2 | 0.226 | 0.004 | 0.035 | 35.4 |
      | Every 50 turns (reference) | 19.3 | 0.272 | 0.014 | 0.043 | 6.6 |
      | Every 100 turns | 9.9 | 0.270 | 0.027 | 0.042 | 2.1 |
      | Every 500 turns | 2.0 | 0.229 | 0.114 | 0.036 | 0.4 |
      | 24 months of validation | 19.2 | 0.289 | 0.015 | 0.045 | 6.4 |
      | 36 months of validation | 19.0 | 0.295 | 0.016 | 0.046 | 3.7 |

      Improvement per try is highest with the fewest tries, and that setting's final model is
      among the worst, so it is not a number to aim for.
    - **What to do on a task:**

      | Question | Rule of thumb |
      |---|---|
      | How long should validation be? | 12 months |
      | When is longer worth trying? | When a real loop's challengers keep being thrown away, and the store can add the months without cutting practice or training |
      | How often to confirm? | After 50 to 100 turns of exploring, by hand |

      TEPCO has 56 months under the as-of date 2025-11, so 36 of validation and 6 of holdout
      would leave 14 for practice and training together. Nothing here supports that.
    - Limits:
      - The random agent does not learn or plan. A real one may find good changes in fewer
        turns, so the schedule's numbers carry over less well than their order.
      - A longer validation period also moves practice and training to other months, so the
        runs differ in more than what the judge sees.
      - Only these schedules and lengths were tried, and only with 36 months of practice. With
        12, where the challenger gathers more made-up inputs (finding 11), they may matter more.
      - Confirming on a practice-only trigger in place of a schedule was not tried: the
        simulator cannot do it.
      - The town never changes, and the amounts in MWh belong to it.

    The plan and the results are in issue #74. The runs are in two folders of `scratch/` that
    are not in git (`2027-01-01-74-main-runs/` and `2027-01-01-74-final-check/`). The same
    command at the same commit writes the same results. This one is half of the final check's
    36-month setting; the other half starts at seed 160:

        uv run tasks/town/scripts/research_sim.py run --out FOLDER --bank verification-2 \
            --strategies accumulation-with-reset --practice-months 36 --validation-months 36 \
            --first-seed 120 --seeds 40 --turns 1000

13. How small a drop in MAE a judge can reliably detect, known before any try is spent
    (issue #75, run on 2027-01-02 with `tasks/town/scripts/detect_sim.py` at commit
    `761383c`; about 2 minutes on a 10-core Mac). The **smallest detectable improvement** is the true drop in MAE that the
    judge keeps 80% of the time. `detect.py` estimates it from the practice period alone, and
    the estimate is right in the town. On the TEPCO task the same work found a likely fault:
    **there one week's result carries over to the next, and the judge's bootstrap assumes it
    does not.**

    How it was measured: 12 pairs of models whose true MAE changes run from -0.02 to -0.33,
    each judged on 1,000 made-up towns, with 12, 24 and 36 months of validation, as the 1st,
    10th and 20th try (9 cells). The checks were fixed in the issue before any run. The
    estimate is the standard deviation of the practice MAE change over the judge's bootstrap
    resamples, scaled by the square root of the lengths, times (the confidence level's z +
    0.84). For a standard deviation of 0.049 and a 1st try that is 0.049 x (1.645 + 0.84) =
    0.12.

    | Check, over the 12 pairs | Needed in every cell | Worst cell |
    |---|---|---|
    | The median of estimate / measured answer | 0.8 to 1.25 | 0.98 |
    | Single-town estimates within a third of the answer | At least 80% | 92% |
    | False positives with no true change | At most 1.5 times the nominal rate | 1.1 times |

    The smallest detectable improvement in the town, in MWh: the middle pair, and the lowest
    and highest pair in brackets. The size depends as much on the two models as on the
    validation period:

    | Validation | 1st try | 10th try | 20th try |
    |---|---|---|---|
    | 12 months | 0.114 (0.055 to 0.204) | 0.160 (0.079 to 0.282) | 0.171 (0.084 to 0.301) |
    | 24 months | 0.082 (0.040 to 0.147) | 0.114 (0.056 to 0.203) | 0.121 (0.060 to 0.216) |
    | 36 months | 0.067 (0.032 to 0.123) | 0.092 (0.045 to 0.167) | 0.098 (0.048 to 0.177) |

    The share of true drops kept, averaged over the pairs, with 12 months:

    | True drop in MAE | 1st try | 10th try | 20th try |
    |---|---|---|---|
    | 0.02 | 13% | 2% | 1% |
    | 0.05 | 38% | 15% | 11% |
    | 0.10 | 70% | 48% | 43% |
    | 0.15 | 87% | 70% | 65% |
    | 0.20 | 95% | 84% | 81% |
    | 0.30 | 100% | 97% | 96% |

    - **On the TEPCO task**, from its practice period only (2023-06 to 2024-05), turn 12's
      champion (practice MAE 1.808) against each of the 28 models saved after it. The middle
      of the 28, in GW, and as a share of the champion's MAE:

      | Validation | 1st try | 10th try | 20th try |
      |---|---|---|---|
      | 12 months | 0.159 (9%) | 0.218 (12%) | 0.233 (13%) |
      | 24 months | 0.112 (6%) | 0.154 (9%) | 0.165 (9%) |
      | 36 months | 0.092 (5%) | 0.126 (7%) | 0.134 (7%) |

      So its 12 months usually miss a drop of a few percent, as finding 10 saw. **These sizes
      are too small themselves**, for the reason below. Finding 14 corrects them: a judge that
      is safe on linked weeks needs a drop of about 16% on the 1st try.
    - **TEPCO's weeks are linked.** The correlation between one week's average difference and
      the next one's was 0.30 for the middle of the 28 models, and above 0.1 for all of them.
      In the town it is 0.02. With made-up differences linked that way, and 12 months of
      validation, the judge kept models that were no better this often:

      | Correlation between weeks | 1st try (nominal 5%) | 10th try (0.5%) | 20th try (0.25%) | Estimate / measured answer |
      |---|---|---|---|---|
      | 0 | 5.2% | 0.6% | 0.3% | 0.99 |
      | 0.1 | 7.6% | 1.4% | 0.8% | 0.95 to 0.96 |
      | 0.2 | 9.6% | 2.0% | 1.4% | 0.92 to 0.94 |
      | 0.3 | 12.3% | 3.7% | 2.6% | 0.89 to 0.92 |
      | 0.5 | 17.8% | 7.7% | 6.1% | 0.79 to 0.84 |

      Longer validation does not help: 24 and 36 months gave nearly the same rates. Linked
      weeks hold less evidence than the same number of separate ones, and resampling single
      weeks does not see that.
    - **How sure this is.** It is a warning and not a proof. The 28 comparisons share one
      champion and one year, so they are not 28 pieces of evidence, and a correlation over 52
      weeks is rough by about 0.3 either way. It shows no past verdict to be wrong. It may also
      be worse than the table: on the same practice year, resampling blocks of 2, 4 and 8 weeks
      made the middle standard deviation 1.2, 1.4 and 1.8 times as large, where a correlation
      of 0.3 that fades week by week could make it at most 1.36 times. Eight-week blocks are
      only 6 in a year, so that is rough too.
    - **What to do:** run `detect.py` before a batch, with two models that differ about as
      much as the ideas to come. The judge was changed for linked weeks since (finding 14,
      `docs/adr/0006`), and `detect.py` now estimates for the new one.
    - Limits:
      - The estimate is for one pair of models, and the next idea's may differ: among the
        town's pairs the size varied about 4 times.
      - Adding the same amount to every day's difference gives a pair its true changes. A real
        improvement may help on some days only.
      - It assumes the validation period is as noisy as the practice period.
      - The made-up linked weeks are one simple pattern. Real ones may fade more slowly:
        finding 14 shows that TEPCO's do, and that the false positives are then about twice
        the table's 12.3%.

    The same commands write the same results:

        uv run tasks/town/scripts/detect_sim.py --out FOLDER
        uv run detect.py CHAMPION.py OTHER.py --task tasks/tepco

    The full run, the TEPCO numbers and the scripts that made them are in
    `scratch/2027-01-02-75-detectable-change/`, which is not in git.

14. How to judge when weeks are linked (issue #84, run on 2027-01-02 with
    `tasks/town/scripts/linked_sim.py` at commit `403f144`; about 4 minutes on 6 cores).
    **With weeks linked as on TEPCO, today's judge keeps a model that is no better 25% of the
    time on the 1st try, not 5%. No method tried is safe with 12 months of validation. One is
    with 24: a t-test on 6 equal blocks of weeks.** The judge uses it since issue #86
    (`docs/adr/0006`). "Today's judge" below is the one before that.

    First, what TEPCO's link is. The models saved at turns 12 to 40 were measured on 2022-06 to
    2024-05, which are training and practice months only:

    - **It is mostly not the season.** A season would come back each year, and a full year of
      validation holds all of it, so it would not fool the judge. But the same week in the two
      years correlated only 0.05 for the middle of the 28 models. A few models that changed the
      temperature inputs are exceptions.
    - **It lasts for weeks.** With one year taken from the other, which removes the season, weeks
      1, 2, 3 and 4 apart correlated 0.35, 0.41, 0.32 and 0.19. That is slower than the fading
      pattern of finding 13.

    How the methods were compared: 100,000 made-up series of weekly differences between two
    equally good models for each link. The long link takes 60% of its variation from spells of 8
    weeks. Over 52 weeks it looks like TEPCO's: the correlations at 1 to 4 weeks apart add up to
    1.22, and TEPCO's to 1.23. The limits were fixed in the issue before the run, and Hank chose
    them: at most 1.5 times the nominal false-positive rate with no link or a short one (0.1 to
    0.3), and at most 2 times with the long one, on the 1st, 10th and 20th try.

    Times the nominal rate with the long link. The limit is 2:

    | Method | 12 months: 1st, 10th, 20th try | 24 months | 36 months | Safe? |
    |---|---|---|---|---|
    | Today's: bootstrap of single weeks | 4.9, 28.7, 49.3 | 4.8, 27.2, 46.6 | 4.8, 27.3, 46.4 | No |
    | Bootstrap of 4-week blocks | 3.2, 14.1, 23.0 | 2.9, 10.9, 16.5 | 2.9, 10.2, 15.3 | No |
    | Bootstrap of 8-week blocks | 2.7, 12.3, 21.3 | 2.2, 6.8, 10.3 | 2.0, 5.4, 7.5 | No |
    | t-test on 4-week blocks | 2.7, 7.4, 10.0 | 2.6, 7.7, 10.6 | 2.7, 8.0, 11.0 | No |
    | t-test on 8-week blocks | 1.5, 2.02, 2.11 | 1.7, 2.7, 3.1 | 1.7, 2.8, 3.2 | No |
    | Margin widened by the measured link | 2.6, 10.2, 16.1 | 2.1, 6.1, 8.8 | 2.0, 4.9, 6.8 | No |
    | t-test on 6 equal blocks | 1.5, 2.02, 2.11 | 1.2, 1.4, 1.4 | 1.2, 1.2, 1.3 | From 24 months |

    - **Why 6 blocks work.** A block must be much longer than a spell. Six blocks of a longer
      period are longer blocks: about 9 weeks at 12 months, and 17 at 24. Blocks of a fixed
      length stay too short, so more months do not make them safe. The t-test matters too: with few
      blocks a bootstrap is too sure of itself, even with no link at all.
    - **12 months missed narrowly.** 2.02 and 2.11 against a limit of 2 are within chance of it
      (standard errors of about 0.06 and 0.09). The rule was kept as it was written.
    - **The final check passed**, once, on new series: 1.2, 1.4 and 1.4 times with the long link,
      and at most 1.08 times with the others that count. On finding 13's 12 pairs in 1,000 towns
      it kept a model that was no better 3.7%, 0.27% and 0.15% of the time, below the nominal 5%,
      0.5% and 0.25%.

    What it costs. The smallest detectable improvement, as a ratio to today's judge with 12 months
    and no link:

    | Judge | No link: 1st, 10th, 20th try | Long link |
    |---|---|---|
    | Today's, 24 months | 0.71, 0.71, 0.71 | Not safe |
    | 6 blocks, 12 months | 1.18, 1.52, 1.66 | 2.30, 2.90, 3.15 |
    | 6 blocks, 24 months | 0.83, 1.08, 1.18 | 1.76, 2.26, 2.46 |
    | 6 blocks, 36 months | 0.68, 0.88, 0.96 | 1.48, 1.90, 2.07 |

    So where weeks are not linked, 6 blocks with 24 months detect about what today's judge does
    with 12. On TEPCO, the same ratios on finding 13's sizes give, in GW and as a share of the
    champion's MAE:

    | 6 blocks | 1st try | 10th try | 20th try |
    |---|---|---|---|
    | 24 months | 0.28 (16%) | 0.49 (27%) | 0.57 (32%) |
    | 36 months | 0.24 (13%) | 0.41 (23%) | 0.48 (27%) |

    - **What to do:** change the judge to this method with 24 months, for every task (issue #86).
      On TEPCO, confirm rarely and only large improvements: each try makes the next one much more
      expensive.
    - Limits:
      - TEPCO's link was read off 28 models that share one champion, and the first year's models
        had only 14 months of training, which may exaggerate it. So the TEPCO sizes are rough.
      - The long link was matched to TEPCO. Spells that last longer than 8 weeks would need more
        months, and another task's link may differ: `detect.py` measures only the 1-week one.
      - The made-up differences are normal and equally noisy all year. Real ones may not be.
      - 6 was the only number of equal blocks tried.
      - The practice gate resamples single weeks too. It was not examined.

    The same commands write the same results:

        uv run tasks/town/scripts/linked_sim.py --out FOLDER
        uv run tasks/town/scripts/linked_sim.py --out FOLDER --check t-6-blocks 24

    The runs, and the scripts that measured TEPCO's link, are in
    `scratch/2027-01-02-84-linked-weeks/`, which is not in git.

15. TEPCO: a short training window beat a long one, so the store does not need older months
    (2027-01-02, issue #88, in GW). TEPCO's files and a 48-hour-old temperature forecast reach
    back to 2016-04, five years before the store starts. The question was whether those years
    help a model.

    One simple model was fixed before the first run: least squares on the day of the week, the
    holiday flag, degrees above 22 C and below 15 C, the newest known peak and the average of
    the last 7. It was measured on the practice period, 2023-06 to 2024-05, under the as-of
    date 2025-11, each time learning from a different stretch of history. A training window of
    12 months means that each fit uses only the newest 12 months known by then.

    | Learns from | Practice MAE | Against today's store |
    |---|---|---|
    | The newest 12 months | 1.639 | 9.1% lower |
    | The newest 24 months | 1.735 | 3.8% lower |
    | The newest 36 months | 1.785 | 1.0% lower |
    | Everything from 2021-04, today's store | 1.803 | |
    | The newest 60 months | 1.811 | 0.4% higher |
    | Everything from 2016-04 | 1.862 | 3.3% higher |

    - **Likely reason: demand has changed.** Fitted on each stretch alone, the model's starting
      level for a working day was 1.5 to 2.3 GW higher before 2021-04 than after. A model that
      learns from both lands in between, too high for a recent year. It is like guessing this
      year's rent from a ten-year average.
    - **What was done:** the store still starts at 2021-04, and the TEPCO brief now names a
      training window as an idea worth trying. A model sets its own, in `fit()`.
    - **For a longer validation period (issue #86):** under the as-of date 2025-11, 24 months of
      validation leave 14 months for training when the practice period starts. That is enough
      for a window of 12. The months grow as the judge walks on, and the validation period
      would start with 26 known.
    - **But the amount of data is not the only question.** Under 2025-11, 24 months of validation
      would run from 2023-06 to 2025-05. The first 12 are the practice period used here: 40
      turns chose ideas on them, and so did this finding and the brief's new idea. The judge
      would test ideas on months that helped to choose them. The earliest as-of date that keeps
      those months out of the validation period is 2026-11, and it leaves 26 months for training.
    - **No steady temperature forecast reaches back to 2016.** The one that does, JMA's global
      model (GSM), gave daily highs 0.4 to 1.4 C too low until 2025 and then about right,
      compared with ERA5, a record of past weather made the same way for every year. So do
      not use it for the months that are scored.
    - Limits: one model and one year. A model that allows for change over time may still gain
      from older months. 12 months was the shortest window tried, so the best may be shorter. The
      windows were compared after the older months had failed a check agreed beforehand (at most
      2% higher). No validation or holdout month was measured.

    The model, the runs and the code that fetched the older months are in
    `scratch/2027-01-02-88-older-months/`, which is not in git.
