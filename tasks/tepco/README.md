# The TEPCO task: each day's peak electricity demand in the Tokyo area

The second task, and the first on real data. Two batches have been run on it, turns 1 to
40 (finding 10 in `docs/findings.md`). On 2026-12-10 the task was reset to its baseline and
the as-of date 2025-11, so the next batch starts again from turn 1. **Move the as-of date to
2026-11 before that** (below). A batch costs money and
adds tries to the ledger, so starting one is Hank's decision.

| Part | Where | What it is |
|---|---|---|
| Settings | `task.toml` | The target is `peak`, in GW. The holdout, validation and practice periods are 6, 24 and 12 months. The reveal lag is 2 days |
| Brief | `agent/program.md` | What the agent is told: what is predicted, the columns, what a model knows when it predicts, and five ideas worth trying |
| Baseline | `agent/model.py` | The average of the last 7 peaks a model knows. The newest of them is from two days before the predicted day |
| As-of date | `state/as_of.txt` | 2025-11. It must move to 2026-11 before the next batch (below) |
| Data | `data/`, not in git | The store, and TEPCO's own forecast beside it. `scripts/fetch.py` builds both (below) |
| By-hand check | `scripts/check.py` | Checks the store and gives the baseline's MAE beside that of TEPCO's own forecast (below) |

The loop writes the task's record, `state/ledger.tsv`, `state/history/` and
`agent/ledger.tsv`, with the first turn. Whether the record goes into git is undecided, so
it is not in it yet. The first two batches' record, and turn 12's champion, were copied to
`scratch/2026-12-10-tepco-record-before-reset/` before the reset.

The judge needs 24 months of validation since issue #86 (`docs/adr/0006`). The periods, under
today's as-of date and under the one to move to:

| Period | Under 2025-11 | Under 2026-11 | What it is for |
|---|---|---|---|
| Training | 2021-04 to 2022-05 (14 months) | 2021-04 to 2023-05 (26 months) | Every earlier month in the store: a model learns from these |
| Practice | 2022-06 to 2023-05 | 2023-06 to 2024-05 | The agent measures its ideas' MAE here |
| Validation | 2023-06 to 2025-05 | 2024-06 to 2026-05 | The judge decides here what is kept |
| Holdout | 2025-06 to 2025-11 | 2026-06 to 2026-11 | Its MAE is measured once, at the end |
| Not spent yet | 2025-12 to 2026-12 | 2026-12, and each month TEPCO publishes after it | In the store, and shown to no sandbox until an advance moves into them |

**Before the next batch, move the as-of date to 2026-11:**

    uv run loop.py advance --to 2026-11 --task tasks/tepco

Under 2025-11 the first 12 months of validation would be the practice period that 40 turns and
finding 15 chose ideas on, so the judge would test ideas on months that helped to choose them.
2026-11 is the earliest date that avoids it. The cost is that only 2026-12 is left unspent: a later
advance can ease the confidence level only as new months are published. `reset` returns to 2025-11,
so advance again after one. Of the new validation period, 2024-06 to 2025-05 was already used for
most of the earlier 14 tries.

## Build the store

From the repo root:

    uv run tasks/tepco/scripts/fetch.py --task tasks/tepco

| Run | What it does | Requests |
|---|---|---|
| The first | Adds every month from 2021-04 to the newest month that has ended. About 2 minutes | About 60, a second apart |
| A later one | Adds the months that have ended since | 3 for one month, and 1 more the first time in a year |
| One with no month to add | Nothing | None |

- It writes whole months only, and never changes a month the store already holds.
- If a source cannot give a whole month, it stops with one line that names the day or the
  file. Run it again later. What the run added by then:

  | What was not whole | Months added | The file |
  |---|---|---|
  | A month's file from TEPCO | The months before that one | Not kept, so the next run asks for it again |
  | Either of Open-Meteo's replies: a day asked for is not in it, or one of a day's hours has no forecast | None | Not kept, so the next run asks for it again |
- To add a column to a store that is already built, move `store/` and `reference/` aside and run
  it again. What is in `downloads/` is used again, and only files it lacks are asked for. If
  the run stops because a file there has not got the new value, move that file aside too. The
  temperatures are asked for again if no file there covers the same months, and Open-Meteo may
  have changed a few since: on 2027-01-02, 3 of 2,101 days differed, by at most
  0.06 C in the average and 0.2 C in the lowest.
- TEPCO posts a day's values at about 06:00 the next morning, Tokyo time. So a month can be
  added from about 06:00 on the 1st of the next month.
- It needs `curl`, which every Mac has. Each request is a plain request for a public file
  and carries nothing about the person who runs it.

## Check the task by hand

After a change to the framework, from the repo root, with Docker running:

    uv run tasks/tepco/scripts/check.py --task tasks/tepco

It needs no login token and writes nothing. It builds the model sandbox's image, the only
one it uses: the first build downloads Python's packages. After that it takes about 10
seconds and uses no network.

| Step | What it does | If it goes wrong |
|---|---|---|
| 1 | Checks the store: every month from the first to the last is there, each month folder holds one row for each of its days, in order, every month has the newest month's columns, and no cell is empty but those of the oldest days, before a column's forecasts start | It stops with one line that names the month or the day |
| 2 | Measures the MAE of the champion, `agent/model.py`, on the practice period. The judge measures it in the model sandbox, as it does for a turn. Until an idea is kept, the champion is the baseline | It stops with the judge's one line |
| 3 | Prints, beside it, the MAE of TEPCO's own forecast on the same days. It reads the forecast from `data/reference/` | It prints `-` if the forecast does not cover the period: the forecast starts at 2022-04 |

It downloads nothing: run `fetch.py` first if a month has ended since the last run. It
measures neither the validation nor the holdout MAE: on real data only judging an idea may
score the validation period (`docs/adr/0005`), and `loop.py holdout` scores the holdout
period once, at the end.

## First results

Measured on 2026-12-06 with the command above, under the as-of date 2025-11. The command
then scored the validation period too. It no longer does (`docs/adr/0005`), so it now
prints the practice row alone, and since issue #86 the practice period under that date is a year
earlier. Each number is
an MAE in GW, and lower is better.

| Period | Months | Days | Baseline | TEPCO's forecast |
|---|---|---|---|---|
| Practice | 2023-06 to 2024-05 | 366 | 3.599 | 0.409 |
| Validation | 2024-06 to 2025-05 | 365 | 3.759 | 0.398 |

Measured the same day under the as-of date 2026-11, the store's newest month, the baseline's
MAE was 3.759 and 3.799 and TEPCO's forecast's 0.398 and 0.477, on the practice and
validation periods one year later.

How to read them:

- The average peak is about 38 GW in both periods (37.88 and 38.06). So the baseline's MAE
  is about 10% of the average peak, and TEPCO's forecast's about 1.1%.
- An example: on a day whose peak is 38.0 GW, a typical guess of the baseline is 3.6 to
  3.8 GW off, such as 34.3 GW. A typical forecast of TEPCO's is 0.4 GW off, such as 37.6 GW.
- The baseline knows nothing of the weather, the day of the week or holidays, and its
  newest peak is two days old. The gap between the two columns is the room a model has.
- TEPCO's forecast is not a target a model must reach. It is each forecast's last revision,
  made on the day it describes, so it may hold up to a day more information than a
  prediction finished at 10:00 the day before. A model at or near its level is doing very
  well.
- The holdout period is not in the table: its MAE is measured once, at the end, with
  `uv run loop.py holdout --task tasks/tepco`.

## What the store holds

One row per day. A model must finish a day's prediction by 10:00 the day before (the
prediction time). So every column but `peak`, which is the answer, holds only what is
known by then for the day its row is on.

| Column | What it is | Unit | Source |
|---|---|---|---|
| `date` | The day | | |
| `peak` | The target: the highest of the day's 24 hourly average demands | GW | TEPCO's hourly actuals |
| `temp_max_forecast` | The highest of the day's 24 hourly forecast temperatures | C | Open-Meteo |
| `temp_min_forecast` | The lowest of them | C | Open-Meteo |
| `temp_mean_forecast` | Their average | C | Open-Meteo |
| `humidity_mean_forecast` | The average of the day's 24 hourly forecast relative humidities. Empty before 2022-07-04, as are the next three | % | Open-Meteo |
| `solar_mean_forecast` | The same for the sun's radiation on the ground | W/m2 | Open-Meteo |
| `cloud_mean_forecast` | The same for the share of the sky under cloud | % | Open-Meteo |
| `rain_total_forecast` | The day's total forecast rain | mm | Open-Meteo |
| `holiday` | Whether the day is a public holiday in Japan | true or false | The Cabinet Office's list |
| `day_before_temp_max_forecast`, `day_before_temp_min_forecast`, `day_before_temp_mean_forecast`, `day_before_humidity_mean_forecast`, `day_before_holiday` | The column of the same name, for the day before. Empty where the day before has no value: the temperatures on 2021-04-01 and the humidity up to 2022-07-04. The flag is never empty | As that column | As that column |

Humidity, sun, cloud and rain were added on 2027-01-02. In the second batch of that day the
challenger's practice error was largest in summer, and the store held nothing of the weather but
the temperature. The archive has them for whole days from 2022-07-04 only, so a model that
uses them must leave out or fill the empty cells of earlier days. Under the as-of date
2026-11 the practice period starts in 2023-06, after them, but the first models fitted there may
still learn from some of those days.

The `day_before_` columns were added on 2027-01-02 too. The reveal lag holds back the whole row of
the day before the predicted one, because its peak is not known. But its forecasts and holiday
flag are. The agent had missed the flag twice, in turns 22 and 80, and the forecasts were added
with it. Example: a model that predicts
2026-12-06 is handed history up to 2026-12-04. The row of 2026-12-06 now says what was forecast
for 2026-12-05, each hour of it 48 hours before, so by 23:00 on 2026-12-03.

Why the forecasts are known in time: Open-Meteo describes each hour's value as "the
value predicted 48 hours before" that hour.

| Hour of 2026-11-30 | Forecast 48 hours before, at | Hours before the prediction time, 10:00 on 2026-11-29 |
|---|---|---|
| 00:00 | 00:00 on 2026-11-28 | 34 |
| 15:00 | 15:00 on 2026-11-28 | 19 |
| 23:00, the day's last | 23:00 on 2026-11-28 | 11 |

A weather model publishes a forecast some hours after it starts working it out. The 11
hours cover that. The forecast made 24 hours before would not do: for 15:00 it was made
at 15:00 on 2026-11-29, five hours after the prediction time. The store never holds an
observed value or a later forecast. An hour's sun and rain are those of the hour that ends then.

A day's own peak is the answer, so it is in the day's row. A model must not be handed it
too soon: at the prediction time for a day, the newest peak TEPCO has posted is from two
days before. The store does not enforce that. The judge does: the task's reveal lag is 2
(`reveal_lag` in `task.toml`), so when a model predicts a day, the newest day in its history
is two days before.

| When, Tokyo time | What happens |
|---|---|
| 2026-12-04 | The day itself. Its peak is 34.12 GW |
| 2026-12-05, about 06:30 | TEPCO has posted that peak |
| 2026-12-05, 10:00 | The prediction time for 2026-12-06. The newest posted peak is that of 2026-12-04, two days before the predicted day |
| 2026-12-05, the rest of the day | Its own peak is not known at 10:00: the day is not over |

The lag is 2 because the prediction is made a day ahead, not because TEPCO is slow: it
posts each peak the next morning. A prediction made on the morning of the day itself would
have a lag of 1.

## What is beside the store

Everything is in `tasks/tepco/data/`, which is not in git.

| Folder | What it holds | Who reads it |
|---|---|---|
| `store/` | The data store: one folder per month, `month=2021-04/part.parquet` | The loop and the judge. A sandbox is shown some of these month folders and nothing else |
| `reference/` | TEPCO's own forecast of each day's peak (`date`, `tepco_forecast` in GW), from 2022-04, laid out as the store is | `check.py`, on the Mac. It is the reference the task's MAEs are compared with, and never an input: no sandbox is shown this folder |
| `downloads/` | The files as they were downloaded. A file here is not asked for again. The list of holidays is kept once per year, as `syukujitsu-2026.csv`, because a year is added to it each year | `fetch.py` |

About TEPCO's forecast:

- It is the value each day's file gives under 予想最大電力 ("forecast highest demand").
- It is the last revision, not a day-before forecast: each file stamps it as updated late
  on the day it describes (23:20 on 2022-04-01, 23:40 on 2026-11-30).
- A check that the right table was saved: over the 365 days to 2026-11-30 its absolute error
  from the actual peak was 1.23% on average (0.44 GW), and it equalled the actual peak on 4
  days, the same as was measured when the task was planned. Its MAEs on the task's periods
  are in the table above.

## Where the data comes from

| Source | What is taken | Address | Terms |
|---|---|---|---|
| TEPCO | Hourly actual demand, and from 2022-04 its own forecast of each day's peak | `https://www.tepco.co.jp/forecast/html/images/juyo-2021.csv` and `juyo-2022.csv` (one file per year), then `202204_power_usage.zip` and later (one zip per month) | Not read |
| Open-Meteo, archive of earlier forecasts | Each hour's temperature as forecast 48 hours before (`temperature_2m_previous_day2`), and from 2022-07-04 its relative humidity, solar radiation, cloud cover and rain (`relative_humidity_2m`, `shortwave_radiation`, `cloud_cover` and `precipitation`, each with `_previous_day2`), for the point 35.6895 N, 139.6917 E, in Tokyo time | `https://previous-runs-api.open-meteo.com/v1/forecast`, described at `https://open-meteo.com/en/docs/previous-runs-api` | Free for non-commercial use, under 10,000 calls a day. The data is CC BY 4.0: say where it came from when you share it |
| Japan's Cabinet Office | Every public holiday from 1955 to the end of next year | `https://www8.cao.go.jp/chosei/shukujitsu/syukujitsu.csv` | Not read |

Facts about the files, checked on 2026-12-05:

- TEPCO's files are Shift-JIS, with values in 万kW (10 MW): 3,184 万kW is 31.84 GW. A yearly
  file is one hourly table. A daily file is 11 small tables stacked one after another.
- The yearly file and the monthly zips overlap from 2022-04 to 2022-12. On all 275 days
  they give the same peak. The store takes 2021-04 to 2022-03 from the yearly files
  and every later month from the zips.
- Open-Meteo counts a request for more than two weeks as several calls: the first build's
  request for 2,070 days of temperatures counted as about 150. The other weather is one request more.
- Open-Meteo's documentation says most weather models are archived from 2024-01, and one
  (GFS) from 2021-03. Checked on 2027-01-02, the store's temperatures match
  GFS up to 2022-06 and the local model of Japan's weather agency (MSM) from early 2022-07.
  No hour had a gap. The other weather starts when the local model's does, and has no gap after it.
- Why the store starts at 2021-04 although TEPCO's files reach back further: older months made
  a simple model worse (finding 15).
- TEPCO answers "404 Not Found" for a month it has not published (asked for 2027-01).
  The command then stops with one line and keeps nothing.
- The store built that day holds 2,070 days, 2021-04-01 to 2026-11-30, with no day missing
  and 103 holidays, the same days as the Cabinet Office's list.

Checked at 09:29, Tokyo time, on 2026-12-06:

- The month's zip, `202612_power_usage.zip`, was last changed at 06:35 that morning and
  already held the file for 2026-12-05. So at 10:00 on 2026-12-06, the prediction time for
  2026-12-07, the newest day posted was 2026-12-05: two days before the predicted day.
- TEPCO's calendar of daily peaks, `juyo-result-j.csv` at the same address, was changed at
  05:30 and gave the same peak as the zip's hourly values on each of the month's five days.
  The store does not use it.

## The tests

`uv run pytest tests/test_tepco.py` (about 2 seconds, with Docker stopped) checks the task's
code on made-up data:

| Part | What the test shows |
|---|---|
| `fetch.py` | It reads made-up files in TEPCO's two layouts, and builds a store from made-up sites a whole month at a time |
| The brief | Its table names the columns of the store so built, and it says a model knows peaks only up to two days before the predicted day |
| `check.py` | `check_store()` refuses a store with a month or a day missing, and `reference_miss()` gives the MAE of forecasts typed into the test |

No test downloads anything, and none reads the task's data, its record or its champion. The
automatic tests run the loop and the judge on the town only (`docs/adr/0004`). The real
files and the task itself are checked by the two commands above, run by hand.
