# The TEPCO task: each day's peak electricity demand in the Tokyo area

The second task, and the first on real data. So far it has its settings (`task.toml`), its
data store and the command that builds the store. It has no brief, no baseline and no as-of
date yet, so the loop cannot run on it.

## Build the store

From the repo root:

    uv run tasks/tepco/scripts/fetch.py --task tasks/tepco

| Run | What it does | Requests |
|---|---|---|
| The first | Adds every month from 2021-04 to the newest month that has ended. About 2 minutes | About 60, a second apart |
| A later one | Adds the months that have ended since | 2 for one month, and 1 more the first time in a year |
| One with no month to add | Nothing | None |

- It writes whole months only, and never changes a month the store already holds.
- If a source cannot give a whole month, it stops with one line that names the day or the
  file. Run it again later. What the run added by then:

  | What was not whole | Months added | The file |
  |---|---|---|
  | A month's file from TEPCO | The months before that one | Not kept, so the next run asks for it again |
  | Open-Meteo's reply: a day asked for is not in it, or one of a day's hours has no forecast | None | Not kept, so the next run asks for it again |
- TEPCO posts a day's values at about 06:00 the next morning, Tokyo time. So a month can be
  added from about 06:00 on the 1st of the next month.
- It needs `curl`, which every Mac has. Each request is a plain request for a public file
  and carries nothing about the person who runs it.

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
| `holiday` | Whether the day is a public holiday in Japan | true or false | The Cabinet Office's list |

Why the temperatures are known in time: Open-Meteo describes each hour's value as "the
value predicted 48 hours before" that hour.

| Hour of 2026-11-30 | Forecast 48 hours before, at | Hours before the prediction time, 10:00 on 2026-11-29 |
|---|---|---|
| 00:00 | 00:00 on 2026-11-28 | 34 |
| 15:00 | 15:00 on 2026-11-28 | 19 |
| 23:00, the day's last | 23:00 on 2026-11-28 | 11 |

A weather model publishes a forecast some hours after it starts working it out. The 11
hours cover that. The forecast made 24 hours before would not do: for 15:00 it was made
at 15:00 on 2026-11-29, five hours after the prediction time. The store never holds an
observed temperature or a later forecast.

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
| `reference/` | TEPCO's own forecast of each day's peak (`date`, `tepco_forecast` in GW), from 2022-04, laid out as the store is | Nothing yet. It is the reference the task's scores will be compared with, and never an input |
| `downloads/` | The files as they were downloaded. A file here is not asked for again. The list of holidays is kept once per year, as `syukujitsu-2026.csv`, because a year is added to it each year | `fetch.py` |

About TEPCO's forecast:

- It is the value each day's file gives under 予想最大電力 ("forecast highest demand").
- It is the last revision, not a day-before forecast: each file stamps it as updated late
  on the day it describes (23:20 on 2022-04-01, 23:40 on 2026-11-30).
- A check that the right table was saved: over the 365 days to 2026-11-30 it missed the
  actual peak by 1.23% on average (0.44 GW) and equalled it on 4 days, the same as was
  measured when the task was planned. It has not been scored on the task's periods yet.

## Where the data comes from

| Source | What is taken | Address | Terms |
|---|---|---|---|
| TEPCO | Hourly actual demand, and from 2022-04 its own forecast of each day's peak | `https://www.tepco.co.jp/forecast/html/images/juyo-2021.csv` and `juyo-2022.csv` (one file per year), then `202204_power_usage.zip` and later (one zip per month) | Not read |
| Open-Meteo, archive of earlier forecasts | Each hour's temperature as forecast 48 hours before (`temperature_2m_previous_day2`), for the point 35.6895 N, 139.6917 E, in Tokyo time | `https://previous-runs-api.open-meteo.com/v1/forecast`, described at `https://open-meteo.com/en/docs/previous-runs-api` | Free for non-commercial use, under 10,000 calls a day. The data is CC BY 4.0: say where it came from when you share it |
| Japan's Cabinet Office | Every public holiday from 1955 to the end of next year | `https://www8.cao.go.jp/chosei/shukujitsu/syukujitsu.csv` | Not read |

Facts about the files, checked on 2026-12-05:

- TEPCO's files are Shift-JIS, with values in 万kW (10 MW): 3,184 万kW is 31.84 GW. A yearly
  file is one hourly table. A daily file is 11 small tables stacked one after another.
- The yearly file and the monthly zips overlap from 2022-04 to 2022-12. On all 275 days
  they give the same peak. The store takes 2021-04 to 2022-03 from the yearly files
  and every later month from the zips.
- Open-Meteo counts a request for more than two weeks as several calls: the first build's
  one request for 2,070 days counts as about 150.
- Open-Meteo's documentation says most weather models are archived from 2024-01, and one
  (GFS) from 2021-03. So the temperatures of the store's first years may come from a
  different weather model than the later ones. No hour had a gap.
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

`uv run pytest tests/test_tepco.py` (about 2 seconds) reads made-up files in TEPCO's two
layouts and builds a store from made-up sites. No test downloads anything, and none
touches `tasks/tepco`. The real files are checked by the command above, run by hand.
