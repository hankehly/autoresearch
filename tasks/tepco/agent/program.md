# Research brief: tomorrow's peak electricity demand in the Tokyo area

You are improving `model.py`, which predicts one day's peak electricity demand (GW) in the
area TEPCO supplies: Tokyo and the prefectures around it. A day's peak is the highest of
its 24 hourly average demands.

## What the model knows when it predicts
A day's prediction must be finished by 10:00 the day before. So the model knows:
- Past days, up to two days before the predicted day: each one's date, forecast
  temperatures, holiday flag and actual peak. The day before the predicted day is not among
  them: at 10:00 that day is not over, so its peak does not exist yet.
- The predicted day itself: its date, its three forecast temperatures and its holiday flag.
  Not its peak.

## Your data
`/data` holds {data_first} to {data_last}, read-only: one folder per month with one Parquet file in
it, such as `/data/month={data_first}/part.parquet`. It has one row per day. Explore it freely:
`pd.read_parquet("/data")` reads every month as one table, and adds a `month` column taken
from the folder names.

| Column | What it is |
|---|---|
| `date` | The day |
| `peak` | The day's peak demand, in GW. This is what the model predicts |
| `temp_max_forecast` | The highest of the day's 24 hourly temperatures in Tokyo, in C, each as it was forecast 48 hours before its hour |
| `temp_min_forecast` | The lowest of them |
| `temp_mean_forecast` | Their average |
| `holiday` | True on a public holiday in Japan, false on any other day |

Every column but `peak` is known when the prediction is made. The temperatures are
forecasts, never what was measured afterwards.

{rules}

## Ideas worth trying (any order)
- The day of the week and public holidays: offices and factories use less on days off.
- Temperature: air conditioners in the heat, heaters in the cold.
- Recent days' peaks. The newest one the model has is from two days before.
- Quiet days that are not public holidays: the first days of January and the middle of August.
- How far back to learn from: demand has changed over the years, so a model fitted on only the
  newest months, such as the last 12, may do better than one fitted on all of them.
