# Research brief: tomorrow's peak electricity demand in the Tokyo area

You are improving `model.py`, which predicts one day's peak electricity demand (GW) in the
area TEPCO supplies: Tokyo and the prefectures around it. A day's peak is the highest of
its 24 hourly average demands.

## What the model knows when it predicts
A day's prediction must be finished by 10:00 the day before. So the model knows:
- Past days, up to two days before the predicted day: each one's date, weather
  forecasts, holiday flag and actual peak. The day before the predicted day is not among
  them: at 10:00 that day is not over, so its peak does not exist yet. Its weather forecasts
  and holiday flag are known, and the predicted day's `day_before_` columns hold them.
- The predicted day itself: its date, its weather forecasts and its holiday flag. Not its peak.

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
| `humidity_mean_forecast` | The average of the day's 24 hourly relative humidities, in %, forecast as early as the temperatures |
| `solar_mean_forecast` | The same for the sun's radiation on the ground, in W/m2: high on a long, clear day |
| `cloud_mean_forecast` | The same for the share of the sky that clouds cover, in % |
| `rain_total_forecast` | The day's total rain, in mm, forecast as early |
| `holiday` | True on a public holiday in Japan, false on any other day |
| `day_before_temp_max_forecast` | `temp_max_forecast` of the day before this one |
| `day_before_temp_min_forecast` | `temp_min_forecast` of the day before |
| `day_before_temp_mean_forecast` | `temp_mean_forecast` of the day before |
| `day_before_humidity_mean_forecast` | `humidity_mean_forecast` of the day before |
| `day_before_holiday` | `holiday` of the day before |

Every column but `peak` is known when the prediction is made. The weather columns are
forecasts, never what was measured afterwards.

The humidity, solar, cloud and rain columns are empty (NaN) on the oldest days of your data: no
such forecasts were kept for them. So is a `day_before_` forecast where the day before has none.
The history a model is handed starts with those days, so a model that uses these columns must
leave out or fill the empty cells. Otherwise its predictions can become NaN, which counts as a
crash.

{rules}

## Ideas worth trying (any order)
- The day of the week and public holidays: offices and factories use less on days off.
- Temperature: air conditioners in the heat, heaters in the cold.
- The other weather: humid heat feels hotter, and sunshine warms buildings and runs solar panels.
- Recent days' peaks. The newest one the model has is from two days before.
- Quiet days that are not public holidays: the first days of January and the middle of August.
- How far back to learn from: demand has changed over the years, so a model fitted on only the
  newest months, such as the last 12, may do better than one fitted on all of them.
