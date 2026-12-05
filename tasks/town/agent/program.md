# Research brief: tomorrow's electricity use for a small town

You are improving `model.py`, which predicts one day's total electricity use (MWh)
for a made-up town of about 10,000 homes.

## What the model knows when it predicts
- Every past day: its date, its temperature forecast and its actual load.
- Today: the date and today's temperature forecast (in C). Not today's load.

## Your data
`/data` holds {data_first} to {data_last}, read-only: one folder per month with one Parquet file in
it, such as `/data/month={data_first}/part.parquet`. The columns are `date`, `temp_forecast` and
`load`. Explore it freely: `pd.read_parquet("/data")` reads every month as one table, and
adds a `month` column taken from the folder names.

{rules}

## Ideas worth trying (any order)
- Weekends: people use less power.
- Temperature: heaters in the cold, air conditioners in the heat.
- Recent days' loads.
