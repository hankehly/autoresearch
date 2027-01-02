"""Build the data store for the Tokyo area's daily peak electricity demand, from published files.

    uv run tasks/tepco/scripts/fetch.py --task tasks/tepco

--task is the task's folder the data goes into. Each run adds every whole month the store
lacks, from 2021-04 to the newest month that has ended, and never changes a month the store
already holds. So the first run builds the store, and a run in a later month adds the
month that has ended since.

One row per day. A model predicts a day's peak by 10:00 the day before (the prediction
time), so every column but the peak, which is the answer, holds only what is known by
then for the day its row is on:

    date                the day
    peak                the target, in GW: the highest of the day's 24 hourly average
                        demands, from TEPCO's published hourly actuals. It takes the name
                        of the task's target (target in its task.toml)
    temp_max_forecast   the highest, lowest and average of the day's 24 hourly temperatures
    temp_min_forecast   in Tokyo, in C, each as it was forecast 48 hours before its hour,
    temp_mean_forecast  from Open-Meteo's archive of earlier forecasts. For the day's last
                        hour, 23:00, that is 23:00 two days before: 11 hours before the
                        prediction time. Never an observed value or a later forecast
    humidity_mean_forecast   the day's average relative humidity (%), solar radiation (W/m2)
    solar_mean_forecast      and cloud cover (%), and its total rain (mm), from the same
    cloud_mean_forecast      place, forecast just as early. Empty before 2022-07-04: the
    rain_total_forecast      archive holds no such forecasts for a whole day before it
    holiday             whether the day is a public holiday in Japan, from the Cabinet
                        Office's list. Known years ahead
    day_before_...      the same forecast or flag for the day before, for the columns
                        DAY_BEFORE names. That day's own row is held back from a model, since
                        its peak is not known yet, but these were known even earlier. Empty
                        where the day before has none

It fills three folders in the task's data/ folder, none of them in git:

    store/      the data store, as store.py lays it out. The loop and the judge read it
    reference/  TEPCO's own forecast of each day's peak (date, tepco_forecast in GW), laid
                out as the store is, from 2022-04, the first month TEPCO's files hold it.
                It is the reference the task's scores are compared with, never an input: it
                is outside the store, so no sandbox is shown it
    downloads/  the files as they were downloaded. A file here is not asked for again

The sources (tasks/tepco/README.md has their addresses and terms):

    TEPCO          one file per year up to 2022, one zip per month from 2022-04 holding one
                   file per day. All are Shift-JIS, with values in 万kW (10 MW)
    Open-Meteo     two requests for all the days a run adds: the temperatures, and the
                   other weather
    Cabinet Office one small file, the list of public holidays, once a year

A first build makes about 60 requests, a second apart. A later run that adds one month
makes 3, and 4 the first time in a year. Each is a plain request for a public file, and
carries nothing about the person who runs it.

If a source cannot give a whole month, the run stops with one line that names the day or
the file. The months before that one are in the store, and that month is not.
tests/test_tepco.py checks all of this on made-up files, with no network.
"""

import argparse
import io
import json
import subprocess
import sys
import time
import urllib.parse
import zipfile
from pathlib import Path

import pandas as pd

# This file is tasks/tepco/scripts/fetch.py, so the repo root is three folders up.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
# imported after the path is set: settings.py and store.py live in the repo root, not here
import settings
import store

FIRST_MONTH = "2021-04"  # the store's first month: both sources have every day from here
ZIPS_FROM = "2022-04"  # TEPCO's first monthly zip. Earlier months are in the yearly files

TEPCO_URL = "https://www.tepco.co.jp/forecast/html/images/"
OPEN_METEO_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
HOLIDAYS_URL = "https://www8.cao.go.jp/chosei/shukujitsu/syukujitsu.csv"
TOKYO = (35.6895, 139.6917)  # latitude and longitude of the Tokyo Metropolitan Government

# Open-Meteo's name for the one value asked of it: each hour's temperature as it was
# forecast 48 hours before that hour. Every hour of a day is then forecast before 10:00 the
# day before, the prediction time. The forecast made 24 hours before (`_previous_day1`) is
# not: for 15:00 it was made at 15:00 the day before.
TEMPERATURE_48H_BEFORE = "temperature_2m_previous_day2"

# The other weather, each hour's value forecast just as early: the store's column, then
# Open-Meteo's name for the value and how a day's 24 of them become one number. They are
# asked for apart from the temperatures, which the store held first: Open-Meteo now and then
# changes a forecast it has already given, and the temperatures kept in downloads/ still serve.
WEATHER = {
    "humidity_mean_forecast": ("relative_humidity_2m_previous_day2", "mean"),
    "solar_mean_forecast": ("shortwave_radiation_previous_day2", "mean"),
    "cloud_mean_forecast": ("cloud_cover_previous_day2", "mean"),
    "rain_total_forecast": ("precipitation_previous_day2", "sum"),
}
# The first day the archive holds the other weather for every hour of (checked 2027-01-02).
# The store's earlier days have those cells empty.
WEATHER_FROM = pd.Timestamp("2022-07-04")

# What a day's row also holds of the day before: the new column, then the column it is taken
# from. The reveal lag holds back the whole row of the day before the predicted one, so without
# these a model could not know that day's forecasts or that it was a holiday.
DAY_BEFORE = {
    f"day_before_{column}": column
    for column in (
        "temp_max_forecast",
        "temp_min_forecast",
        "temp_mean_forecast",
        "humidity_mean_forecast",
        "holiday",
    )
}
# The columns that are empty on the store's oldest days, each with its first day that is not.
# The store holds nothing of the day before its own first day but whether it was a holiday.
FILLED_FROM = {
    **dict.fromkeys(WEATHER, WEATHER_FROM),
    **dict.fromkeys(DAY_BEFORE, pd.Timestamp(FIRST_MONTH) + pd.Timedelta(days=1)),
    "day_before_humidity_mean_forecast": WEATHER_FROM + pd.Timedelta(days=1),
    "day_before_holiday": pd.Timestamp(FIRST_MONTH),
}


def table(text, header) -> list[list[str]]:
    """Pick one table out of a file of TEPCO's, by the start of its header line.

    A file holds one table or several stacked one after another, with an empty line after
    each. A table is a header line and the rows under it.

    Parameters
    ----------
    text : str
        The whole file, already turned from Shift-JIS into text.
    header : str
        How the table's header line starts, for example "DATE,TIME,実績(万kW)".

    Returns
    -------
    list[list[str]]
        The table's rows, without the header, each cut into its cells at the commas.

    Raises
    ------
    ValueError
        If the file has no line that starts so, or more than one.
    """
    lines = text.splitlines()
    starts = [number for number, line in enumerate(lines) if line.startswith(header)]
    if len(starts) != 1:
        raise ValueError(f"{len(starts)} tables start with {header!r}, not 1")
    rows = []
    for line in lines[starts[0] + 1 :]:
        if not line:  # the empty line after a table
            break
        rows.append(line.split(","))
    return rows


def peaks(rows) -> pd.DataFrame:
    """Work out each day's peak from the rows of an hourly table.

    Parameters
    ----------
    rows : list[list[str]]
        One row per hour. Its first three cells are the day ("2021/4/1"), the hour it
        starts ("0:00") and the hour's average demand in 万kW ("2529").

    Returns
    -------
    pd.DataFrame
        One row per day, in order: date, and peak, the highest of the day's 24 hourly
        averages in GW. One 万kW is 10 MW, so 3,184 万kW is 31.84 GW.

    Raises
    ------
    ValueError
        If a day does not have one value for each of its 24 hours. The line names the day:
        a peak taken from part of a day could miss the hour that was highest.
    """
    hours = pd.DataFrame([row[:3] for row in rows], columns=["date", "hour", "demand"])
    hours["date"] = pd.to_datetime(hours["date"], format="%Y/%m/%d")
    whole_day = {f"{hour}:00" for hour in range(24)}
    for day, found in hours.groupby("date")["hour"]:
        if len(found) != 24 or set(found) != whole_day:
            raise ValueError(f"{day:%Y-%m-%d} has {len(found)} hourly values, not one per hour")
    highest = hours["demand"].astype(int).groupby(hours["date"]).max()
    return (highest / 100).round(2).rename("peak").reset_index()


def read_yearly(raw) -> pd.DataFrame:
    """Read one of TEPCO's yearly files of hourly actuals.

    Parameters
    ----------
    raw : bytes
        The file as downloaded: Shift-JIS, a line saying when it was updated, an empty
        line, then one table with a row per hour.

    Returns
    -------
    pd.DataFrame
        One row per day of the year: date and peak (GW), as peaks() gives them.
    """
    return peaks(table(raw.decode("cp932"), "DATE,TIME,実績(万kW)"))


def read_daily(raw) -> dict:
    """Read one day's file from one of TEPCO's monthly zips.

    Parameters
    ----------
    raw : bytes
        The file as it is in the zip: Shift-JIS, a line saying when it was updated, then
        several small tables stacked one after another. Two of them are read: the hourly
        table and TEPCO's own forecast of the day's peak. The header lines are matched from
        their first character, so the 5-minute table and the forecast of the next day's
        peak, whose headers hold the same words further in, are passed over.

    Returns
    -------
    dict
        "date", the day; "peak", the highest of its 24 hourly averages, in GW; and
        "tepco_forecast", TEPCO's forecast of that peak, in GW.

    Raises
    ------
    ValueError
        If either table is not there, or the hourly table does not hold one whole day.
    """
    text = raw.decode("cp932")
    days = peaks(table(text, "DATE,TIME,当日実績(万kW)"))
    if len(days) != 1:
        raise ValueError(f"the hourly table holds {len(days)} days, not 1")
    forecast = table(text, "予想最大電力(万kW)")[0][0]  # the one row's first cell, in 万kW
    return {
        "date": days["date"][0],
        "peak": float(days["peak"][0]),
        "tepco_forecast": round(int(forecast) / 100, 2),
    }


def days_of(month) -> pd.DatetimeIndex:
    """Every day of a month.

    Parameters
    ----------
    month : str
        The month, written like "2022-04".

    Returns
    -------
    pd.DatetimeIndex
        Its days, in order.
    """
    return pd.date_range(f"{month}-01", periods=pd.Period(month).days_in_month, freq="D")


def read_month(raw, month) -> pd.DataFrame:
    """Read one of TEPCO's monthly zips: one file per day, each read by read_daily().

    Parameters
    ----------
    raw : bytes
        The zip as downloaded.
    month : str
        The month it is for, written like "2022-04".

    Returns
    -------
    pd.DataFrame
        One row for every day of the month, in order: date, peak (GW) and tepco_forecast
        (GW).

    Raises
    ------
    ValueError
        If a day's file cannot be read, or a day of the month has no file. The line names
        the file or the day.
    """
    found = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zipped:
        for name in sorted(zipped.namelist()):
            try:
                found.append(read_daily(zipped.read(name)))
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
    days = pd.DataFrame(found, columns=["date", "peak", "tepco_forecast"])
    missing = days_of(month).difference(list(days["date"]))
    if len(missing):
        raise ValueError(f"no file for {missing[0]:%Y-%m-%d}")
    return days.sort_values("date", ignore_index=True)


def hours_by_day(raw, names, days) -> pd.api.typing.DataFrameGroupBy:
    """Group a reply from Open-Meteo's archive of earlier forecasts by day, once it is whole.

    Parameters
    ----------
    raw : bytes
        The reply as downloaded: JSON, with one value per hour of Tokyo time under each name.
    names : list[str]
        Open-Meteo's names for the values to read, such as TEMPERATURE_48H_BEFORE.
    days : pd.DatetimeIndex
        The days that were asked for.

    Returns
    -------
    pd.api.typing.DataFrameGroupBy
        The hours grouped by their day ("date"), with one column per name.

    Raises
    ------
    ValueError
        If the reply lacks one of the values, a day does not have a forecast of each value
        for each of its 24 hours, or a day that was asked for is not in the reply. The line
        names the value or the day.
    """
    hourly = json.loads(raw)["hourly"]
    for name in names:
        if name not in hourly:  # a file kept from before this value was asked for
            raise ValueError(f"the reply has no {name}")
    hours = pd.DataFrame({name: hourly[name] for name in names}, dtype=float)
    date = pd.Series(pd.to_datetime(hourly["time"]), name="date").dt.normalize()
    by_day = hours.groupby(date)
    # count() leaves out the hours with no forecast. The value with the fewest decides
    for day, found in by_day.count().min(axis=1).items():
        if found != 24:
            raise ValueError(f"{day:%Y-%m-%d} has {found} hourly forecasts, not one per hour")
    missing = days.difference(list(by_day.groups))
    if len(missing):
        raise ValueError(f"no forecast for {missing[0]:%Y-%m-%d}")
    return by_day


def read_temperatures(raw, days) -> pd.DataFrame:
    """Read the temperatures from a reply of Open-Meteo's.

    Parameters
    ----------
    raw : bytes
        The reply as downloaded, which hours_by_day() reads.
    days : pd.DatetimeIndex
        The days that were asked for.

    Returns
    -------
    pd.DataFrame
        One row per day, in order: date, then temp_max_forecast, temp_min_forecast and
        temp_mean_forecast, the highest, lowest and average of the day's 24 hourly
        temperatures as they were forecast 48 hours before each hour, in C.

    Raises
    ------
    ValueError
        If the reply is not whole, as hours_by_day() says.
    """
    by_day = hours_by_day(raw, [TEMPERATURE_48H_BEFORE], days)[TEMPERATURE_48H_BEFORE]
    return pd.DataFrame(
        {
            "temp_max_forecast": by_day.max(),
            "temp_min_forecast": by_day.min(),
            "temp_mean_forecast": by_day.mean().round(2),
        }
    ).reset_index()


def read_weather(raw, days) -> pd.DataFrame:
    """Read the other weather from a reply of Open-Meteo's: humidity, sun, cloud and rain.

    Parameters
    ----------
    raw : bytes
        The reply as downloaded, which hours_by_day() reads.
    days : pd.DatetimeIndex
        The days that were asked for.

    Returns
    -------
    pd.DataFrame
        One row per day, in order: date, then the columns WEATHER names, each worked out
        from the day's 24 hourly values as they were forecast 48 hours before each hour.

    Raises
    ------
    ValueError
        If the reply is not whole, as hours_by_day() says.
    """
    by_day = hours_by_day(raw, [name for name, _ in WEATHER.values()], days)
    return pd.DataFrame(
        {column: by_day[name].agg(how).round(2) for column, (name, how) in WEATHER.items()}
    ).reset_index()


def read_holidays(raw) -> pd.DataFrame:
    """Read the Cabinet Office's list of Japan's public holidays.

    Parameters
    ----------
    raw : bytes
        The file as downloaded: Shift-JIS, a header line, then one line per holiday holding
        its day ("2021/4/29") and its name.

    Returns
    -------
    pd.DataFrame
        One row per holiday: date. A day off given in place of a holiday is one too.
    """
    lines = raw.decode("cp932").splitlines()[1:]
    days = [line.split(",")[0] for line in lines if line]
    return pd.DataFrame({"date": pd.to_datetime(days, format="%Y/%m/%d")})


def add_day_before(days, earlier, holidays) -> pd.DataFrame:
    """Add to each of a month's days what was forecast for the day before it.

    Parameters
    ----------
    days : pd.DataFrame
        Every day of a month, in order, with the columns DAY_BEFORE takes from.
    earlier : pd.DataFrame or None
        The month before, as the store holds it, or None if the store does not go back so far.
    holidays : pd.DataFrame
        The public holidays ("date"), as read_holidays() gives them.

    Returns
    -------
    pd.DataFrame
        The same days with the columns DAY_BEFORE names added. The 1st of the month gets the
        values of the month before's last day, or empty cells if there is none. Whether the day
        before was a holiday comes from the list, so it is never empty.
    """
    forecasts = [column for column in DAY_BEFORE.values() if column != "holiday"]
    last = days[:0] if earlier is None else earlier.tail(1)
    shifted = pd.concat([last[forecasts].astype(float), days[forecasts]]).shift(1)
    shifted = shifted.tail(len(days)).reset_index(drop=True).add_prefix("day_before_")
    day_before = days["date"] - pd.Timedelta(days=1)
    return pd.concat([days, shifted], axis="columns").assign(
        day_before_holiday=day_before.isin(holidays["date"])
    )


def reference(named) -> Path:
    """Where the task keeps TEPCO's own forecast of each day's peak.

    Parameters
    ----------
    named : str or Path or None
        The task's folder as it was named on the command line, as store.of() takes it.

    Returns
    -------
    Path
        The folder data/reference in it: beside the store and laid out the same way, so
        store.py's functions read it, but outside the store, so no sandbox is shown it.
    """
    return store.of(named).parent / "reference"


def cached(path, url, download, read) -> pd.DataFrame:
    """Read a published file, downloading it only if downloads/ does not have it yet.

    Parameters
    ----------
    path : Path
        Where the file is kept once it has been downloaded.
    url : str
        Its address.
    download : Callable[[str], bytes]
        The function that fetches an address: download() below, or a test's stand-in.
    read : Callable[[bytes], pd.DataFrame]
        The reader for this kind of file. It raises ValueError if the file is not whole.

    Returns
    -------
    pd.DataFrame
        What the reader made of the file.

    Raises
    ------
    ValueError
        If the file is not whole. A file just downloaded is then not kept, so the next run
        asks for it again: a month's zip fetched before TEPCO has posted its last day must
        not stand in for the month for good.
    """
    held = path.exists()
    raw = path.read_bytes() if held else download(url)
    try:
        found = read(raw)
    except ValueError as error:
        raise ValueError(f"{path if held else url}: {error}") from error
    if not held:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return found


def forecast_url(names, first_day, last_day) -> str:
    """The address of one request to Open-Meteo's archive, for hourly values in Tokyo.

    Parameters
    ----------
    names : list[str]
        Open-Meteo's names for the values to ask for.
    first_day, last_day : pd.Timestamp
        The first and the last day to ask for.

    Returns
    -------
    str
        The address, with the days in Tokyo time.
    """
    query = dict(
        latitude=TOKYO[0],
        longitude=TOKYO[1],
        hourly=",".join(names),
        start_date=f"{first_day:%Y-%m-%d}",
        end_date=f"{last_day:%Y-%m-%d}",
        timezone="Asia/Tokyo",
    )
    return f"{OPEN_METEO_URL}?{urllib.parse.urlencode(query)}"


def build(named, today, download) -> list[str]:
    """Add to a task's store every whole month it does not hold yet.

    Parameters
    ----------
    named : str or Path or None
        The task's folder as it was named on the command line, as store.of() takes it.
    today : pd.Timestamp
        Today's date in Tokyo. The newest month asked for is the one before today's.
    download : Callable[[str], bytes]
        The function that fetches an address: download() below, or a test's stand-in.

    Returns
    -------
    list[str]
        The months added, oldest first, written like "2021-04". A month the store already
        holds is not asked for and not written again.

    Raises
    ------
    ValueError
        If a source cannot give a whole month: a file is missing or a day has no value. The
        months before that one have been written, and that month and the later ones have not.
        If a reply of Open-Meteo's does not hold every day asked for, no month has been
        written.
    """
    target = settings.read(named)["target"]  # stops here if the folder is not a task
    store_folder = store.of(named)
    downloads = store_folder.parent / "downloads"
    newest = str(pd.Period(today, "M") - 1)  # the newest month that has ended
    have = store.months(store_folder)
    wanted = [
        str(month)
        for month in pd.period_range(FIRST_MONTH, newest, freq="M")
        if str(month) not in have
    ]
    if not wanted:
        return []

    # The holidays: one small file. It lists every holiday to the end of next year, and the
    # Cabinet Office adds a year to it each year, so it is fetched once in each year.
    holidays = cached(
        downloads / f"syukujitsu-{today.year}.csv", HOLIDAYS_URL, download, read_holidays
    )
    # The forecasts: one request for the temperatures and one for the other weather, each for
    # all the days this run adds. A reply that stops short of them is refused here, before
    # any month is written, and is not kept.
    first_day, last_day = days_of(wanted[0])[0], days_of(wanted[-1])[-1]
    span = f"{wanted[0]}_{wanted[-1]}"
    temperatures = cached(
        downloads / f"open-meteo_{span}.json",
        forecast_url([TEMPERATURE_48H_BEFORE], first_day, last_day),
        download,
        lambda raw: read_temperatures(raw, pd.date_range(first_day, last_day)),
    )
    # The other weather starts later. Days before it are not asked for, and get empty cells
    weather = pd.DataFrame({column: pd.Series(dtype=float) for column in WEATHER})
    weather.insert(0, "date", pd.Series(dtype="datetime64[ns]"))
    weather_first = max(first_day, WEATHER_FROM)
    if weather_first <= last_day:
        weather = cached(
            downloads / f"open-meteo-weather_{span}.json",
            forecast_url([name for name, _ in WEATHER.values()], weather_first, last_day),
            download,
            lambda raw: read_weather(raw, pd.date_range(weather_first, last_day)),
        )

    for month in wanted:
        # The peaks: a yearly file up to 2022-03, and from 2022-04 the month's zip, which
        # holds TEPCO's own forecast too.
        if month < ZIPS_FROM:
            name = f"juyo-{month[:4]}.csv"
            peaks_found = cached(downloads / name, TEPCO_URL + name, download, read_yearly)
        else:
            name = f"{month.replace('-', '')}_power_usage.zip"
            peaks_found = cached(
                downloads / name,
                TEPCO_URL + name,
                download,
                lambda raw, month=month: read_month(raw, month),
            )
        days = pd.DataFrame({"date": days_of(month)})
        days = days.merge(peaks_found[["date", "peak"]], how="left", on="date")
        days = days.merge(temperatures, how="left", on="date")
        days = days.merge(weather, how="left", on="date")
        days["holiday"] = days["date"].isin(holidays["date"])
        # No day goes into the store without its peak: a yearly file may be whole and
        # still not reach this month.
        missing = days["date"][days["peak"].isna()]
        if len(missing):
            raise ValueError(f"{missing.iloc[0]:%Y-%m-%d} has no peak")
        # months are added oldest first, so the month before is in the store by now
        earlier = str(pd.Period(month) - 1)
        in_store = earlier in store.months(store_folder)
        days = add_day_before(
            days, store.read(store_folder, [earlier]) if in_store else None, holidays
        )
        # TEPCO's forecast goes beside the store, never into it: a sandbox is shown the
        # store's month folders and nothing else. It is written first, so a run that stops
        # between the two writes leaves the month out of the store, and the next run
        # writes both again.
        if "tepco_forecast" in peaks_found:
            forecast = days[["date"]].merge(peaks_found[["date", "tepco_forecast"]], on="date")
            store.write(reference(named), month, forecast)
        store.write(store_folder, month, days.rename(columns={"peak": target}))
    return wanted


def download(url) -> bytes:
    """Fetch one address from the internet, with curl. The one place this script uses the network.

    curl, not Python's own urllib, because curl trusts the certificates the Mac's Keychain
    trusts. Python reads its own list, which on Hank's Mac (2026-12-05) did not hold the
    one the Cabinet Office's site needs. The request carries nothing about the person who
    runs it: no name, no address, no key.

    Parameters
    ----------
    url : str
        The address.

    Returns
    -------
    bytes
        What the site served.

    Raises
    ------
    ValueError
        If the site cannot be reached or refuses, for example with a 404 for a month TEPCO
        has not published yet. The line names the address.
    """
    print(f"Downloading {url}", flush=True)
    # --fail: a refusal such as a 404 is an error, not a page to save
    fetched = subprocess.run(
        ["curl", "--silent", "--show-error", "--fail", url], capture_output=True
    )
    if fetched.returncode != 0:
        raise ValueError(f"{url}: {fetched.stderr.decode().strip()}")
    time.sleep(1)  # a pause after each file, so a first build does not ask a site for 60 at once
    return fetched.stdout


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build the TEPCO task's data store: add every whole month it lacks."
    )
    parser.add_argument("--task", metavar="TASK", help="the task's folder: tasks/tepco")
    asked = parser.parse_args()
    store_folder = store.of(asked.task)  # stops here if no task was named, or it is no task
    before = store.months(store_folder)
    try:
        # stops before any download if a setting is missing or misspelt
        build(asked.task, pd.Timestamp.now("Asia/Tokyo").tz_localize(None), download)
        stopped = ""
    except ValueError as error:
        stopped = f"Stopped: {error}. "
    have = store.months(store_folder)
    added = [month for month in have if month not in before]
    said = (
        f"{stopped}Added {len(added)} months"
        + (f" ({added[0]} to {added[-1]})" if added else "")
        + (f". The store, {store_folder}, holds {have[0]} to {have[-1]}." if have else ".")
    )
    if stopped:
        sys.exit(said)  # one line, and the months before the one that failed are in the store
    print(said)
