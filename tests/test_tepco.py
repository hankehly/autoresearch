"""Proves that the TEPCO task's fetch script reads TEPCO's files as they are published, and
builds the data store from them a whole month at a time. It also checks that the task's
brief names the columns of the store so built, and the two plain functions of the task's
by-hand check (tasks/tepco/scripts/check.py), on stores written into the test. Run it from
the repo root:

    uv run pytest tests/test_tepco.py

No test here downloads anything: every file is made up, in the layout the real one has, and
the test file switches the network off for itself (no_network below). The store is built in
a temporary task folder. Of tasks/tepco two files are read, its settings and its brief, and
nothing is written: its data, its record and its champion are never touched. About 2
seconds, and it passes with Docker stopped.

The real files and the real task are checked by hand (tasks/tepco/README.md):
`uv run tasks/tepco/scripts/fetch.py --task tasks/tepco` downloads the files and stops with
one line if a day is missing, and `uv run tasks/tepco/scripts/check.py --task tasks/tepco`
checks the store and scores the champion beside TEPCO's own forecast.
"""

import hashlib
import io
import json
import shutil
import subprocess
import urllib.parse
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

import check
import fetch
import settings
import store

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session", autouse=True)
def images() -> None:
    """Take the place of conftest.py's fixture of the same name, which builds the Docker
    images before the first test. Nothing here uses them, so this file passes with Docker
    stopped."""


@pytest.fixture(scope="module", autouse=True)
def no_network() -> Iterator[None]:
    """Switch the network off for this test file. The fetch script reaches the internet
    one way, by running curl, so here a run of curl fails. Every other program runs."""
    run = subprocess.run

    def refuse_curl(command, *args, **kwargs) -> subprocess.CompletedProcess:
        assert command[0] != "curl", f"a test asked for the network: {command[-1]}"
        return run(command, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(subprocess, "run", refuse_curl)
        yield


def test_the_scripts_own_download_runs_curl_which_this_file_has_switched_off():
    with pytest.raises(AssertionError, match="asked for the network"):
        fetch.download("https://www.tepco.co.jp/forecast/html/images/juyo-2021.csv")


def as_tepco_serves_it(text) -> bytes:
    """Turn text typed into this file into the bytes of a file from TEPCO's site.

    Parameters
    ----------
    text : str
        The file's lines, typed with Python's line ends.

    Returns
    -------
    bytes
        The same lines in Shift-JIS, each ending with a carriage return and a line feed.
    """
    return text.replace("\n", "\r\n").encode("cp932")


def hourly_rows(day, values) -> str:
    """The rows of an hourly table for one day, as TEPCO writes them.

    Parameters
    ----------
    day : str
        The day as TEPCO writes it, with no leading zeros: "2021/4/1".
    values : list[int]
        The day's 24 hourly averages, in 万kW, from the hour starting 0:00.

    Returns
    -------
    str
        One line per hour: "2021/4/1,0:00,2529".
    """
    return "".join(f"{day},{hour}:00,{value}\n" for hour, value in enumerate(values))


# --- The yearly files, 2016-04 to 2022-12: one hourly table --------------------------------------
# A year's file starts with a line saying when it was updated, then an empty line, then one
# table with a row per hour. Values are in 万kW (10 MW): 3,184 万kW is 31.84 GW.

# 24 hourly averages each. The highest of the first day is 3866, at 9:00, and of the second
# 3184, at 18:00: neither is the day's first or last value.
FIRST_DAY = [2529, 2443, 2455, 2507, 2569, 2717, 2993, 3285, 3644, 3866, 3800, 3758]
FIRST_DAY += [3633, 3673, 3563, 3443, 3467, 3533, 3724, 3698, 3606, 3447, 3274, 3080]
SECOND_DAY = [2301, 2250, 2241, 2260, 2302, 2399, 2551, 2702, 2856, 2950, 2988, 2990]
SECOND_DAY += [2975, 2960, 2954, 2968, 3040, 3150, 3184, 3120, 3010, 2890, 2700, 2520]

YEARLY = (
    "2023/1/1 18:10 UPDATE\n"
    "\n"
    "DATE,TIME,実績(万kW)\n"
    + hourly_rows("2021/4/1", FIRST_DAY)
    + hourly_rows("2021/4/2", SECOND_DAY)
)


def test_a_yearly_file_gives_each_days_peak_the_highest_of_its_24_hourly_averages_in_gw():
    peaks = fetch.read_yearly(as_tepco_serves_it(YEARLY))
    assert peaks.to_dict("list") == {
        "date": [pd.Timestamp("2021-04-01"), pd.Timestamp("2021-04-02")],
        "peak": [38.66, 31.84],
    }


def test_a_day_with_an_hour_missing_is_refused_and_named():
    short = YEARLY.replace("2021/4/2,18:00,3184\n", "")  # the second day's highest hour
    assert short != YEARLY
    with pytest.raises(ValueError, match="2021-04-02") as refused:
        fetch.read_yearly(as_tepco_serves_it(short))
    assert "23" in str(refused.value)  # how many hourly values the day has


# --- The monthly files, from 2022-04: a zip of one file per day, each a stack of tables ---------
# A day's file holds 11 small tables, one after another with an empty line between them.
# Two are needed: the hourly table, the 5th, and TEPCO's own forecast of the day's peak,
# the 2nd. Others look much like them. The table of 5-minute values has the hourly table's
# first two column names, and its values are higher than any hourly average. The forecast
# of the next day's peak has the forecast's column names with 翌日の ("the next day's") put
# first. The hourly table's own 4th column is a forecast for each hour.
# This file has the real layout, with made-up numbers and only 4 of the 288 5-minute rows.
DAILY = """\
2022/4/1 23:55 UPDATE
ピーク時供給力(万kW),時間帯,供給力情報更新日,供給力情報更新時刻,ピーク時予備率(%),ピーク時使用率(%)
4471,9:00～10:00,4/1,23:20,15,86

予想最大電力(万kW),時間帯,予想最大電力情報更新日,予想最大電力情報更新時刻
3887,9:00～10:00,4/1,23:20

使用率ピーク時供給力(万kW),時間帯,供給力情報更新日,供給力情報更新時刻,使用率ピーク時予備率(%),使用率ピーク時使用率(%)
4253,8:00～9:00,4/1,23:20,15,87

使用率ピーク時予想電力(万kW),時間帯,予想電力情報更新日,予想電力情報更新時刻
3701,8:00～9:00,4/1,23:20

DATE,TIME,当日実績(万kW),予測値(万kW),使用率(%),供給力(万kW)
2022/4/1,0:00,2529,2488,81,3114
2022/4/1,1:00,2443,2435,79,3088
2022/4/1,2:00,2455,2435,79,3088
2022/4/1,3:00,2507,2467,80,3121
2022/4/1,4:00,2569,2528,82,3124
2022/4/1,5:00,2717,2666,83,3268
2022/4/1,6:00,2993,2931,82,3616
2022/4/1,7:00,3285,3259,84,3872
2022/4/1,8:00,3644,3701,85,4253
2022/4/1,9:00,3866,3887,86,4471
2022/4/1,10:00,3800,3854,84,4512
2022/4/1,11:00,3758,3823,82,4537
2022/4/1,12:00,3633,3569,82,4397
2022/4/1,13:00,3673,3609,81,4485
2022/4/1,14:00,3563,3551,79,4490
2022/4/1,15:00,3443,3550,76,4530
2022/4/1,16:00,3467,3500,75,4622
2022/4/1,17:00,3533,3505,80,4367
2022/4/1,18:00,3724,3639,85,4333
2022/4/1,19:00,3698,3591,84,4358
2022/4/1,20:00,3606,3549,84,4289
2022/4/1,21:00,3447,3396,82,4198
2022/4/1,22:00,3274,3252,78,4191
2022/4/1,23:00,3080,3068,74,4159

最大使用率(%),時間帯
86,9:00～10:00

翌日のピーク時供給力(万kW),時間帯,供給力情報更新日,供給力情報更新時刻,ピーク時予備率(%),ピーク時使用率(%)
4018,18:00～19:00,4/2,0:50,17,85

翌日の予想最大電力(万kW),時間帯,予想最大電力情報更新日,予想最大電力情報更新時刻
3424,18:00～19:00,4/2,0:50

翌日の使用率ピーク時供給力(万kW),時間帯,供給力情報更新日,供給力情報更新時刻,使用率ピーク時予備率(%),使用率ピーク時使用率(%)
4018,18:00～19:00,4/2,0:50,17,85

翌日の使用率ピーク時予想電力(万kW),時間帯,予想電力情報更新日,予想電力情報更新時刻
3424,18:00～19:00,4/2,0:50

DATE,TIME,当日実績(５分間隔値)(万kW),太陽光発電実績(５分間隔値)(万kW),太陽光発電量(電力使用量に対する割合)(%)
2022/4/1,9:00,3871,601,15
2022/4/1,9:05,3899,623,15
2022/4/1,9:10,3880,640,16
2022/4/1,9:15,3862,655,16
"""


def test_a_daily_file_gives_the_peak_from_its_hourly_table_and_tepcos_forecast_of_that_peak():
    day = fetch.read_daily(as_tepco_serves_it(DAILY))
    assert (
        day
        == {
            "date": pd.Timestamp("2022-04-01"),
            "peak": 38.66,  # not 38.99, the highest 5-minute value, or 38.87, the highest hourly forecast
            "tepco_forecast": 38.87,  # not 34.24, the forecast of the next day's peak
        }
    )


def test_the_made_up_files_are_shift_jis_as_tepcos_are():
    # so the tests above show the reader turning Shift-JIS into text: it finds each table
    # by a header written in Japanese
    with pytest.raises(UnicodeDecodeError):
        as_tepco_serves_it(DAILY).decode("utf-8")
    with pytest.raises(UnicodeDecodeError):
        as_tepco_serves_it(YEARLY).decode("utf-8")


def daily_file(day, lift=0) -> bytes:
    """A made-up day's file: the file above, moved to another day.

    Parameters
    ----------
    day : pd.Timestamp
        The day the file is for.
    lift : int
        How much to add to the 9:00 average and to TEPCO's forecast, in 万kW, so that days
        can be told apart. 9:00 is the highest hour, so the day's peak rises by as much.

    Returns
    -------
    bytes
        The file as TEPCO serves it. Its peak is 38.66 GW and its forecast 38.87 GW, each
        plus the lift.
    """
    text = DAILY.replace("2022/4/1,", f"{day.year}/{day.month}/{day.day},")
    text = text.replace(",9:00,3866,", f",9:00,{3866 + lift},")
    text = text.replace("\n3887,9:00～10:00", f"\n{3887 + lift},9:00～10:00")
    return as_tepco_serves_it(text)


def monthly_zip(month, leave_out=(), lift=0) -> bytes:
    """A made-up monthly zip: one file per day, named as TEPCO names them.

    Parameters
    ----------
    month : str
        The month, written like "2022-04".
    leave_out : tuple[str, ...]
        Days to leave out of the zip, written like "2022-04-30".
    lift : int
        How much to add to every day's peak and forecast, in 万kW.

    Returns
    -------
    bytes
        The zip. The file of day n of the month has a lift of n more, so with no lift the
        peak of the 1st is 38.67 GW and of the 30th 38.96 GW.
    """
    made = io.BytesIO()
    with zipfile.ZipFile(made, "w") as zipped:
        for day in pd.date_range(f"{month}-01", periods=pd.Period(month).days_in_month):
            if f"{day:%Y-%m-%d}" not in leave_out:
                zipped.writestr(
                    f"{day:%Y%m%d}_power_usage.csv", daily_file(day, lift=lift + day.day)
                )
    return made.getvalue()


def test_a_monthly_zip_gives_every_day_of_its_month():
    days = fetch.read_month(monthly_zip("2022-04"), "2022-04")
    assert list(days.columns) == ["date", "peak", "tepco_forecast"]
    assert list(days["date"]) == list(pd.date_range("2022-04-01", "2022-04-30"))
    assert days["peak"].tolist()[::29] == [38.67, 38.96]  # the 1st and the 30th
    assert days["tepco_forecast"].tolist()[::29] == [38.88, 39.17]


def test_a_monthly_zip_with_a_day_left_out_is_refused_and_the_day_named():
    with pytest.raises(ValueError, match="2022-04-30"):
        fetch.read_month(monthly_zip("2022-04", leave_out=("2022-04-30",)), "2022-04")


# --- The temperatures: Open-Meteo's archive of earlier forecasts -----------------------------
# The archive gives, for each hour, the temperature as it was forecast some days before.
# The store holds the forecast made 48 hours before each hour, `temperature_2m_previous_day2`:
# for every hour of a day that is before 10:00 the day before, the prediction time. The
# forecast made 24 hours before is not known by then, and neither is the last one.


def forecast_file(days) -> bytes:
    """A made-up reply from Open-Meteo, laid out as the real one is.

    Parameters
    ----------
    days : dict[str, list]
        For each day, written like "2021-04-01", its 24 hourly temperatures as forecast 48
        hours before, in C, from the hour starting 00:00. None is an hour with no forecast.

    Returns
    -------
    bytes
        The reply, as JSON. It also holds the forecast made 24 hours before and the last
        one, each a made-up 30 C or more, which the store must never hold.
    """
    times = [f"{day}T{hour:02d}:00" for day in days for hour in range(24)]
    two_days_before = [value for values in days.values() for value in values]
    reply = {
        "latitude": 35.7,
        "longitude": 139.6875,
        "timezone": "Asia/Tokyo",
        "hourly_units": {"time": "iso8601", "temperature_2m_previous_day2": "°C"},
        "hourly": {
            "time": times,
            "temperature_2m": [30.0] * len(times),
            "temperature_2m_previous_day1": [35.0] * len(times),
            "temperature_2m_previous_day2": two_days_before,
        },
    }
    return json.dumps(reply).encode()


# 11 hours at 10.0, one at 8.0, 11 at 20.0 and one at 22.0: they add up to 360, so the average is 15.0
MILD_DAY = [10.0] * 5 + [8.0] + [10.0] * 6 + [20.0] * 3 + [22.0] + [20.0] * 8
# 23 hours at 5.5 and one at 6.7: they add up to 133.2, so the average is 5.55
COLD_DAY = [5.5] * 20 + [6.7] + [5.5] * 3


def test_a_days_temperatures_are_the_highest_lowest_and_average_of_its_24_two_day_ahead_values():
    raw = forecast_file({"2021-04-01": MILD_DAY, "2021-04-02": COLD_DAY})
    asked = pd.date_range("2021-04-01", "2021-04-02")
    assert fetch.read_temperatures(raw, asked).to_dict("list") == {
        "date": [pd.Timestamp("2021-04-01"), pd.Timestamp("2021-04-02")],
        "temp_max_forecast": [22.0, 6.7],
        "temp_min_forecast": [8.0, 5.5],
        "temp_mean_forecast": [15.0, 5.55],
    }


def test_a_day_with_an_hour_that_has_no_forecast_is_refused_and_named():
    gap = [*COLD_DAY[:23], None]
    asked = pd.date_range("2021-04-01", "2021-04-02")
    with pytest.raises(ValueError, match="2021-04-02"):
        fetch.read_temperatures(forecast_file({"2021-04-01": MILD_DAY, "2021-04-02": gap}), asked)


def test_a_reply_that_stops_before_the_last_day_asked_for_is_refused_and_the_day_named():
    asked = pd.date_range("2021-04-01", "2021-04-03")
    with pytest.raises(ValueError, match="no forecast for 2021-04-03"):
        fetch.read_temperatures(
            forecast_file({"2021-04-01": MILD_DAY, "2021-04-02": COLD_DAY}), asked
        )


# --- The other weather: humidity, sun, cloud and rain, from the same archive -----------------------
# Asked for apart from the temperatures, and forecast just as early. The archive holds them for
# whole days from 2022-07-04 only, so the store's earlier days have those four cells empty.

OTHER_WEATHER = [
    "relative_humidity_2m_previous_day2",
    "shortwave_radiation_previous_day2",
    "cloud_cover_previous_day2",
    "precipitation_previous_day2",
]


def weather_file(days) -> bytes:
    """A made-up reply from Open-Meteo for the other weather: every day the same.

    Parameters
    ----------
    days : pd.DatetimeIndex
        The days it covers.

    Returns
    -------
    bytes
        The reply, as JSON. Of a day's 24 hours, 12 have humidity 60% and 12 have 81%, 6
        have sun at 400 W/m2, 8 are wholly under cloud, and 2 have 1.5 mm of rain each.
    """
    day = {
        "relative_humidity_2m_previous_day2": [60] * 12 + [81] * 12,
        "shortwave_radiation_previous_day2": [0.0] * 9 + [400.0] * 6 + [0.0] * 9,
        "cloud_cover_previous_day2": [0] * 16 + [100] * 8,
        "precipitation_previous_day2": [0.0] * 20 + [1.5] * 2 + [0.0] * 2,
    }
    times = [f"{date:%Y-%m-%d}T{hour:02d}:00" for date in days for hour in range(24)]
    hourly = {name: values * len(days) for name, values in day.items()}
    return json.dumps({"hourly": {"time": times, **hourly}}).encode()


# the forecasts of the day before that a store of these days has from its second day on
DAY_BEFORE_TEMPERATURES = [f"day_before_temp_{kind}_forecast" for kind in ("max", "min", "mean")]

# what the made-up day comes to
WEATHER_DAY = {
    "humidity_mean_forecast": 70.5,
    "solar_mean_forecast": 100.0,
    "cloud_mean_forecast": 33.33,
    "rain_total_forecast": 3.0,
}


def test_a_days_other_weather_is_three_averages_and_the_total_rain_of_its_24_hours():
    asked = pd.date_range("2022-07-04", "2022-07-05")
    weather = fetch.read_weather(weather_file(asked), asked)
    assert list(weather["date"]) == list(asked)
    assert weather.drop(columns="date").to_dict("records") == [WEATHER_DAY, WEATHER_DAY]


@pytest.mark.parametrize("name", OTHER_WEATHER)
def test_a_day_that_lacks_one_hour_of_one_kind_of_weather_is_refused_and_named(name):
    asked = pd.date_range("2022-07-04", "2022-07-05")
    reply = json.loads(weather_file(asked))
    reply["hourly"][name][-1] = None
    with pytest.raises(ValueError, match="2022-07-05 has 23 hourly forecasts"):
        fetch.read_weather(json.dumps(reply).encode(), asked)


# --- The holidays: the Cabinet Office's list ----------------------------------------------------
# One file of every public holiday in Japan from 1955 to the end of next year, in Shift-JIS:
# the day, then the holiday's name. 休日 ("day off") is a day given in place of a holiday.

HOLIDAYS = """\
国民の祝日・休日月日,国民の祝日・休日名称
2021/4/29,昭和の日
2021/5/3,憲法記念日
2021/5/4,みどりの日
2021/5/5,こどもの日
2022/3/21,春分の日
2022/4/29,昭和の日
2022/5/3,憲法記念日
2022/5/4,みどりの日
2022/5/5,こどもの日
2022/7/18,海の日
2023/1/1,元日
2023/1/2,休日
"""


def test_the_holiday_file_gives_the_public_holidays_as_days():
    holidays = list(fetch.read_holidays(as_tepco_serves_it(HOLIDAYS))["date"])
    assert len(holidays) == 12
    assert pd.Timestamp("2021-04-29") in holidays
    assert pd.Timestamp("2023-01-02") in holidays  # a day off in place of a holiday counts
    assert pd.Timestamp("2021-04-30") not in holidays


# --- Building the store: whole months, from made-up sites ----------------------------------------
# build() is handed the function it downloads with. Here that is a stand-in that serves
# made-up files and notes each address it was asked for, as loop.turn() is handed a stand-in
# agent. The steps below build one store, one after another, as a person's runs would. Each
# step is a fixture that asks for the step before it and records what it saw. A test reads
# its step's record, never the store itself, so it gives the same result alone or in any order.

# The three addresses, typed again here: a test must not take them from the script it checks.
TEPCO = "https://www.tepco.co.jp/forecast/html/images/"
HOLIDAY_LIST = "https://www8.cao.go.jp/chosei/shukujitsu/syukujitsu.csv"
OPEN_METEO = "https://previous-runs-api.open-meteo.com/v1/forecast"


def yearly_file(year) -> bytes:
    """A made-up yearly file: every day of the year, the two typed-in days in turn.

    Parameters
    ----------
    year : int
        The year.

    Returns
    -------
    bytes
        The file as TEPCO serves it. The peak of an odd day of the month is 38.66 GW and
        of an even day 31.84 GW.
    """
    rows = "".join(
        hourly_rows(f"{day.year}/{day.month}/{day.day}", FIRST_DAY if day.day % 2 else SECOND_DAY)
        for day in pd.date_range(f"{year}-01-01", f"{year}-12-31")
    )
    return as_tepco_serves_it(f"{year + 1}/1/1 18:10 UPDATE\n\nDATE,TIME,実績(万kW)\n" + rows)


class Sites:
    """Stand-ins for the three sites: TEPCO's, Open-Meteo's and the Cabinet Office's.

    Parameters
    ----------
    zips : dict[str, bytes]
        The monthly zips TEPCO's site has, by month: {"2022-04": monthly_zip("2022-04")}.
    forecasts_end : str, optional
        The last day Open-Meteo's stand-in has forecasts for, written like "2021-04-29".
        Left out, it has every day it is asked for.
    weather_ends : str, optional
        The same for the other weather alone.

    Attributes
    ----------
    asked : list[str]
        Every address download() was asked for, in order.
    """

    def __init__(self, zips, forecasts_end=None, weather_ends=None) -> None:
        self.zips = zips
        self.weather_ends = weather_ends
        self.forecasts_end = forecasts_end
        self.asked = []

    def download(self, url) -> bytes:
        """Serve one made-up file, as fetch.download() would fetch a real one.

        Parameters
        ----------
        url : str
            The address asked for.

        Returns
        -------
        bytes
            The file. Open-Meteo's stand-in answers for the days it was asked for, and
            only for two-day-ahead forecasts: of the temperature, where an odd day of the
            month is the mild day and an even day the cold one, or of the other weather.
        """
        self.asked.append(url)
        if url == HOLIDAY_LIST:
            return as_tepco_serves_it(HOLIDAYS)
        if url.startswith(OPEN_METEO + "?"):
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
            assert query["timezone"] == ["Asia/Tokyo"]
            end = self.forecasts_end or query["end_date"][0]
            days = pd.date_range(query["start_date"][0], end)
            if query["hourly"] == [",".join(OTHER_WEATHER)]:
                return weather_file(days[days <= (self.weather_ends or end)])
            assert query["hourly"] == ["temperature_2m_previous_day2"]
            return forecast_file(
                {f"{day:%Y-%m-%d}": MILD_DAY if day.day % 2 else COLD_DAY for day in days}
            )
        name = url.removeprefix(TEPCO)
        if name in ("juyo-2021.csv", "juyo-2022.csv"):
            return yearly_file(int(name[5:9]))
        return self.zips[f"{name[:4]}-{name[4:6]}"]  # 202204_power_usage.zip


def files(folder) -> dict[str, str]:
    """What a folder holds: each file under it by name, with the SHA-256 of its bytes."""
    return {
        str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def empty_task(folder) -> Path:
    """Make an empty folder a task with the TEPCO task's settings, and no data."""
    shutil.copy(ROOT / "tasks" / "tepco" / "task.toml", folder / "task.toml")
    return folder


@pytest.fixture(scope="module")
def tepco_task(tmp_path_factory) -> Path:
    """The task folder the steps below build one store in."""
    return empty_task(tmp_path_factory.mktemp("tepco"))


@pytest.fixture(scope="module")
def first_build(tepco_task) -> dict:
    """Build the store for the first time, on 2022-06-15: 2022-05 is the newest month that
    has ended."""
    sites = Sites({month: monthly_zip(month) for month in ("2022-04", "2022-05")})
    added = fetch.build(tepco_task, pd.Timestamp("2022-06-15"), sites.download)
    folder = store.of(tepco_task)
    stored = store.months(folder)
    reference = fetch.reference(tepco_task)
    return dict(
        added=added,
        asked=sites.asked,
        months=stored,
        days=store.read(folder, stored),
        reference_months=store.months(reference),
        reference=store.read(reference, store.months(reference)),
        store_files=files(folder),
        downloads=sorted(files(folder.parent / "downloads")),
    )


def test_the_first_build_writes_every_month_from_2021_04_to_the_newest_that_has_ended(first_build):
    expected = [str(month) for month in pd.period_range("2021-04", "2022-05", freq="M")]
    assert len(expected) == 14
    assert first_build["added"] == expected
    assert first_build["months"] == expected


def test_the_store_holds_one_row_for_every_day_with_no_day_missing(first_build):
    assert list(first_build["days"]["date"]) == list(pd.date_range("2021-04-01", "2022-05-31"))
    # the other weather's forecasts start after these days, and the first day has no day before it
    days = first_build["days"].drop(columns=[*WEATHER_DAY, "day_before_humidity_mean_forecast"])
    assert not days[1:].isna().any().any()
    assert list(days.columns[days[:1].isna().any()]) == DAY_BEFORE_TEMPERATURES


def test_the_store_holds_the_date_the_peak_the_forecasts_a_holiday_flag_and_the_day_before(
    first_build,
):
    days = first_build["days"]
    assert {name: str(kind) for name, kind in days.dtypes.items()} == {
        "date": "datetime64[ns]",
        "peak": "float64",  # the target, under the name the task's settings give it
        "temp_max_forecast": "float64",
        "temp_min_forecast": "float64",
        "temp_mean_forecast": "float64",
        "humidity_mean_forecast": "float64",  # the same kind when a month's cells are all empty
        "solar_mean_forecast": "float64",
        "cloud_mean_forecast": "float64",
        "rain_total_forecast": "float64",
        "holiday": "bool",
        "day_before_temp_max_forecast": "float64",
        "day_before_temp_min_forecast": "float64",
        "day_before_temp_mean_forecast": "float64",
        "day_before_humidity_mean_forecast": "float64",
        "day_before_holiday": "bool",
    }


def test_a_stored_day_holds_its_peak_its_two_day_ahead_temperatures_and_its_holiday_flag(
    first_build,
):
    days = first_build["days"].set_index("date").drop(columns=list(WEATHER_DAY))
    days = days.loc[:, ~days.columns.str.startswith("day_before_")]  # these have tests of their own
    # an odd day from a yearly file, an even one, and the 29th from a monthly zip
    assert days.loc["2021-04-01"].to_dict() == {
        "peak": 38.66,
        "temp_max_forecast": 22.0,
        "temp_min_forecast": 8.0,
        "temp_mean_forecast": 15.0,
        "holiday": False,
    }
    assert days.loc["2022-03-30"].to_dict() == {
        "peak": 31.84,
        "temp_max_forecast": 6.7,
        "temp_min_forecast": 5.5,
        "temp_mean_forecast": 5.55,
        "holiday": False,
    }
    assert days.loc["2022-04-29"].to_dict() == {
        "peak": 38.95,
        "temp_max_forecast": 22.0,
        "temp_min_forecast": 8.0,
        "temp_mean_forecast": 15.0,
        "holiday": True,
    }


def test_each_day_holds_the_forecasts_and_the_holiday_flag_of_the_day_before(first_build):
    # an odd day of the month is the mild day and an even day the cold one, and the store runs
    # over 14 months, so this covers the 1st of a month too
    days = first_build["days"]
    for column in ("temp_max_forecast", "temp_min_forecast", "temp_mean_forecast", "holiday"):
        assert list(days[f"day_before_{column}"][1:]) == list(days[column][:-1]), column
    holds = days.set_index("date")
    assert holds.loc["2022-05-01", "day_before_temp_max_forecast"] == 6.7  # 2022-04-30's
    assert holds.loc["2022-04-30", "day_before_holiday"]  # 2022-04-29 is one
    assert not holds.loc["2021-04-01", "day_before_holiday"]  # the list says so, not the store


def test_the_other_weather_is_empty_on_every_day_before_its_forecasts_start(first_build):
    # the store ends at 2022-05 here, and no request is made for weather that is not there
    assert first_build["days"][list(WEATHER_DAY)].isna().all().all()


def test_the_holiday_flag_is_set_on_the_public_holidays_and_on_no_other_day(first_build):
    days = first_build["days"]
    # the 9 made-up holidays from 2021-04 to 2022-05
    assert [f"{day:%Y-%m-%d}" for day in days["date"][days["holiday"]]] == [
        "2021-04-29",
        "2021-05-03",
        "2021-05-04",
        "2021-05-05",
        "2022-03-21",
        "2022-04-29",
        "2022-05-03",
        "2022-05-04",
        "2022-05-05",
    ]


def test_tepcos_forecast_is_saved_outside_the_store_for_the_months_that_have_one(first_build):
    assert first_build["reference_months"] == ["2022-04", "2022-05"]
    reference = first_build["reference"]
    assert list(reference.columns) == ["date", "tepco_forecast"]
    assert list(reference["date"]) == list(pd.date_range("2022-04-01", "2022-05-31"))
    assert reference["tepco_forecast"].tolist()[::60] == [38.88, 39.18]  # 2022-04-01, 2022-05-31
    # the store's files are its month folders' and nothing else, so no sandbox is shown the forecast
    assert sorted(first_build["store_files"]) == [
        f"month={month}/part.parquet" for month in first_build["months"]
    ]
    assert "tepco_forecast" not in first_build["days"].columns


def test_the_first_build_asks_for_each_file_once(first_build):
    weather = (
        OPEN_METEO + "?latitude=35.6895&longitude=139.6917&hourly=temperature_2m_previous_day2"
        "&start_date=2021-04-01&end_date=2022-05-31&timezone=Asia%2FTokyo"
    )
    assert sorted(first_build["asked"]) == sorted(
        [
            HOLIDAY_LIST,
            weather,
            TEPCO + "juyo-2021.csv",  # once, though 9 months are read from it
            TEPCO + "juyo-2022.csv",
            TEPCO + "202204_power_usage.zip",
            TEPCO + "202205_power_usage.zip",
        ]
    )


@pytest.fixture(scope="module")
def a_month_later(tepco_task, first_build) -> dict:
    """Run again on 2022-07-15: one more month, 2022-06, has ended. TEPCO's site now serves
    other numbers for 2022-04 and 2022-05, which the store already holds."""
    changed = {month: monthly_zip(month, lift=500) for month in ("2022-04", "2022-05")}
    sites = Sites({**changed, "2022-06": monthly_zip("2022-06")})
    added = fetch.build(tepco_task, pd.Timestamp("2022-07-15"), sites.download)
    folder = store.of(tepco_task)
    return dict(
        added=added,
        asked=sites.asked,
        months=store.months(folder),
        first_new_day=store.read(folder, ["2022-06"]).iloc[0],
        store_files=files(folder),
        reference_months=store.months(fetch.reference(tepco_task)),
    )


def test_a_later_run_adds_only_the_month_that_has_ended_since(a_month_later):
    assert a_month_later["added"] == ["2022-06"]
    assert a_month_later["months"][-2:] == ["2022-05", "2022-06"]
    assert a_month_later["reference_months"] == ["2022-04", "2022-05", "2022-06"]


def test_a_later_runs_first_day_gets_the_day_before_from_the_month_in_the_store(a_month_later):
    # 2022-05-31 is an odd day, so a mild one, and this run did not ask for its forecasts
    day = a_month_later["first_new_day"]
    assert [day[column] for column in DAY_BEFORE_TEMPERATURES] == [22.0, 8.0, 15.0]


def test_a_later_run_changes_no_month_the_store_already_held(first_build, a_month_later):
    before, after = first_build["store_files"], a_month_later["store_files"]
    assert len(before) == 14
    assert {name: after[name] for name in before} == before


def test_a_later_run_asks_only_for_the_new_month_and_not_for_the_holidays_again(a_month_later):
    weather = (
        OPEN_METEO + "?latitude=35.6895&longitude=139.6917&hourly=temperature_2m_previous_day2"
        "&start_date=2022-06-01&end_date=2022-06-30&timezone=Asia%2FTokyo"
    )
    assert sorted(a_month_later["asked"]) == sorted([weather, TEPCO + "202206_power_usage.zip"])


@pytest.fixture(scope="module")
def nothing_new(tepco_task, a_month_later) -> dict:
    """Run again on 2022-07-31, when no further month has ended."""
    sites = Sites({})
    added = fetch.build(tepco_task, pd.Timestamp("2022-07-31"), sites.download)
    return dict(added=added, asked=sites.asked, store_files=files(store.of(tepco_task)))


def test_a_run_with_no_month_to_add_asks_for_nothing_and_changes_nothing(
    a_month_later, nothing_new
):
    assert nothing_new["added"] == []
    assert nothing_new["asked"] == []
    assert nothing_new["store_files"] == a_month_later["store_files"]


@pytest.fixture(scope="module")
def last_day_not_posted(tepco_task, nothing_new) -> dict:
    """Run on 2022-09-01, when 2022-07 and 2022-08 have ended, but TEPCO's zip for 2022-08
    does not hold the month's last day yet."""
    short = monthly_zip("2022-08", leave_out=("2022-08-31",))
    sites = Sites({"2022-07": monthly_zip("2022-07"), "2022-08": short})
    with pytest.raises(ValueError) as refused:
        fetch.build(tepco_task, pd.Timestamp("2022-09-01"), sites.download)
    folder = store.of(tepco_task)
    return dict(
        refused=str(refused.value),
        asked=sites.asked,
        months=store.months(folder),
        reference_months=store.months(fetch.reference(tepco_task)),
        downloads=sorted(files(folder.parent / "downloads")),
    )


def test_a_month_with_a_day_missing_is_refused_and_the_day_and_the_file_named(last_day_not_posted):
    assert "2022-08-31" in last_day_not_posted["refused"]
    assert TEPCO + "202208_power_usage.zip" in last_day_not_posted["refused"]
    assert len(last_day_not_posted["refused"].splitlines()) == 1


def test_the_month_before_it_is_written_and_no_part_of_the_refused_month_is(last_day_not_posted):
    assert last_day_not_posted["months"][-1] == "2022-07"
    assert last_day_not_posted["reference_months"][-1] == "2022-07"


def test_the_file_with_the_day_missing_is_not_kept_so_the_next_run_asks_for_it_again(
    last_day_not_posted,
):
    downloads = last_day_not_posted["downloads"]
    assert "202207_power_usage.zip" in downloads
    assert "202208_power_usage.zip" not in downloads


@pytest.fixture(scope="module")
def day_posted(tepco_task, last_day_not_posted) -> dict:
    """Run again later on 2022-09-01, once TEPCO's zip for 2022-08 holds every day."""
    sites = Sites({"2022-08": monthly_zip("2022-08")})
    added = fetch.build(tepco_task, pd.Timestamp("2022-09-01"), sites.download)
    folder = store.of(tepco_task)
    stored = store.months(folder)
    return dict(added=added, asked=sites.asked, months=stored, days=store.read(folder, stored))


def test_once_the_day_is_posted_the_next_run_adds_the_month(day_posted):
    assert day_posted["added"] == ["2022-08"]
    assert TEPCO + "202208_power_usage.zip" in day_posted["asked"]
    assert list(day_posted["days"]["date"]) == list(pd.date_range("2021-04-01", "2022-08-31"))


def test_the_other_weather_is_in_the_store_from_the_first_day_it_is_forecast_for(day_posted):
    days = day_posted["days"].set_index("date")[list(WEATHER_DAY)]
    assert days.loc[:"2022-07-03"].isna().all().all()
    assert (days.loc["2022-07-04":] == pd.Series(WEATHER_DAY)).all().all()
    day_before = day_posted["days"].set_index("date")["day_before_humidity_mean_forecast"]
    assert day_before.loc[:"2022-07-04"].isna().all()
    assert (day_before.loc["2022-07-05":] == 70.5).all()


def test_the_other_weather_is_asked_for_from_the_first_day_it_is_forecast_for(last_day_not_posted):
    weather = [url for url in last_day_not_posted["asked"] if "humidity" in url]
    assert weather == [
        OPEN_METEO
        + "?latitude=35.6895&longitude=139.6917&hourly="
        + "%2C".join(OTHER_WEATHER)
        + "&start_date=2022-07-04&end_date=2022-08-31&timezone=Asia%2FTokyo"
    ]
    assert "open-meteo-weather_2022-07_2022-08.json" in last_day_not_posted["downloads"]


@pytest.fixture(scope="module")
def next_year(tepco_task, day_posted) -> dict:
    """Run on 2023-01-10: the four months to 2022-12 have ended, and it is a new year."""
    months = ("2022-09", "2022-10", "2022-11", "2022-12")
    sites = Sites({month: monthly_zip(month) for month in months})
    added = fetch.build(tepco_task, pd.Timestamp("2023-01-10"), sites.download)
    downloads = sorted(files(store.of(tepco_task).parent / "downloads"))
    return dict(added=added, asked=sites.asked, downloads=downloads)


def test_the_first_run_of_a_new_year_asks_for_the_list_of_holidays_again(next_year):
    # the Cabinet Office adds a year to the list each year
    assert next_year["added"] == ["2022-09", "2022-10", "2022-11", "2022-12"]
    assert next_year["asked"].count(HOLIDAY_LIST) == 1
    assert "syukujitsu-2023.csv" in next_year["downloads"]


def test_a_run_after_the_other_weather_starts_asks_for_its_own_months_only(next_year):
    (weather,) = [url for url in next_year["asked"] if "humidity" in url]
    assert "&start_date=2022-09-01&end_date=2022-12-31&" in weather


def test_a_month_with_a_day_that_has_no_forecast_is_not_written_and_the_day_is_named(
    tmp_path_factory,
):
    # a task of its own, on 2021-05-15: 2021-04 is the one month to add. Open-Meteo's reply is
    # whole as far as it goes, but stops a day before the month does
    task = empty_task(tmp_path_factory.mktemp("short"))
    sites = Sites({}, forecasts_end="2021-04-29")
    with pytest.raises(ValueError, match="2021-04-30"):
        fetch.build(task, pd.Timestamp("2021-05-15"), sites.download)
    assert store.months(store.of(task)) == []
    # the short reply is not kept, so the next run asks Open-Meteo again and adds the month
    downloads = store.of(task).parent / "downloads"
    assert sorted(files(downloads)) == ["syukujitsu-2021.csv"]
    later = Sites({})
    assert fetch.build(task, pd.Timestamp("2021-05-15"), later.download) == ["2021-04"]
    assert [url for url in later.asked if url.startswith(OPEN_METEO)] != []


def test_a_month_whose_other_weather_stops_short_is_not_written_and_the_reply_is_not_kept(
    tmp_path_factory,
):
    # the temperatures are whole, and the other weather stops a day before 2022-08 does
    task = empty_task(tmp_path_factory.mktemp("short_weather"))
    months = [f"{month}" for month in pd.period_range("2022-04", "2022-08", freq="M")]
    zips = {month: monthly_zip(month) for month in months}
    sites = Sites(zips, weather_ends="2022-08-30")
    with pytest.raises(ValueError, match="no forecast for 2022-08-31"):
        fetch.build(task, pd.Timestamp("2022-09-15"), sites.download)
    assert store.months(store.of(task)) == []
    kept = sorted(files(store.of(task).parent / "downloads"))
    assert kept == ["open-meteo_2021-04_2022-08.json", "syukujitsu-2022.csv"]


def test_a_reply_kept_from_before_a_value_was_asked_for_is_refused_and_the_value_named():
    asked = pd.date_range("2022-07-04", "2022-07-05")
    old = json.loads(weather_file(asked))
    del old["hourly"]["cloud_cover_previous_day2"]
    with pytest.raises(ValueError, match="the reply has no cloud_cover_previous_day2"):
        fetch.read_weather(json.dumps(old).encode(), asked)


# --- The task's folder: its settings, and what stays out of git ----------------------------------


def test_the_tepco_tasks_settings_are_peak_in_gw_periods_of_6_24_and_12_months_and_a_reveal_lag_of_2():
    # a prediction is finished by 10:00 the day before, when the newest peak TEPCO has posted
    # is from two days before the predicted day
    assert settings.read(ROOT / "tasks" / "tepco") == {
        "target": "peak",
        "unit": "GW",
        "holdout_months": 6,
        "validation_months": 24,
        "practice_months": 12,
        "reveal_lag": 2,
        "challenge_pct": 90,
    }


@pytest.mark.parametrize("folder", ["store", "reference", "downloads"])
def test_the_store_the_reference_and_the_downloaded_files_stay_out_of_git(folder):
    ignored = subprocess.run(
        ["git", "check-ignore", f"tasks/tepco/data/{folder}/a_file"], cwd=ROOT, capture_output=True
    )
    assert ignored.returncode == 0  # 0: git ignores it
    listed = subprocess.run(
        ["git", "ls-files", "tasks/tepco/data"], cwd=ROOT, capture_output=True, text=True
    )
    assert listed.stdout == ""


def test_the_first_build_keeps_each_file_as_it_was_downloaded(first_build):
    assert first_build["downloads"] == [
        "202204_power_usage.zip",
        "202205_power_usage.zip",
        "juyo-2021.csv",
        "juyo-2022.csv",
        "open-meteo_2021-04_2022-05.json",
        "syukujitsu-2022.csv",  # the list of holidays, as it stood in 2022
    ]


# --- The task's brief: what its agent is told about the task ---------------------------------------
# tasks/tepco/agent/program.md. The loop puts its rules and the dates into it each turn.
# Here: it describes the store this file built.

BRIEF = ROOT / "tasks" / "tepco" / "agent" / "program.md"


def test_the_brief_names_every_column_the_store_holds_and_no_other(first_build):
    table_rows = [line for line in BRIEF.read_text().splitlines() if line.startswith("| `")]
    named = [line.split("`")[1] for line in table_rows]  # the name in each row's first cell
    assert named == list(first_build["days"].columns)


def test_the_brief_says_a_model_knows_peaks_only_up_to_two_days_before_the_predicted_day():
    assert "two days before the predicted day" in BRIEF.read_text()


# --- The by-hand check: the store, the champion's practice score and TEPCO's forecast beside it ---
# tasks/tepco/scripts/check.py. Its two plain functions are checked here, on stores written
# into the test. The whole command is run by hand, on the real store: it needs Docker.


def made_up_month(month) -> pd.DataFrame:
    """A made-up month of a store: one row for each of its days, every peak 30.0 GW."""
    return pd.DataFrame({"date": fetch.days_of(month), "peak": 30.0, "holiday": False})


@pytest.fixture
def small_task(tmp_path) -> Path:
    """A task of its own whose store holds two whole months, 2022-04 and 2022-05, with
    TEPCO's forecast for each of their days beside it: 30.0 GW, the day's peak."""
    task = empty_task(tmp_path)
    for month in ("2022-04", "2022-05"):
        days = made_up_month(month)
        store.write(store.of(task), month, days)
        store.write(fetch.reference(task), month, days[["date"]].assign(tepco_forecast=30.0))
    return task


def test_a_store_with_one_row_for_every_day_passes_the_check(small_task):
    days = check.check_store(store.of(small_task))
    assert list(days["date"]) == list(pd.date_range("2022-04-01", "2022-05-31"))


def test_a_store_with_a_day_missing_is_refused_and_the_day_named(small_task):
    days = made_up_month("2022-05")
    store.write(store.of(small_task), "2022-05", days[days["date"] != "2022-05-17"])
    with pytest.raises(ValueError, match="no row for 2022-05-17"):
        check.check_store(store.of(small_task))


def test_a_store_with_a_day_held_twice_is_refused_and_the_day_named(small_task):
    days = made_up_month("2022-05")
    twice = pd.concat([days, days[days["date"] == "2022-05-17"]]).sort_values("date")
    store.write(store.of(small_task), "2022-05", twice)
    with pytest.raises(ValueError, match="2 rows for 2022-05-17"):
        check.check_store(store.of(small_task))


def test_a_store_with_a_month_missing_between_two_others_is_refused_and_the_month_named(
    small_task,
):
    store.write(store.of(small_task), "2022-07", made_up_month("2022-07"))
    with pytest.raises(ValueError, match="no month 2022-06"):
        check.check_store(store.of(small_task))


def test_a_store_with_an_empty_cell_is_refused_and_the_day_and_the_column_named(small_task):
    days = made_up_month("2022-05")
    days.loc[days["date"] == "2022-05-17", "peak"] = None
    store.write(store.of(small_task), "2022-05", days)
    with pytest.raises(ValueError, match="2022-05-17 has no peak"):
        check.check_store(store.of(small_task))


def test_the_other_weather_may_be_empty_before_its_forecasts_start_and_on_no_later_day(small_task):
    folder = store.of(small_task)
    for month in ("2022-04", "2022-05", "2022-06", "2022-07"):
        days = made_up_month(month).assign(humidity_mean_forecast=70.5)
        days.loc[days["date"] < "2022-07-04", "humidity_mean_forecast"] = None
        store.write(folder, month, days)
    assert len(check.check_store(folder)) == 122
    days.loc[days["date"] == "2022-07-04", "humidity_mean_forecast"] = None
    store.write(folder, "2022-07", days)
    with pytest.raises(ValueError, match="2022-07-04 has no humidity_mean_forecast"):
        check.check_store(folder)


@pytest.mark.parametrize(
    "column, first",  # the first day whose day before has a value
    [
        ("day_before_temp_max_forecast", "2021-04-02"),
        ("day_before_temp_min_forecast", "2021-04-02"),
        ("day_before_temp_mean_forecast", "2021-04-02"),
        ("day_before_humidity_mean_forecast", "2022-07-05"),
        ("day_before_holiday", "2021-04-01"),
    ],
)
def test_a_column_of_the_day_before_may_be_empty_until_that_day_has_a_value_and_no_later(
    tmp_path, column, first
):
    days = made_up_month(first[:7]).assign(**{column: 1.0})
    days.loc[days["date"] < first, column] = None
    store.write(tmp_path, first[:7], days)
    assert len(check.check_store(tmp_path)) == len(days)
    days.loc[days["date"] == first, column] = None
    store.write(tmp_path, first[:7], days)
    with pytest.raises(ValueError, match=f"{first} has no {column}"):
        check.check_store(tmp_path)


def test_a_day_in_another_months_folder_is_refused_and_the_day_named(small_task):
    # every day of 2022-05 is there, and so is one of 2022-06, which the judge would score
    # as a day of the month whose folder it is in
    days = pd.concat([made_up_month("2022-05"), made_up_month("2022-06").head(1)])
    store.write(store.of(small_task), "2022-05", days)
    with pytest.raises(ValueError, match="2022-06-01"):
        check.check_store(store.of(small_task))


def test_a_month_whose_rows_are_out_of_order_is_refused_and_the_month_named(small_task):
    # the judge scores a month's rows in the order they are stored
    store.write(store.of(small_task), "2022-05", made_up_month("2022-05").iloc[::-1])
    with pytest.raises(ValueError, match="month=2022-05"):
        check.check_store(store.of(small_task))


def test_the_references_average_miss_is_how_far_tepcos_forecast_was_from_the_peak_on_average(
    small_task,
):
    # 2022-04 has 30 days, each with a peak of 30.0 GW. The forecast is right on 27 of them
    # and off by 1.0, 2.0 and 3.0 GW on the other three, once below the peak: 6.0 GW over 30 days
    forecast = made_up_month("2022-04")[["date"]].assign(tepco_forecast=30.0)
    forecast.loc[[4, 11, 28], "tepco_forecast"] = [31.0, 28.0, 33.0]
    store.write(fetch.reference(small_task), "2022-04", forecast)
    assert check.reference_miss(small_task, ["2022-04"], "peak") == pytest.approx(0.2)
    assert check.reference_miss(small_task, ["2022-05"], "peak") == 0.0  # the other month


def test_the_reference_has_no_average_miss_for_months_tepcos_forecast_does_not_cover(small_task):
    # the forecast exists from 2022-04 only: a period that starts earlier has days without one
    store.write(store.of(small_task), "2022-03", made_up_month("2022-03"))
    assert check.reference_miss(small_task, ["2022-03", "2022-04"], "peak") is None


def test_a_reference_month_that_lacks_one_of_the_stores_days_is_refused(small_task):
    # the two are scored on the same days, so a forecast missing for one day is not passed over
    forecast = made_up_month("2022-04")[["date"]].assign(tepco_forecast=30.0)
    store.write(fetch.reference(small_task), "2022-04", forecast[forecast["date"] != "2022-04-09"])
    with pytest.raises(ValueError, match="2022-04"):
        check.reference_miss(small_task, ["2022-04"], "peak")


def test_a_month_without_one_of_the_other_months_columns_is_refused_and_the_column_named(
    small_task,
):
    # store.need() looks at the newest month only, and a column a month lacks has no empty
    # cell in it: put together, the older month's days would have none
    store.write(store.of(small_task), "2022-04", made_up_month("2022-04").drop(columns="holiday"))
    with pytest.raises(ValueError, match="month=2022-04 has no holiday column"):
        check.check_store(store.of(small_task))


def test_a_reference_month_with_an_empty_forecast_is_refused_and_the_day_named(small_task):
    # an empty cell would be passed over by the average, which would then cover fewer days
    forecast = made_up_month("2022-04")[["date"]].assign(tepco_forecast=30.0)
    forecast.loc[forecast["date"] == "2022-04-09", "tepco_forecast"] = None
    store.write(fetch.reference(small_task), "2022-04", forecast)
    with pytest.raises(ValueError, match="2022-04-09"):
        check.reference_miss(small_task, ["2022-04"], "peak")


def test_a_month_with_a_column_the_newest_month_has_not_is_refused_and_the_column_named(
    small_task,
):
    # put together, every other month's days would have that cell empty
    store.write(store.of(small_task), "2022-04", made_up_month("2022-04").assign(note="x"))
    with pytest.raises(ValueError, match="month=2022-04 has a note column"):
        check.check_store(store.of(small_task))
