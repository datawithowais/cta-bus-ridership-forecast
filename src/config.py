"""Assumptions and settings for the whole pipeline. Change them here, nowhere else.

ASSUMPTIONS
1. Study period starts 1 January 2022. Earlier years are affected by the 2020-2021
   pandemic collapse and recovery, so they would teach the model a pattern that no
   longer holds.
2. The system total is the sum of all routes reported on a day. Routes that start,
   stop or are renumbered change this total a little; the data quality step lists them.
3. Day type (W weekday, A Saturday, U Sunday or holiday) is CTA's service schedule and
   is known in advance, so the forecast may use it.
4. Holidays: US federal holidays plus the days that usually behave like them on a
   transit network (day after Thanksgiving, Christmas Eve, New Year's Eve).
5. The backtest covers the last 12 months in the data. Each day in that window is a
   forecast origin: using only data up to that day, forecast 1 to 7 days ahead.
   Models are refitted at the start of every month on all data available then.
6. Weather: two versions of the model are tested. "Calendar model" uses no weather.
   "Calendar + weather" uses the weather that actually happened, which is the best a
   perfect weather forecast could do; real gains will be smaller.
   The planning-week forecast uses the calendar model only.
7. The 80% range comes from the backtest errors of the same series and horizon:
   the 10th and 90th percentile of (actual / forecast). It is an empirical range,
   not a statistical guarantee.
8. A snow day is a day with 2.5 cm (about 1 inch) of snowfall or more; a wet day has
   10 mm of rain or more.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Raw downloads go to data/raw/ unless CTA_RAW_DIR points elsewhere (e.g. a bigger drive).
RAW = Path(os.environ.get("CTA_RAW_DIR", ROOT / "data" / "raw"))
OUT = ROOT / "output"
CHARTS = OUT / "charts"
RIDES_FILE = RAW / "cta_bus_daily_by_route.csv"
WEATHER_FILE = RAW / "chicago_weather_daily.json"

STUDY_START = "2022-01-01"
N_ROUTES = 10            # largest routes by rides in the last 12 months
BACKTEST_DAYS = 365
HORIZONS = range(1, 8)   # days ahead; the report focuses on 1 and 7
REPORT_HORIZONS = (1, 7)
INTERVAL = (0.10, 0.90)  # 80% range
SNOW_CM = 2.5
RAIN_MM = 10.0
SYSTEM = "All routes"

SITE = "https://datawithowais.github.io/cta-bus-ridership-forecast"

# Street names of the large routes, for readability only (CTA public route names).
ROUTE_NAMES = {"3": "King Drive", "4": "Cottage Grove", "8": "Halsted", "9": "Ashland",
               "20": "Madison", "22": "Clark", "49": "Western", "53": "Pulaski",
               "66": "Chicago", "77": "Belmont", "79": "79th", "151": "Sheridan"}
