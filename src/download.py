"""Step 1: download the open data into data/raw/.

Sources
- CTA bus ridership, daily totals by route (City of Chicago data portal, dataset jyb9-n7fm).
  The portal's old "rows.csv?accessType=DOWNLOAD" export has been retired, so the
  script pages through the standard SODA endpoint instead. Same columns: route, date,
  daytype, rides.
- Daily weather for central Chicago from the Open-Meteo historical archive (free, no key).

Run: py -3 src/download.py
"""
import json
import time
import urllib.request

from config import RAW

RIDES_URL = "https://data.cityofchicago.org/resource/jyb9-n7fm.csv"
PAGE = 200_000
WEATHER_START = "2019-01-01"


def get(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cta-ridership-forecast/1.0"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception as e:  # network hiccup: wait and retry
            if i == tries - 1:
                raise
            print("  retry after error:", e)
            time.sleep(5 * (i + 1))


def download_rides():
    out = RAW / "cta_bus_daily_by_route.csv"
    parts, offset = [], 0
    while True:
        url = (f"{RIDES_URL}?$select=route,date,daytype,rides&$order=date,route"
               f"&$limit={PAGE}&$offset={offset}")
        body = get(url).decode("utf-8")
        lines = body.splitlines()
        header, rows = lines[0], lines[1:]
        if not parts:
            parts.append(header)
        parts.extend(rows)
        print(f"  rides: {offset + len(rows):,} rows")
        if len(rows) < PAGE:
            break
        offset += PAGE
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("saved", out)


def download_weather(end_date):
    out = RAW / "chicago_weather_daily.json"
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=41.88&longitude=-87.63"
           f"&start_date={WEATHER_START}&end_date={end_date}"
           "&daily=temperature_2m_max,precipitation_sum,snowfall_sum&timezone=America%2FChicago")
    data = json.loads(get(url))
    out.write_text(json.dumps(data), encoding="utf-8")
    print("saved", out, len(data["daily"]["time"]), "days")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    download_rides()
    import pandas as pd
    last = pd.read_csv(RAW / "cta_bus_daily_by_route.csv", usecols=["date"])["date"].max()[:10]
    download_weather(last)
