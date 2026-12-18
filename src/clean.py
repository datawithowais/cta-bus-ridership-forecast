"""Step 2: load, check and clean the raw files.

Writes output/data_quality.csv (one row per check) and returns clean tables that the
later steps use.
"""
import json
import re

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

import config as C


def load_rides():
    df = pd.read_csv(C.RIDES_FILE, dtype={"route": str, "daytype": str})
    df["date"] = pd.to_datetime(df["date"].str[:10])
    df["route"] = df["route"].str.strip()
    return df


def load_weather():
    d = json.loads(C.WEATHER_FILE.read_text(encoding="utf-8"))["daily"]
    w = pd.DataFrame(d).rename(columns={"time": "date", "temperature_2m_max": "tmax",
                                         "precipitation_sum": "precip", "snowfall_sum": "snow"})
    w["date"] = pd.to_datetime(w["date"])
    return w.set_index("date")


def holiday_table(start, end):
    """Holidays and holiday-like days, with a short name."""
    cal = USFederalHolidayCalendar()
    h = cal.holidays(start=start, end=end, return_name=True)
    h = pd.Series(h.values, index=h.index)
    extra = {}
    for y in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        thanks = [d for d, n in h.items() if d.year == y and "Thanksgiving" in n]
        if thanks:
            extra[thanks[0] + pd.Timedelta(days=1)] = "Day after Thanksgiving"
        extra[pd.Timestamp(y, 12, 24)] = "Christmas Eve"
        extra[pd.Timestamp(y, 12, 31)] = "New Year's Eve"
    h = pd.concat([h, pd.Series(extra)])
    h = h[~h.index.duplicated(keep="first")].sort_index()
    return h[(h.index >= start) & (h.index <= end)]


def quality_checks(df, weather):
    rows = []

    def add(check, result, comment):
        rows.append({"check": check, "result": result, "comment": comment})

    add("Rows in file", f"{len(df):,}", f"{df['route'].nunique()} route codes, "
        f"{df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y}")

    dup = df.duplicated(["route", "date"], keep=False)
    ndup = int(df[dup].groupby(["route", "date"]).ngroups)
    exact = int(df.duplicated().sum())
    add("Duplicate route-days", f"{ndup:,}",
        f"{exact:,} are exact copies; the rest disagree on rides. Kept the largest value"
        if ndup else "none")

    all_days = pd.date_range(df["date"].min(), df["date"].max())
    missing = all_days.difference(df["date"].unique())
    add("Calendar days with no data at all", f"{len(missing):,}",
        ", ".join(f"{d:%d %b %Y}" for d in missing[:8]) + (" ..." if len(missing) > 8 else "")
        if len(missing) else "none")

    neg = int((df["rides"] < 0).sum())
    zero = int((df["rides"] == 0).sum())
    add("Negative or zero rides", f"{neg:,} / {zero:,}",
        f"the {zero} zero-ride rows are dropped")

    # day type against the calendar
    dow = df["date"].dt.day_of_week
    hol = holiday_table(df["date"].min(), df["date"].max())
    wrong_w = int(((df["daytype"] == "W") & (dow >= 5)).sum())
    wrong_a = int(((df["daytype"] == "A") & (dow != 5)).sum())
    u_weekday_days = df.loc[(df["daytype"] == "U") & (dow < 5), "date"].drop_duplicates()
    u_not_hol = u_weekday_days[~u_weekday_days.isin(hol.index)]
    add("Day type against calendar",
        f"{wrong_w + wrong_a:,} rows",
        f"W on a weekend or A on a non-Saturday; {len(u_weekday_days)} weekdays run as "
        f"Sunday/holiday service, {len(u_not_hol)} of them not in the holiday list")

    # pandemic break
    sysd = df.groupby("date")["rides"].sum()
    sys_type = df.groupby("date")["daytype"].agg(lambda s: s.mode().iat[0])
    w = sysd[sys_type == "W"]
    y19 = w["2019"].mean()
    y20q2 = w["2020-04":"2020-06"].mean()
    add("2020 pandemic break",
        f"{y20q2 / y19:.0%} of 2019",
        f"weekday system rides Apr-Jun 2020 averaged {y20q2:,.0f} against {y19:,.0f} in 2019")
    for y in sorted(set(w.index.year) - {2020}):
        if y >= 2021:
            part = "" if w[str(y)].index.max().month == 12 else f" (to {w.index.max():%B})"
            add(f"Weekday rides {y}{part} vs 2019", f"{w[str(y)].mean() / y19:.0%}",
                f"average weekday {w[str(y)].mean():,.0f}")

    # routes appearing and disappearing in the study period
    s = df[df["date"] >= C.STUDY_START]
    span = s.groupby("route")["date"].agg(["min", "max", "count"])
    first, last = s["date"].min(), s["date"].max()
    started = span[span["min"] > first + pd.Timedelta(days=31)]
    ended = span[span["max"] < last - pd.Timedelta(days=31)]
    add("Routes starting after Jan 2022", f"{len(started)}",
        ", ".join(f"{r} ({d:%b %Y})" for r, d in started["min"].items()) or "none")
    add("Routes ending before the last month", f"{len(ended)}",
        ", ".join(f"{r} ({d:%b %Y})" for r, d in ended["max"].items()) or "none")

    # special route codes (rail shuttles and similar), which come and go with works
    odd = sorted(r for r in s["route"].unique() if not re.fullmatch(r"[A-Z]?\d{1,3}[A-Z]?", r))
    add("Non-standard route codes since 2022", f"{len(odd)}",
        ", ".join(odd) + "; outside the normal route numbering, probably temporary or shuttle "
        "service; counted in the system total only")

    # outliers: route-day far from that route's median for the same day type and month
    s = s.copy()
    s["ym"] = s["date"].dt.to_period("M")
    med = s.groupby(["route", "daytype", "ym"])["rides"].transform("median")
    ratio = s["rides"] / med
    out = s[(ratio < 0.4) | (ratio > 2.5)]
    top_out = out["route"].value_counts()
    add("Outlier route-days since 2022", f"{len(out):,}",
        "rides below 40% or above 250% of the route's median for the same day type and month; "
        f"kept and listed, as they may be disruptions, detours or counting faults; "
        f"{top_out.iat[0]:,} of them on code {top_out.index[0]}")

    # weather coverage
    wmiss = int(weather.isna().any(axis=1).sum())
    add("Weather days", f"{len(weather):,}", f"{wmiss} days with a missing value")
    return pd.DataFrame(rows), out


def clean(df):
    df = df[df["rides"] > 0]
    df = df.sort_values("rides").drop_duplicates(["route", "date"], keep="last")
    return df.sort_values(["date", "route"]).reset_index(drop=True)


def run():
    raw = load_rides()
    weather = load_weather()
    qa, outliers = quality_checks(raw, weather)
    C.OUT.mkdir(parents=True, exist_ok=True)
    qa.to_csv(C.OUT / "data_quality.csv", index=False)
    outliers.drop(columns="ym").to_csv(C.OUT / "outlier_route_days.csv", index=False)
    df = clean(raw)
    return raw, df, weather, qa


if __name__ == "__main__":
    raw, df, weather, qa = run()
    pd.set_option("display.width", 200, "display.max_colwidth", 140)
    print(qa.to_string(index=False))
