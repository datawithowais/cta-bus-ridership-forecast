"""Steps 3 and 4: features, baselines, models and the rolling-origin backtest.

For a target day d forecast h days ahead (origin t = d - h):
  Baseline 1  same day last week        rides[d-7]
  Baseline 2  4-week same-weekday mean  mean(rides[d-7], rides[d-14], rides[d-21], rides[d-28])
  Baseline 3  same weekday last year    rides[d-364]
  Model       gradient boosting on calendar features (and, in a second version, weather).
              It predicts the ratio of the day to its recent normal level, so one model
              serves the system total and every route.
All lags above are known at the origin for h <= 7.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import config as C
from clean import holiday_table

CAL_FEATURES = ["series", "dow", "daytype", "is_holiday", "hol_kind", "xmas_week",
                "doy_sin", "doy_cos", "month", "lag_holiday", "momentum", "last_year_ratio"]
WX_FEATURES = ["tmax", "precip", "snow", "snow_prev", "cold"]
HOLIDAY_KIND = {"New Years Day": 1, "Birthday of Martin Luther King, Jr.": 2,
                "Washington's Birthday": 2, "Memorial Day": 3, "Juneteenth National Independence Day": 4,
                "Independence Day": 3, "Labor Day": 3, "Columbus Day": 2, "Veterans Day": 4,
                "Thanksgiving Day": 5, "Day after Thanksgiving": 6, "Christmas Eve": 7,
                "Christmas Day": 5, "New Year's Eve": 7}


def build_series(df):
    """Daily rides for the system total and the largest routes, on a full calendar."""
    last = df["date"].max()
    recent = df[df["date"] > last - pd.Timedelta(days=365)]
    top = recent.groupby("route")["rides"].sum().nlargest(C.N_ROUTES).index.tolist()
    days = pd.date_range(pd.Timestamp(C.STUDY_START) - pd.Timedelta(days=400), last)
    wide = df[df["route"].isin(top)].pivot(index="date", columns="route", values="rides")
    wide = wide.reindex(days)[top]
    wide.insert(0, C.SYSTEM, df.groupby("date")["rides"].sum().reindex(days))
    daytype = df.groupby("date")["daytype"].agg(lambda s: s.mode().iat[0]).reindex(days)
    return wide, daytype, top


def calendar_daytype(dates, hol):
    """Schedule day type from the calendar, used for future days."""
    dt = pd.Series("W", index=dates)
    dt[dates.day_of_week == 5] = "A"
    dt[(dates.day_of_week == 6) | dates.isin(hol.index[hol.map(HOLIDAY_KIND).isin([1, 3, 5])])] = "U"
    return dt


def features(wide, daytype, weather, h):
    """One row per (series, target day) with every feature known h days before."""
    days = wide.index
    hol = holiday_table(days.min(), days.max() + pd.Timedelta(days=14))
    rows = []
    for k, name in enumerate(wide.columns):
        y = wide[name]
        lags = pd.concat([y.shift(7 * i) for i in range(1, 5)], axis=1)
        level = lags.median(axis=1)
        f = pd.DataFrame(index=days)
        f["series_name"] = name
        f["series"] = k
        f["y"] = y
        f["level"] = level
        f["b1"] = y.shift(7)
        f["b2"] = lags.mean(axis=1)
        f["b3"] = y.shift(364)
        origin = y.shift(h)
        origin_level = pd.concat([y.shift(h + 7 * i) for i in range(1, 5)], axis=1).median(axis=1)
        f["momentum"] = np.log(origin / origin_level)
        ly_level = pd.concat([y.shift(364 + 7 * i) for i in range(-2, 3) if i], axis=1).median(axis=1)
        f["last_year_ratio"] = np.log(y.shift(364) / ly_level)
        rows.append(f)
    f = pd.concat(rows)
    d = f.index
    f["dow"] = d.day_of_week
    dt = daytype.reindex(d).fillna(calendar_daytype(d, hol).reindex(d))
    f["daytype"] = dt.map({"W": 0, "A": 1, "U": 2}).values
    f["is_holiday"] = d.isin(hol.index).astype(int)
    f["hol_kind"] = hol.map(HOLIDAY_KIND).reindex(d).fillna(0).values
    # a holiday among the four lag days drags the level down; tell the model
    lag_hol = np.zeros(len(d))
    for i in range(1, 5):
        lag_hol += (d - pd.Timedelta(days=7 * i)).isin(hol.index)
    f["lag_holiday"] = lag_hol
    xmas = (d.month == 12) & (d.day >= 20) | (d.month == 1) & (d.day <= 2)
    f["xmas_week"] = xmas.astype(int)
    doy = d.dayofyear
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    f["month"] = d.month
    wx = weather.reindex(d)
    f["tmax"] = wx["tmax"].values
    f["precip"] = wx["precip"].values
    f["snow"] = wx["snow"].values
    f["snow_prev"] = weather["snow"].shift(1).reindex(d).values
    f["cold"] = (wx["tmax"] < -10).astype(int).values
    f["date"] = d
    f["h"] = h
    f["target"] = np.log(f["y"] / f["level"])
    return f.reset_index(drop=True)


def fit(train, cols):
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                      min_samples_leaf=20, l2_regularization=1.0,
                                      categorical_features=[cols.index("series")],
                                      random_state=0)
    ok = train["target"].notna() & np.isfinite(train["target"])
    m.fit(train.loc[ok, cols], train.loc[ok, "target"])
    return m


def backtest(wide, daytype, weather):
    last = wide.index.max()
    test_start = last - pd.Timedelta(days=C.BACKTEST_DAYS - 1)
    first_origin = test_start - pd.Timedelta(days=max(C.HORIZONS))
    months = pd.date_range(first_origin.to_period("M").to_timestamp(), last, freq="MS")
    out = []
    for h in C.HORIZONS:
        f = features(wide, daytype, weather, h)
        f = f[f["date"] >= C.STUDY_START]
        for ms in months:
            # origin t = d - h must fall in this month; train on targets known before ms
            test = f[((f["date"] - pd.Timedelta(days=h)) >= ms)
                     & ((f["date"] - pd.Timedelta(days=h)) < ms + pd.offsets.MonthBegin(1))
                     & (f["date"] >= test_start)].copy()
            if test.empty:
                continue
            train = f[f["date"] < ms]
            for label, cols in (("Calendar model", CAL_FEATURES),
                                ("Calendar + weather", CAL_FEATURES + WX_FEATURES)):
                m = fit(train, cols)
                test[label] = test["level"] * np.exp(m.predict(test[cols]))
            out.append(test)
        print(f"  backtest h={h} done")
    bt = pd.concat(out, ignore_index=True)
    bt = bt.rename(columns={"b1": "Same day last week", "b2": "4-week weekday average",
                            "b3": "Same weekday last year"})
    return bt


def forecast_week(wide, daytype, weather, ranges):
    """Forecast the 7 days after the last day in the data, calendar model only."""
    last = wide.index.max()
    future = pd.date_range(last + pd.Timedelta(days=1), periods=7)
    ext = wide.reindex(wide.index.append(future))
    hol = holiday_table(ext.index.min(), ext.index.max())
    dt = pd.concat([daytype, calendar_daytype(future, hol)])
    res = []
    for h in C.HORIZONS:
        f = features(ext, dt, weather, h)
        f = f[f["date"] >= C.STUDY_START]
        m = fit(f[f["date"] <= last], CAL_FEATURES)
        target = future[h - 1]
        t = f[f["date"] == target].copy()
        t["forecast"] = t["level"] * np.exp(m.predict(t[CAL_FEATURES]))
        res.append(t)
    fw = pd.concat(res)
    fw = fw.merge(ranges, on=["series_name", "h"], how="left")
    fw["low"] = fw["forecast"] * fw["q_low"]
    fw["high"] = fw["forecast"] * fw["q_high"]
    return fw
