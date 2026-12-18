"""Step 5: error tables, charts and the HTML report.

Run the whole pipeline with: py -3 src/run_all.py
"""
import html
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

import config as C
from clean import holiday_table

BASELINES = ["Same day last week", "4-week weekday average", "Same weekday last year"]
MODELS = ["Calendar model", "Calendar + weather"]
METHODS = BASELINES + MODELS
ACCENT, GREY, LIGHT = "#c2410c", "#3e4c59", "#9aa5b1"

plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


# ---------- error tables ----------
def mape(a, f):
    return float(np.mean(np.abs(f / a - 1)) * 100)


def mae(a, f):
    return float(np.mean(np.abs(f - a)))


def tag_days(bt, weather):
    hol = holiday_table(bt["date"].min() - pd.Timedelta(days=3), bt["date"].max())
    d = bt["date"]
    after_hol = (d - pd.Timedelta(days=1)).isin(hol.index) & ~d.isin(hol.index)
    xmas = ((d.dt.month == 12) & (d.dt.day >= 20)) | ((d.dt.month == 1) & (d.dt.day <= 2))
    snow = d.map(weather["snow"]) >= C.SNOW_CM
    wet = (d.map(weather["precip"]) >= C.RAIN_MM) & ~snow
    seg = pd.Series("Ordinary weekday", index=bt.index)
    seg[d.dt.day_of_week == 5] = "Ordinary Saturday"
    seg[d.dt.day_of_week == 6] = "Ordinary Sunday"
    seg[wet] = "Heavy rain day"
    seg[snow] = "Snow day"
    seg[after_hol] = "Day after a holiday"
    seg[xmas & ~d.isin(hol.index)] = "Christmas to New Year period"
    seg[d.isin(hol.index)] = "Holiday"
    bt = bt.copy()
    bt["segment"] = seg
    bt["holiday_name"] = d.map(hol).fillna("")
    return bt


def error_tables(bt):
    rows = []
    for (s, h), g in bt.groupby(["series_name", "h"], sort=False):
        g = g.dropna(subset=["y"] + METHODS)
        for m in METHODS:
            rows.append({"series": s, "days_ahead": h, "method": m, "days": len(g),
                         "mean_abs_error_rides": round(mae(g["y"], g[m])),
                         "mape_pct": round(mape(g["y"], g[m]), 1)})
    err = pd.DataFrame(rows)
    seg_rows = []
    for (h, seg), g in bt.groupby(["h", "segment"]):
        g = g.dropna(subset=["y"] + METHODS)
        sysg = g[g["series_name"] == C.SYSTEM]
        for m in METHODS:
            seg_rows.append({"days_ahead": h, "segment": seg, "method": m,
                             "days_system": len(sysg),
                             "mape_system_pct": round(mape(sysg["y"], sysg[m]), 1),
                             "mape_routes_pct": round(mape(g.loc[g["series_name"] != C.SYSTEM, "y"],
                                                           g.loc[g["series_name"] != C.SYSTEM, m]), 1)})
    seg = pd.DataFrame(seg_rows)
    return err, seg


def ranges(bt):
    """80% range from backtest errors on ordinary days (holiday periods excluded)."""
    r = bt[~bt["segment"].isin(["Holiday", "Christmas to New Year period", "Day after a holiday"])]
    r = r.dropna(subset=["y", "Calendar model"]).assign(ratio=lambda x: x["y"] / x["Calendar model"])
    q = r.groupby(["series_name", "h"])["ratio"].quantile(list(C.INTERVAL)).unstack()
    q.columns = ["q_low", "q_high"]
    return q.reset_index()


# ---------- charts ----------
def save(fig, name):
    C.CHARTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.CHARTS / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return f"charts/{name}"


def chart_history(df):
    sysd = df.groupby("date")["rides"].sum()
    dt = df.groupby("date")["daytype"].agg(lambda s: s.mode().iat[0])
    m = pd.DataFrame({"r": sysd, "t": dt})["2017":].groupby(
        [pd.Grouper(freq="MS"), "t"])["r"].mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for t, lab, c in (("W", "Weekday", ACCENT), ("A", "Saturday", GREY), ("U", "Sunday and holiday", LIGHT)):
        ax.plot(m.index, m[t] / 1000, color=c, lw=1.8, label=lab)
    ax.axvspan(pd.Timestamp("2020-03-15"), pd.Timestamp(C.STUDY_START), color="#f5f7fa", zorder=0)
    ax.text(pd.Timestamp("2020-04-01"), ax.get_ylim()[1] * 0.93, "pandemic break,\nnot used for training",
            fontsize=8, color="#616e7c", va="top")
    ax.set_ylabel("average rides a day (thousands)")
    ax.set_title("CTA bus rides per day, monthly average by day type")
    ax.legend(frameon=False, ncol=3, loc="lower right")
    ax.set_ylim(0)
    return save(fig, "history.png")


def chart_backtest(bt):
    g = bt[(bt["series_name"] == C.SYSTEM) & (bt["h"] == 7)].sort_values("date")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(g["date"], g["y"] / 1000, color=LIGHT, lw=2.2, label="actual")
    ax.plot(g["date"], g["4-week weekday average"] / 1000, color=GREY, lw=0.9, ls="--",
            label="4-week weekday average")
    ax.plot(g["date"], g["Calendar model"] / 1000, color=ACCENT, lw=1.0, label="calendar model")
    ax.set_ylabel("rides a day (thousands)")
    ax.set_title("All routes: actual rides and forecasts made 7 days earlier")
    ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.set_ylim(0)
    return save(fig, "backtest_all_routes.png")


def chart_routes(err):
    e = err[err["days_ahead"] == 7].pivot(index="series", columns="method", values="mape_pct")
    order = list(dict.fromkeys(err["series"]))
    e = e.reindex(order)
    best = e[BASELINES].min(axis=1)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(e))
    ax.barh(y + 0.2, best, height=0.38, color=LIGHT, label="best of the three baselines")
    ax.barh(y - 0.2, e["Calendar model"], height=0.38, color=ACCENT, label="calendar model")
    ax.set_yticks(y, [label(s) for s in e.index])
    ax.invert_yaxis()
    ax.set_xlabel("average error, % of actual rides (MAPE), 7 days ahead")
    ax.set_title("Forecast error by route, last 12 months", pad=24)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    return save(fig, "error_by_route.png")


SEG_ORDER = ["Ordinary weekday", "Ordinary Saturday", "Ordinary Sunday", "Heavy rain day", "Snow day",
             "Day after a holiday", "Christmas to New Year period", "Holiday"]


def chart_segments(seg):
    s = seg[seg["days_ahead"] == 7].pivot(index="segment", columns="method", values="mape_system_pct")
    s = s.reindex([x for x in SEG_ORDER if x in s.index])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.arange(len(s))
    ax.barh(y + 0.27, s["4-week weekday average"], height=0.26, color=LIGHT, label="4-week weekday average")
    ax.barh(y, s["Calendar model"], height=0.26, color=ACCENT, label="calendar model")
    ax.barh(y - 0.27, s["Calendar + weather"], height=0.26, color=GREY, label="calendar + actual weather")
    ax.set_yticks(y, s.index)
    ax.invert_yaxis()
    ax.set_xlabel("average error, % of actual rides, all routes, 7 days ahead")
    ax.set_title("Where the forecast is reliable and where it is not")
    ax.legend(frameon=False, loc="center right", fontsize=9)
    return save(fig, "error_by_day_type.png")


def chart_snow(bt):
    g = bt[(bt["series_name"] == C.SYSTEM) & (bt["h"] == 1) & (bt["segment"] != "Holiday")
           & (bt["segment"] != "Christmas to New Year period")].copy()
    g["vs_normal"] = (g["y"] / g["level"] - 1) * 100
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.scatter(g["snow"], g["vs_normal"], s=12, color=GREY, alpha=0.6)
    sn = g[g["snow"] >= C.SNOW_CM]
    ax.scatter(sn["snow"], sn["vs_normal"], s=22, color=ACCENT)
    ax.axhline(0, color="#cbd2d9", lw=0.8)
    ax.set_xlabel("snowfall that day (cm)")
    ax.set_ylabel("rides vs recent normal (%)")
    ax.set_title("All routes: snow and daily rides, last 12 months (holidays excluded)")
    return save(fig, "snow_effect.png")


def chart_week(wide, fw):
    s = fw[fw["series_name"] == C.SYSTEM].sort_values("date")
    hist = wide[C.SYSTEM].iloc[-21:]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(hist.index, hist / 1000, color=LIGHT, lw=2, marker="o", ms=3, label="actual")
    ax.fill_between(s["date"], s["low"] / 1000, s["high"] / 1000, color=ACCENT, alpha=0.15,
                    label="80% range")
    ax.plot(s["date"], s["forecast"] / 1000, color=ACCENT, lw=1.6, marker="o", ms=3, label="forecast")
    ax.set_ylabel("rides a day (thousands)")
    ax.set_title("All routes: the next seven days")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.legend(frameon=False, loc="lower left", ncol=3)
    ax.set_ylim(0)
    fig.autofmt_xdate()
    return save(fig, "planning_week.png")


# ---------- html ----------
def table(df, fmt=None):
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in fmt:
                v = fmt[c](v)
            elif isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer()):
                v = f"{int(v):,}"
            elif isinstance(v, float):
                v = f"{v:,.1f}"
            cells.append(f"<td>{html.escape(str(v))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="t"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def label(s):
    if s == C.SYSTEM:
        return s
    n = C.ROUTE_NAMES.get(s)
    return f"{s} {n}" if n else f"Route {s}"


def pct(x):
    return f"{x:.1f}%"


def build(raw, df, weather, qa, wide, top, bt, fw):
    bt = tag_days(bt, weather)
    err, seg = error_tables(bt)
    err.to_csv(C.OUT / "backtest_errors.csv", index=False)
    seg.to_csv(C.OUT / "backtest_errors_by_day_type.csv", index=False)

    # biggest misses, all routes, 7 days ahead
    s7 = bt[(bt["series_name"] == C.SYSTEM) & (bt["h"] == 7)].copy()
    s7["error_pct"] = (s7["Calendar model"] / s7["y"] - 1) * 100
    s7["vs_normal_pct"] = (s7["y"] / s7["level"] - 1) * 100
    miss = s7.reindex(s7["error_pct"].abs().sort_values(ascending=False).index).head(10)
    miss_out = pd.DataFrame({
        "date": miss["date"].dt.strftime("%a %d %b %Y"),
        "actual rides": miss["y"].round().astype(int),
        "forecast 7 days ahead": miss["Calendar model"].round().astype(int),
        "forecast vs actual %": miss["error_pct"].round(1),
        "day type": miss["segment"],
        "holiday": miss["holiday_name"],
        "snow cm": miss["snow"].round(1),
        "max temp C": miss["tmax"].round(1)})
    miss_out.to_csv(C.OUT / "largest_misses_all_routes.csv", index=False)

    # planning week table
    fw = fw.copy()
    fw["series_label"] = fw["series_name"].map(label)
    plan = fw.pivot(index="series_label", columns="date", values="forecast")
    lo = fw.pivot(index="series_label", columns="date", values="low")
    hi = fw.pivot(index="series_label", columns="date", values="high")
    order = [label(x) for x in wide.columns]
    plan, lo, hi = plan.reindex(order), lo.reindex(order), hi.reindex(order)
    long = fw[["series_label", "date", "forecast", "low", "high"]].copy()
    long["date"] = long["date"].dt.strftime("%Y-%m-%d")
    long[["forecast", "low", "high"]] = long[["forecast", "low", "high"]].round(-1).astype(int)
    long.rename(columns={"series_label": "series", "low": "low_80", "high": "high_80"}).to_csv(
        C.OUT / "forecast_planning_week.csv", index=False)
    rnd = lambda v: f"{int(round(v, -2)):,}" if v >= 50000 else f"{int(round(v, -1)):,}"
    cells = pd.DataFrame(index=plan.index)
    for d in plan.columns:
        cells[d.strftime("%a %d %b")] = [f"{rnd(p)} ({rnd(l)} to {rnd(h)})"
                                          for p, l, h in zip(plan[d], lo[d], hi[d])]
    cells.index.name = "Series"
    plan_tbl = cells.reset_index()

    # route table: average rides, growth, errors
    last = wide.index.max()
    t0 = last - pd.Timedelta(days=C.BACKTEST_DAYS - 1)
    e = err.pivot_table(index=["series", "days_ahead"], columns="method", values="mape_pct")
    a = err.pivot_table(index=["series", "days_ahead"], columns="method", values="mean_abs_error_rides")
    rt = []
    for sname in wide.columns:
        y = wide[sname]
        cur = y[t0:last].mean()
        prev = y[t0 - pd.Timedelta(days=365):t0 - pd.Timedelta(days=1)].mean()
        r1, r7 = e.loc[(sname, 1)], e.loc[(sname, 7)]
        best7 = r7[BASELINES].idxmin()
        rt.append({"Series": label(sname), "Rides a day, last 12 months": round(cur),
                   "Change on year before": f"{(cur / prev - 1) * 100:+.0f}%",
                   "Best simple rule, 7 days ahead": f"{r7[best7]:.1f}% ({best7.lower()})",
                   "Model, 1 day ahead": pct(r1["Calendar model"]),
                   "Model, 7 days ahead": pct(r7["Calendar model"]),
                   "Model, 7 days ahead, rides": f"{int(round(a.loc[(sname, 7), 'Calendar model'], -1)):,}",
                   "With weather, 7 days ahead": pct(r7["Calendar + weather"])})
    route_tbl = pd.DataFrame(rt)
    route_tbl.to_csv(C.OUT / "route_summary.csv", index=False)

    # summary of methods, all routes series
    ms = err[err["series"] == C.SYSTEM].pivot(index="method", columns="days_ahead",
                                              values=["mean_abs_error_rides", "mape_pct"])
    meth_rows = []
    for m in METHODS:
        meth_rows.append({"Method": m,
                          "1 day ahead, rides": f"{int(round(ms.loc[m, ('mean_abs_error_rides', 1)], -2)):,}",
                          "1 day ahead, %": pct(ms.loc[m, ("mape_pct", 1)]),
                          "7 days ahead, rides": f"{int(round(ms.loc[m, ('mean_abs_error_rides', 7)], -2)):,}",
                          "7 days ahead, %": pct(ms.loc[m, ("mape_pct", 7)])})
    meth_tbl = pd.DataFrame(meth_rows)

    seg7 = seg[seg["days_ahead"] == 7].pivot(index="segment", columns="method", values="mape_system_pct")
    ndays = seg[seg["days_ahead"] == 7].groupby("segment")["days_system"].first()
    seg_tbl = pd.DataFrame({"Day type": seg7.index, "Days": ndays.reindex(seg7.index).values,
                            **{m: [pct(v) for v in seg7[m]] for m in
                               ["Same day last week", "4-week weekday average", "Same weekday last year",
                                "Calendar model", "Calendar + weather"]}})
    seg_tbl = seg_tbl.set_index("Day type").reindex([x for x in SEG_ORDER if x in seg7.index]).reset_index()

    charts = {"hist": chart_history(df), "bt": chart_backtest(bt), "routes_chart": chart_routes(err),
              "seg": chart_segments(seg), "snow": chart_snow(bt), "week": chart_week(wide, fw)}

    # ---------- numbers for the findings ----------
    sysm = err[(err["series"] == C.SYSTEM)].set_index(["days_ahead", "method"])
    m7 = sysm.loc[(7, "Calendar model")]
    b7 = {b: sysm.loc[(7, b)] for b in BASELINES}
    bestb = min(b7, key=lambda b: b7[b]["mape_pct"])
    r7 = err[(err["days_ahead"] == 7) & (err["series"] != C.SYSTEM)].pivot(
        index="series", columns="method", values="mape_pct")
    beats = int((r7["Calendar model"] < r7[BASELINES].min(axis=1)).sum())
    wx_beats = int((r7["Calendar + weather"] < r7["Calendar model"]).sum())
    hard = r7["Calendar model"].sort_values(ascending=False)
    ly = r7["Same weekday last year"].sort_values(ascending=False)
    growth = route_tbl.set_index("Series")["Change on year before"]
    snow_days = s7[s7["segment"] == "Snow day"]
    worst = miss.iloc[0]
    cold = s7[(s7["tmax"] < -10) & (s7["segment"] == "Ordinary weekday") & (s7["date"] != worst["date"])]
    sysf = fw[fw["series_name"] == C.SYSTEM].sort_values("date")
    wk = sysf[sysf["date"].dt.day_of_week < 5]
    qa_i = qa.set_index("check")["result"]
    w2026 = [c for c in qa_i.index if c.startswith("Weekday rides 2026")][0]
    thx = holiday_table(s7["date"].min(), s7["date"].max())
    thx_day = [d for d, n in thx.items() if n == "Thanksgiving Day"][0] - pd.Timedelta(days=1)
    wed_thx = float(s7.loc[s7["date"] == thx_day, "error_pct"].iloc[0])
    snow_avg = (s7.loc[s7["segment"] == "Snow day", "vs_normal_pct"]).mean()
    rng = fw[fw["series_name"] == C.SYSTEM]
    rlow, rhigh = (1 - rng["q_low"].mean()) * 100, (rng["q_high"].mean() - 1) * 100

    F = []
    F.append(("A model that knows the calendar beats every simple rule.",
              f"Over the last 12 months, forecasting total bus rides 7 days ahead, the model was off by "
              f"{pct(m7['mape_pct'])} on average ({int(round(m7['mean_abs_error_rides'], -2)):,} rides a day). "
              f"The best simple rule, {bestb.lower()}, was off by {pct(b7[bestb]['mape_pct'])} and the common "
              f"\"same day last week\" by {pct(b7['Same day last week']['mape_pct'])}. "
              + (f"The model beat every baseline on all {len(r7)} routes." if beats == len(r7) else
               f"The model beat every baseline on {beats} of the {len(r7)} routes."),
              "use the model, not last week's count, as the starting point for weekly staffing and "
              "spare-bus plans. Re-fit it monthly, as in this test."))
    hseg = seg7.loc["Holiday"]
    F.append(("Simple rules fail on holidays; the model handles most of them.",
              f"On the {int(ndays['Holiday'])} holidays in the test year, the 4-week weekday average was off by "
              f"{pct(hseg['4-week weekday average'])} and the model by {pct(hseg['Calendar model'])}. "
              f"The weeks between Christmas and New Year remain the weakest period "
              f"({pct(seg7.loc['Christmas to New Year period', 'Calendar model'])} error), "
              f"because each year falls on different weekdays and the model had seen only three of them. "
              f"It also over-forecast the day before Thanksgiving by {wed_thx:.0f}%: it has no feature for "
              f"the days just before a holiday.",
              "plan holiday service from the model, and have a planner review the forecast for "
              "20 December to 2 January by hand. Add the day before Thanksgiving to the holiday list at the next refit."))
    F.append(("Do not trust any forecast on snow days and in deep cold.",
              f"On the {len(snow_days)} days with {C.SNOW_CM:g} cm of snow or more, rides were on average "
              f"{abs(snow_avg):.0f}% below normal and the model error rose to "
              f"{pct(seg7.loc['Snow day', 'Calendar model'])}, worse than the plain same-weekday-last-year rule "
              f"({pct(seg7.loc['Snow day', 'Same weekday last year'])}). Knowing the actual snowfall did not fix it "
              f"({pct(seg7.loc['Snow day', 'Calendar + weather'])}). The largest miss of the year was "
              f"{worst['date']:%A} {worst['date'].day} {worst['date']:%B %Y}, a day with a high of {worst['tmax']:.1f} °C, when rides were "
              f"{abs(worst['vs_normal_pct']):.0f}% below normal. The data do not show why: on the other "
              f"{len(cold)} weekdays below -10 °C, rides were on average {abs(cold['vs_normal_pct'].mean()):.0f}% "
              f"{'below' if cold['vs_normal_pct'].mean() < 0 else 'above'} normal.",
              "when the weather forecast shows 2.5 cm of snow or a high below -10 °C, treat the forecast as "
              "an upper limit, keep standby operators and buses, and check the operations log for "
              f"{worst['date'].day} {worst['date']:%B} before using that day in any average."))
    F.append(("Weather data improves ordinary days, and is worth wiring in.",
              (f"Adding the weather that actually happened lowered the error on all {len(r7)} routes. " if wx_beats == len(r7)
               else f"Adding the weather that actually happened lowered the error on {wx_beats} of {len(r7)} routes. ")
              +
              f"On heavy rain days the error fell from {pct(seg7.loc['Heavy rain day', 'Calendar model'])} "
              f"to {pct(seg7.loc['Heavy rain day', 'Calendar + weather'])}, and on ordinary weekdays from "
              f"{pct(seg7.loc['Ordinary weekday', 'Calendar model'])} to "
              f"{pct(seg7.loc['Ordinary weekday', 'Calendar + weather'])}. This is the best case: a real "
              f"weather forecast 7 days out is less accurate.",
              "feed a daily weather forecast into the model for the next 3 days, where weather forecasts are "
              "good; keep the calendar model for the days beyond."))
    F.append(("Last year's figures are a poor guide while riding is still recovering.",
              f"Weekday rides in {w2026[len('Weekday rides '):-len(' vs 2019')]} averaged {qa_i[w2026]} of the 2019 level, "
              f"up from {qa_i['Weekday rides 2025 vs 2019']} in 2025. "
              f"\"Same weekday last year\" was the worst rule on route {label(ly.index[0])} "
              f"({pct(ly.iloc[0])} error), where rides were {growth[label(ly.index[0])].lstrip('+-')} {'higher' if growth[label(ly.index[0])].startswith('+') else 'lower'} than the year before. "
              f"The hardest route to forecast was {label(hard.index[0])} ({pct(hard.iloc[0])} at 7 days).",
              "update service and staffing baselines from the last four to eight weeks, not from the same "
              "month last year, and review the growing routes for crowding."))
    F.append(("The next week, with a range.",
              f"For {sysf['date'].iloc[0]:%A} {sysf['date'].iloc[0].day} {sysf['date'].iloc[0]:%B} to "
              f"{sysf['date'].iloc[-1]:%A} {sysf['date'].iloc[-1].day} {sysf['date'].iloc[-1]:%B %Y}, the model expects "
              f"{int(round(wk['forecast'].min(), -3)):,} to {int(round(wk['forecast'].max(), -3)):,} rides on "
              f"weekdays across all routes. In the backtest, 8 days in 10 fell between about {rlow:.0f}% below "
              f"and {rhigh:.0f}% above the forecast on ordinary days; holidays need a wider margin.",
              "staff to the forecast, and size standby cover to the upper end of the range on the "
              "routes listed below."))
    findings = "\n".join(
        f"<p><strong>{i}. {html.escape(t)}</strong> {html.escape(b)}<br>\n<em>Action:</em> {html.escape(a)}</p>"
        for i, (t, b, a) in enumerate(F, 1))
    (C.OUT / "findings.md").write_text("\n\n".join(
        f"- **{t}** {b} *Action:* {a}" for t, b, a in F), encoding="utf-8")

    tpl = (C.ROOT / "src" / "report_template.html").read_text(encoding="utf-8")
    page = tpl.format(
        findings=findings,
        first=f"{df['date'].min():%d %b %Y}", last=f"{last:%d %b %Y}",
        t0=f"{t0:%d %b %Y}", nrows=f"{len(raw):,}", nroutes=raw["route"].nunique(),
        methods=table(meth_tbl), routes=table(route_tbl), plan=table(plan_tbl),
        segments=table(seg_tbl), misses=table(miss_out), quality=table(qa),
        og_desc=html.escape(f"Daily bus ridership forecasts for Chicago's CTA, tested over 12 months: "
                            f"{pct(m7['mape_pct'])} average error 7 days ahead against "
                            f"{pct(b7['Same day last week']['mape_pct'])} for same day last week. "
                            f"Where it works, where it fails, and what to do."),
        site=C.SITE, generated=f"{date.today():%d %b %Y}", **charts)
    (C.OUT / "report.html").write_text(page, encoding="utf-8")
    return F
