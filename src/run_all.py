"""Run the whole pipeline: clean -> features -> backtest -> forecast -> report.

    py -3 src/download.py        # once, fetches the data into data/raw/
    py -3 src/run_all.py         # about 6 minutes on a laptop, most of it the backtest
    py -3 src/run_all.py --reuse # rebuild the report from output/backtest_predictions.csv
"""
import sys

import pandas as pd

import clean
import config as C
import forecast
import report

KEEP = ["series_name", "date", "h", "y", "level", "Same day last week", "4-week weekday average",
        "Same weekday last year", "Calendar model", "Calendar + weather",
        "tmax", "precip", "snow"]


def main():
    print("1/4 loading and checking data")
    raw, df, weather, qa = clean.run()
    wide, daytype, top = forecast.build_series(df)
    print("    series:", ", ".join(wide.columns))

    pred_file = C.OUT / "backtest_predictions.csv"
    if "--reuse" in sys.argv and pred_file.exists():
        print("2/4 reusing saved backtest")
        bt = pd.read_csv(pred_file, parse_dates=["date"], dtype={"series_name": str})
    else:
        print("2/4 rolling-origin backtest over the last 12 months")
        bt = forecast.backtest(wide, daytype, weather)[KEEP]
        out = bt.copy()
        for c in KEEP[3:10]:
            out[c] = out[c].round()
        out.to_csv(pred_file, index=False)

    print("3/4 forecasting the next seven days")
    tagged = report.tag_days(bt, weather)
    fw = forecast.forecast_week(wide, daytype, weather, report.ranges(tagged))

    print("4/4 writing report")
    findings = report.build(raw, df, weather, qa, wide, top, bt, fw)
    for t, b, a in findings:
        print("-", t)
    print("done:", C.OUT / "report.html")


if __name__ == "__main__":
    main()
