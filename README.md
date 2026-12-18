# How many people will ride tomorrow? Forecasting daily bus ridership by route

Rosters, spare buses and extra trips are all planned against an expected number of riders. This project tests how well daily bus rides can be forecast 1 and 7 days ahead from the Chicago Transit Authority's open daily counts, for the whole network and its ten largest routes. It compares three simple rules that planners already use with a model that knows the calendar, tests every method on the last 12 months as if it had been used in real time, and says where the forecast can be trusted and where it cannot.

**Read the report online:** https://datawithowais.github.io/cta-bus-ridership-forecast/output/report.html

The forecast for the next seven days, with an 80% range for each route, is in [`output/forecast_planning_week.csv`](output/forecast_planning_week.csv). Errors by route and method are in [`output/backtest_errors.csv`](output/backtest_errors.csv).

![Actual rides against forecasts made 7 days earlier](output/charts/backtest_all_routes.png)

## Findings and actions (model trained on data from January 2022; test year 1 October 2025 to 30 September 2026)

- **A model that knows the calendar beats every simple rule.** Forecasting total bus rides 7 days ahead, the model was off by 6.3% on average (about 30,500 rides a day). The best simple rule, the same weekday last year, was off by 7.9%, and "same day last week" by 10.9%. The model beat all three rules on each of the ten routes. *Action:* use the model, not last week's count, as the starting point for weekly staffing and spare-bus plans, and refit it monthly.
- **Simple rules fail on holidays; the model handles most of them.** On the 14 holidays in the test year, the 4-week weekday average was off by 66.4% and the model by 10.3%. The period from 20 December to 2 January is still the weakest (15.2%), and the model over-forecast the day before Thanksgiving by 27%. *Action:* plan holiday service from the model, have a planner review the Christmas fortnight by hand, and add the day before Thanksgiving to the holiday list.
- **Do not trust any forecast on snow days and in deep cold.** On the 7 days with 2.5 cm of snow or more, the model error rose to 12.3%, worse than the same-weekday-last-year rule (8.0%), and knowing the actual snowfall did not help. The largest miss was Friday 23 January 2026, a day with a high of -14.5 °C, when rides were 53% below normal; on the other four weekdays below -10 °C, rides were close to normal, so the data do not explain it. *Action:* when snow or a high below -10 °C is forecast, treat the forecast as an upper limit and keep standby cover; check the operations record for 23 January before that day enters any average.
- **Weather data improves ordinary days.** Adding the weather that actually happened lowered the error on all ten routes; on heavy rain days it fell from 8.8% to 5.6%. This is the best case, since a real forecast a week out is less accurate. *Action:* feed a weather forecast into the model for the next three days.
- **Last year's figures mislead while riding is still recovering.** Weekday rides from January to September 2026 averaged 84% of 2019, up from 82% in 2025. On route 53 Pulaski, where rides were 20% higher than the year before, "same weekday last year" was off by 18.9%. *Action:* set service and staffing baselines from the last four to eight weeks, not from the same month last year.

![Where the forecast is reliable and where it is not](output/charts/error_by_day_type.png)

## Method

| Step | How |
|---|---|
| Data checks | Duplicates, missing days, zero rides, day type against the calendar, routes that start or stop, route-days far from their usual level, the 2020 break. Results in [`output/data_quality.csv`](output/data_quality.csv) |
| Study period | 1 January 2022 onwards; the 2020 collapse and the 2021 recovery are left out of training |
| Series | All routes together plus the ten routes with the most rides in the last 12 months |
| Baselines | Same day last week; average of the same weekday over the last four weeks; same weekday 52 weeks earlier |
| Model | Gradient boosting (many small decision trees combined). It forecasts how far a day will sit above or below the recent normal for its weekday, from the day of the week, CTA's service day type, holidays, time of year, the last known day and the same days a year earlier. One model serves all series |
| Weather version | The same model plus daily maximum temperature, rain and snow from the Open-Meteo archive. It uses the weather that actually happened, so it is an upper bound |
| Backtest | Rolling origin over the last 365 days: each day is a forecast date, using only earlier data, for 1 to 7 days ahead; the model is refitted at the start of each month |
| Error | Mean absolute error in rides, and mean absolute percentage error (MAPE), overall and by type of day |
| 80% range | The 10th and 90th percentile of actual / forecast in the backtest, per route and days ahead, on ordinary days |

All assumptions sit at the top of [`src/config.py`](src/config.py).

## Run it

```
pip install -r requirements.txt
python src/download.py     # fetches the data into data/raw/ (about 1.1 million rows, 50 MB)
python src/run_all.py      # checks, backtest, forecast, report; about 6 minutes on a laptop
```

On Windows, use `py -3` in place of `python`. To keep the raw files on another drive, set the environment variable `CTA_RAW_DIR` to that folder before both commands. `python src/run_all.py --reuse` rebuilds the report from the saved backtest in a few seconds. The pipeline is `download.py` → `clean.py` (checks) → `forecast.py` (features, baselines, model, backtest) → `report.py` (tables, charts, HTML).

The portal's old "Export CSV" link for this dataset has been retired, so `download.py` pages through the portal's standard API instead. The raw data are not stored in this repository.

## Data and licence

Data: Chicago Transit Authority, "CTA - Ridership - Bus Routes - Daily Totals by Route", [City of Chicago Data Portal](https://data.cityofchicago.org/) (dataset `jyb9-n7fm`), subject to the portal's terms of use. Weather: [Open-Meteo](https://open-meteo.com/) historical weather API, CC BY 4.0. Code: MIT.

This is an independent analysis of public data. It does not represent the CTA, and the forecasts are not operational advice.

## Author

Muhammad Owais: data scientist for public transport and mobility.
