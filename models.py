import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

NAMES = ["Seasonal naive", "SARIMA", "XGBoost"]
START = "2022-01-01"  # training data starts after the lockdown years


def to_series(df):
    return df.set_index("date")["ridership"].asfreq("D")


def smooth(series):
    # SARIMA input: replace closure or missing days with the previous week.
    s = series[START:].mask(series[START:] <= 0)
    for _ in range(4):
        s = s.fillna(s.shift(7))
    return s.ffill().bfill()


def features(series, dates, horizon):
    # Uses only values known `horizon` days before each target date.
    end = max(series.index.max(), dates.max())
    full = series.reindex(pd.date_range(series.index.min(), end))
    x = pd.DataFrame({
        "lag_7": full.shift(7), "lag_14": full.shift(14),
        "rolling_28": full.shift(horizon).rolling(28, min_periods=7).mean(),
        "day_of_week": full.index.dayofweek, "month": full.index.month,
        "horizon": horizon}, index=full.index)
    return x.loc[dates]


def fit_xgb(series):
    days = series[START:].index
    x = pd.concat([features(series, days, h) for h in range(1, 8)])
    y = pd.concat([series[days]] * 7)
    keep = (y > 0).to_numpy()
    model = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                         random_state=1)
    return model.fit(x[keep], y[keep])


def predict_xgb(model, history, dates):
    return [float(model.predict(features(history, pd.DatetimeIndex([d]), h))[0])
            for h, d in enumerate(dates, start=1)]


def fit_sarima(series):
    return SARIMAX(smooth(series), order=(1, 0, 1),
                   seasonal_order=(0, 1, 1, 7)).fit(disp=False)


def future_forecast(df, name, days):
    series = to_series(df)
    dates = pd.date_range(series.index.max() + pd.Timedelta(days=1), periods=days)
    if name == "SARIMA":
        values = fit_sarima(series).forecast(days).to_numpy()
    elif name == "XGBoost":
        values = predict_xgb(fit_xgb(series), series, dates)
    else:
        values = series.iloc[-7:].to_numpy()[:days]
    return pd.DataFrame({"date": dates, "forecast": np.round(values)})


def compare(df):
    # Validation year = the year before the last year (kept for the final test).
    series = to_series(df)
    end = series.index.max() - pd.DateOffset(years=1)
    start = end - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    train = series[:start - pd.Timedelta(days=1)]
    sarima, xgb = fit_sarima(train), fit_xgb(train)
    full = smooth(series)
    rows = []
    for first in pd.date_range(start, end, freq="7D"):
        history = series[:first - pd.Timedelta(days=1)]
        dates = pd.date_range(first, min(first + pd.Timedelta(days=6), end))
        state = sarima.apply(full[:history.index.max()])
        rows.append(pd.DataFrame({
            "Actual": series[dates],
            "Seasonal naive": history.iloc[-7:].to_numpy()[:len(dates)],
            "SARIMA": state.forecast(len(dates)).to_numpy(),
            "XGBoost": predict_xgb(xgb, history, dates)}, index=dates))
    table = pd.concat(rows)
    return table[table["Actual"] > 0].dropna()


def scores(table):
    rows = []
    for name in NAMES:
        error = table["Actual"] - table[name]
        rows.append({"Model": name, "MAE": round(error.abs().mean()),
                     "RMSE": round(np.sqrt((error ** 2).mean())),
                     "WAPE (%)": round(100 * error.abs().sum() / table["Actual"].sum(), 2)})
    return pd.DataFrame(rows).sort_values("WAPE (%)")
