import numpy as np
import pandas as pd
import streamlit as st

from loader import load_monthly
from models import NAMES, compare, future_forecast, scores

st.set_page_config(page_title="MRT-3 Demand Forecasting", page_icon="🚆", layout="wide")


def introduction(df):
    st.title("SAMPLE! MRT-3 Passenger Demand Forecasting")
    st.write("A prototype that forecasts total MRT-3 passengers for the next "
             "1 to 7 days. It is a decision aid, not an official DOTr system.")
    a, b, c = st.columns(3)
    a.info("**1. Upload**\n\nAdd the ridership XLSX or CSV in the sidebar.")
    b.info("**2. Explore**\n\nView the trends on the Dashboard.")
    c.info("**3. Forecast**\n\nChoose a model and the number of days.")
    st.caption("This is a title proposal and may change after approval.")


def dashboard(df):
    st.title("Dashboard")
    years = sorted(df["date"].dt.year.unique())
    year = st.selectbox("Year", years, index=len(years) - 1)
    data = df[df["date"].dt.year == year]
    open_days = data[data["ridership"] > 0]
    a, b, c, d = st.columns(4)
    a.metric("Total riders", f"{data['ridership'].sum():,.0f}")
    b.metric("Average per open day", f"{open_days['ridership'].mean():,.0f}")
    c.metric("Peak day", f"{data['ridership'].max():,.0f}")
    d.metric("Zero-ridership days", int((data["ridership"] == 0).sum()))
    st.subheader("Daily ridership")
    st.line_chart(data.set_index("date")["ridership"])
    st.subheader("Average by day of week (open days)")
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    means = open_days.groupby(open_days["date"].dt.dayofweek)["ridership"].mean()
    st.bar_chart(pd.DataFrame({
        "Day": pd.Categorical([names[i] for i in means.index], names, ordered=True),
        "Average": means.to_numpy()}), x="Day", y="Average")


@st.cache_data(show_spinner="Training model...")
def run_forecast(df, name, days):
    return future_forecast(df, name, days)


@st.cache_data(show_spinner="Comparing models...")
def run_compare(df):
    return compare(df)


def enough(df):
    # The models need history after 2022 plus two years for validation.
    ok = df["date"].max() >= pd.Timestamp("2024-06-30") and len(df) >= 900
    if not ok:
        st.info("SARIMA and XGBoost need daily data from 2022 to at least mid-2024.")
    return ok


def forecast_page(df):
    st.title("Forecast")
    name = st.selectbox("Model", NAMES)
    days = st.slider("Days to forecast", 1, 7, 7)
    if name != "Seasonal naive" and not enough(df):
        return
    result = run_forecast(df, name, days)
    st.caption(f"Last recorded day: {df['date'].max():%d %b %Y}")
    st.bar_chart(result, x="date", y="forecast")
    st.dataframe(result, hide_index=True)
    st.download_button("Download CSV", result.to_csv(index=False), "forecast.csv")


def performance(df):
    st.title("Model Performance")
    if not enough(df):
        return
    table = run_compare(df)
    result = scores(table)
    st.success(f"Lowest validation WAPE: {result.iloc[0]['Model']}")
    st.dataframe(result, hide_index=True)
    st.caption(f"Validation: {table.index.min():%d %b %Y} to {table.index.max():%d %b %Y}. "
               "The last year of data is reserved for the final test.")
    st.line_chart(table)


@st.cache_data
def read_file(data):
    return load_monthly(data)


def sample_data():
    dates = pd.date_range("2022-01-01", "2024-12-31")
    values = np.random.default_rng(1).integers(200_000, 400_000, len(dates))
    return pd.DataFrame({"date": dates, "ridership": values})


file = st.sidebar.file_uploader("Ridership file (XLSX or CSV)", type=["xlsx", "csv"])
df = None
if file:
    try:
        df = read_file(file.getvalue())
    except Exception:  # any unreadable file gets the same message
        df = None
    if df is None or len(df) < 7:
        st.sidebar.error("Could not read the file. Use the MRT-3 XLSX or cleaned CSV.")
        df = None
if df is None:
    df = sample_data()
    st.sidebar.warning("SAMPLE DATA ONLY")
else:
    st.sidebar.success(f"{len(df):,} days loaded")

pages = {"Introduction": introduction, "Dashboard": dashboard,
         "Forecast": forecast_page, "Model Performance": performance}
pages[st.sidebar.radio("Menu", list(pages))](df)
