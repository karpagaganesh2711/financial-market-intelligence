
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import requests

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "RELIANCE_NS_advanced_features.csv"
)

import os

try:
    API_URL = st.secrets["API_URL"]
except (KeyError, FileNotFoundError):
    API_URL = os.getenv(
        "API_URL",
        "http://127.0.0.1:8000"
    )

API_URL = API_URL.rstrip("/")

# --------------------------------------------------
# CUSTOM HEADER
# --------------------------------------------------

st.title("📈 Financial Market Intelligence")
st.caption(
    "AI-powered Market Regime Detection & Risk Analytics"
)

st.divider()

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_market_data():
    data = pd.read_csv(
        DATA_PATH,
        index_col="Date",
        parse_dates=True
    )
    return data.sort_index()


df = load_market_data()


# --------------------------------------------------
# DATE RANGE FILTER
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

min_date = df.index.min().date()
max_date = df.index.max().date()

selected_dates = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if len(selected_dates) == 2:
    start_date, end_date = selected_dates

    df = df.loc[
        (df.index.date >= start_date)
        & (df.index.date <= end_date)
    ]

if df.empty:
    st.warning("No market data available for this date range.")
    st.stop()

st.sidebar.success(
    f"Records: {len(df)}"
)

# --------------------------------------------------
# API PREDICTION
# --------------------------------------------------

@st.cache_data(ttl=60)
def get_prediction():
    response = requests.get(
        f"{API_URL}/predict/latest",
        timeout=15
    )
    response.raise_for_status()
    return response.json()["prediction"]


try:
    prediction = get_prediction()
    api_status = "Connected"
except requests.RequestException as error:
    prediction = None
    api_status = "Disconnected"
    st.error(f"Prediction API unavailable: {error}")

# --------------------------------------------------
# MARKET SUMMARY
# --------------------------------------------------

latest = df.iloc[-1]

col1, col2 = st.columns(2)
col3, col4 = st.columns(2)

with col1:
    st.metric(
        "Latest Closing Price",
        f"₹{latest['Close']:,.2f}"
    )

with col2:
    st.metric(
        "Market Regime",
        prediction["predicted_regime"]
        if prediction else "Unavailable"
    )

with col3:
    st.metric(
        "Prediction Confidence",
        f"{prediction['confidence'] * 100:.2f}%"
        if prediction else "Unavailable"
    )

with col4:
    st.metric("API Status", api_status)

st.divider()

# --------------------------------------------------
# REGIME PROBABILITIES
# --------------------------------------------------

left, right = st.columns(2)

with left:
    st.subheader("Market Regime Probabilities")

    if prediction:
        probabilities = prediction["probabilities"]

        probability_df = pd.DataFrame(
            list(probabilities.items()),
            columns=["Regime", "Probability"]
        ).sort_values("Probability", ascending=True)

        fig = go.Figure(
            go.Bar(
                x=probability_df["Probability"] * 100,
                y=probability_df["Regime"],
                orientation="h"
            )
        )

        fig.update_layout(
            xaxis_title="Probability (%)",
            yaxis_title="",
            height=450,
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Recent Market Price")

    price_fig = go.Figure()

    price_fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Close"],
            mode="lines",
            name="RELIANCE Close"
        )
    )

    price_fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Price (₹)",
        height=450,
        template="plotly_dark"
    )

    st.plotly_chart(
        price_fig,
        use_container_width=True
    )

# --------------------------------------------------
# VOLATILITY ANALYSIS
# --------------------------------------------------

st.divider()

st.subheader("Market Volatility Analysis")

volatility = df["Return_1D"].rolling(20).std() * 100

vol_fig = go.Figure()

vol_fig.add_trace(
    go.Scatter(
        x=df.index,
        y=volatility,
        mode="lines",
        name="20-Day Volatility"
    )
)

vol_fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Volatility (%)",
    template="plotly_dark",
    height=350
)

st.plotly_chart(
    vol_fig,
    use_container_width=True
)


# --------------------------------------------------
# RISK ANALYTICS
# --------------------------------------------------

st.divider()

st.subheader("Risk Analytics")

daily_returns = df["Return_1D"].dropna()

annual_return = daily_returns.mean() * 252
annual_volatility = daily_returns.std() * (252 ** 0.5)

sharpe_ratio = (
    annual_return / annual_volatility
    if annual_volatility != 0 else 0
)

equity_curve = (1 + daily_returns).cumprod()
running_peak = equity_curve.cummax()

drawdown = equity_curve / running_peak - 1
max_drawdown = drawdown.min()

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "Annualized Volatility",
        f"{annual_volatility * 100:.2f}%"
    )

with c2:
    st.metric(
        "Sharpe Ratio",
        f"{sharpe_ratio:.2f}"
    )

with c3:
    st.metric(
        "Maximum Drawdown",
        f"{max_drawdown * 100:.2f}%"
    )

st.subheader("Historical Drawdown")

drawdown_fig = go.Figure()

drawdown_fig.add_trace(
    go.Scatter(
        x=drawdown.index,
        y=drawdown * 100,
        mode="lines",
        fill="tozeroy",
        name="Drawdown"
    )
)

drawdown_fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Drawdown (%)",
    template="plotly_dark",
    height=350
)

st.plotly_chart(
    drawdown_fig,
    use_container_width=True
)


# --------------------------------------------------
# DOWNLOAD MARKET DATA
# --------------------------------------------------

st.divider()

st.subheader("Export Market Data")

csv_data = df.to_csv(index_label="Date").encode("utf-8")

st.download_button(
    label="Download Market Data (CSV)",
    data=csv_data,
    file_name="reliance_market_analysis.csv",
    mime="text/csv"
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Financial Market Intelligence | "
    "Random Forest | FastAPI | Streamlit | Plotly"
)

st.caption(
    "Educational research project. "
    "Predictions are not investment recommendations."
)
