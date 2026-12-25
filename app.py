import os
import subprocess
import sys
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Crypto Market Analytics Project",
    page_icon="₿",
    layout="wide"
)

# Ensure data and compatible model exist (auto-builds on Streamlit Cloud if needed)
@st.cache_resource
def ensure_artifacts():
    if not os.path.exists("data/bitcoin_merged.csv"):
        subprocess.run([sys.executable, "1_prepare_data.py"], check=True)
    try:
        bundle = joblib.load("crypto_model.pkl")
        if not os.path.exists("model_results.csv"):
            raise FileNotFoundError("model_results.csv missing")
        return bundle
    except Exception:
        subprocess.run([sys.executable, "2_train_model.py"], check=True)
        return joblib.load("crypto_model.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv("data/bitcoin_merged.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    results = pd.read_csv("model_results.csv")
    return df, results

try:
    bundle = ensure_artifacts()
    df, results_df = load_data()
except Exception as e:
    st.error(f"Application setup error: {e}")
    st.stop()

# Header Section
st.title("₿ Crypto Market Analytics Project")
st.caption("Bitcoin (BTC) Next-Day Price Movement Forecasting using NLP Sentiment & On-Chain Activity — B.Tech Mini Project")

# Sidebar Date Filter
st.sidebar.header("Dashboard Controls")
min_date = df["Date"].min().date()
max_date = df["Date"].max().date()
date_range = st.sidebar.date_input(
    "Select Analysis Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if len(date_range) == 2:
    filtered_df = df[(df["Date"].dt.date >= date_range[0]) & (df["Date"].dt.date <= date_range[1])]
else:
    filtered_df = df

# Top KPI Cards (Based on latest observation in dataset)
latest = df.iloc[-1]
prev = df.iloc[-2]
price_delta = ((latest["Close"] - prev["Close"]) / prev["Close"]) * 100

# Run model inference on the latest observation
X_latest = df[bundle["features"]].iloc[[-1]]
if bundle["scaler"] is not None:
    X_latest_proc = bundle["scaler"].transform(X_latest)
else:
    X_latest_proc = X_latest

pred_class = bundle["model"].predict(X_latest_proc)[0]
pred_prob = bundle["model"].predict_proba(X_latest_proc)[0][1]
direction_label = "UP ▲" if pred_class == 1 else "DOWN ▼"
confidence = pred_prob * 100 if pred_class == 1 else (1 - pred_prob) * 100

col1, col2, col3, col4 = st.columns(4)
col1.metric("Latest BTC Close", f"${latest['Close']:,.2f}", f"{price_delta:+.2f}%")
col2.metric(
    "Daily Public Sentiment",
    f"{latest['Sentiment_Score']:+.3f}",
    "Bullish Mood" if latest["Sentiment_Score"] > 0 else "Bearish Mood"
)
if "Active_Addresses" in df.columns:
    col3.metric("Daily Active Wallets", f"{int(latest['Active_Addresses']):,}", f"{latest['Addr_Growth']*100:+.2f}%")
else:
    col3.metric("Daily News Volume", f"{int(latest['News_Volume'])} headlines")

col4.metric(
    f"Next-Day Forecast ({bundle['algo_name']})",
    direction_label,
    f"{confidence:.1f}% Confidence"
)

st.divider()

# 5-Section Navigation Tabs matching Project Roadmap
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Market Overview",
    "2. Sentiment Analysis",
    "3. On-Chain Analytics",
    "4. Price Prediction",
    "5. Model Comparison"
])

# --- TAB 1: MARKET OVERVIEW ---
with tab1:
    st.subheader("Bitcoin Historical Price & Moving Averages")
    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["Close"], name="BTC Close Price", line=dict(color="#00CC96", width=2)))
    fig_price.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["MA_7"], name="7-Day Moving Avg", line=dict(color="#FFA15A", width=1.5, dash="dot")))
    fig_price.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["MA_14"], name="14-Day Moving Avg", line=dict(color="#636EFA", width=1.5, dash="dash")))
    fig_price.update_layout(height=420, xaxis_title="Date", yaxis_title="Price (USD)", hovermode="x unified")
    st.plotly_chart(fig_price, width="stretch")

    st.subheader("Daily Trading Volume")
    fig_vol = px.bar(filtered_df, x="Date", y="Volume", color_discrete_sequence=["#636EFA"])
    fig_vol.update_layout(height=280, xaxis_title="Date", yaxis_title="Volume")
    st.plotly_chart(fig_vol, width="stretch")

# --- TAB 2: SENTIMENT ANALYSIS ---
with tab2:
    st.subheader("Public Sentiment Trend vs. Bitcoin Price")
    fig_sent = make_subplots(specs=[[{"secondary_y": True}]])
    fig_sent.add_trace(
        go.Scatter(x=filtered_df["Date"], y=filtered_df["Close"], name="BTC Close Price", line=dict(color="#00CC96")),
        secondary_y=False
    )
    fig_sent.add_trace(
        go.Scatter(x=filtered_df["Date"], y=filtered_df["Sentiment_Score"], name="VADER Sentiment Score", line=dict(color="#AB63FA", width=1.5)),
        secondary_y=True
    )
    fig_sent.update_yaxes(title_text="BTC Close (USD)", secondary_y=False)
    fig_sent.update_yaxes(title_text="VADER Compound Score (-1 to +1)", secondary_y=True)
    fig_sent.update_layout(height=400, hovermode="x unified")
    st.plotly_chart(fig_sent, width="stretch")

    st.subheader("Average Sentiment Breakdown Across Selected Period")
    avg_pos = filtered_df["Positive_Pct"].mean() * 100
    avg_neg = filtered_df["Negative_Pct"].mean() * 100
    avg_neu = filtered_df["Neutral_Pct"].mean() * 100
    pie_df = pd.DataFrame({
        "Sentiment": ["Positive", "Negative", "Neutral"],
        "Percentage": [avg_pos, avg_neg, avg_neu]
    })
    fig_pie = px.pie(pie_df, names="Sentiment", values="Percentage", color="Sentiment",
                     color_discrete_map={"Positive": "#00CC96", "Negative": "#EF553B", "Neutral": "#636EFA"})
    fig_pie.update_layout(height=320)
    st.plotly_chart(fig_pie, width="stretch")

# --- TAB 3: ON-CHAIN ANALYTICS ---
with tab3:
    st.subheader("Bitcoin Blockchain Network Activity")
    if "Active_Addresses" in filtered_df.columns and "Transaction_Count" in filtered_df.columns:
        c1, c2 = st.columns(2)
        with c1:
            fig_addr = px.line(filtered_df, x="Date", y="Active_Addresses", title="Daily Active Addresses", color_discrete_sequence=["#FFA15A"])
            st.plotly_chart(fig_addr, width="stretch")
        with c2:
            fig_tx = px.line(filtered_df, x="Date", y="Transaction_Count", title="Confirmed Daily Transactions", color_discrete_sequence=["#19D3F3"])
            st.plotly_chart(fig_tx, width="stretch")
    else:
        st.warning("On-chain columns were not found in `bitcoin_merged.csv`.")

# --- TAB 4: PRICE PREDICTION ---
with tab4:
    st.subheader("Test Next-Day Price Direction Forecast on Any Historical Date")
    selected_date = st.selectbox(
        "Choose an Observation Date:",
        options=df["Date"].dt.strftime("%Y-%m-%d").tolist()[::-1]
    )
    row_idx = df[df["Date"].dt.strftime("%Y-%m-%d") == selected_date].index[0]
    obs_row = df.iloc[[row_idx]]

    X_obs = obs_row[bundle["features"]]
    X_obs_proc = bundle["scaler"].transform(X_obs) if bundle["scaler"] is not None else X_obs
    obs_pred = bundle["model"].predict(X_obs_proc)[0]
    obs_prob = bundle["model"].predict_proba(X_obs_proc)[0][1]
    actual_target = int(obs_row["Target"].values[0])

    p1, p2, p3 = st.columns(3)
    p1.metric("Observation Date Close", f"${obs_row['Close'].values[0]:,.2f}")
    p2.metric("Model Prediction (Next Day)", "UP (1)" if obs_pred == 1 else "DOWN (0)", f"UP Prob: {obs_prob*100:.1f}%")
    p3.metric("Actual Next-Day Outcome", "UP (1)" if actual_target == 1 else "DOWN (0)",
              "Correct ✓" if obs_pred == actual_target else "Missed ✗")

    st.write("**Input Features Used for This Prediction:**")
    st.dataframe(obs_row[["Date"] + bundle["features"]], width="stretch")

# --- TAB 5: MODEL COMPARISON ---
with tab5:
    st.subheader("Experimental Evaluation: Model A vs. Model B vs. Model C")
    st.write("Chronological 80/20 Test Set Performance across Feature Sets & Algorithms:")
    st.dataframe(results_df, width="stretch")

    fig_comp = px.bar(
        results_df,
        x="Feature_Set",
        y="F1_Score",
        color="Algorithm",
        barmode="group",
        title="F1-Score Comparison Across Feature Combinations",
        text_auto=".2f"
    )
    fig_comp.update_layout(height=400, yaxis_title="F1-Score (%)")
    st.plotly_chart(fig_comp, width="stretch")

st.divider()
st.caption("Disclaimer: This application is built strictly for academic research and educational demonstration purposes only. Not financial advice.")
