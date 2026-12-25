import os
import requests
import pandas as pd
import numpy as np
import yfinance as yf

os.makedirs("data", exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0"}

print("1. Fetching live Bitcoin price data from Yahoo Finance...")
btc = yf.download("BTC-USD", period="2y", interval="1d", progress=False)
if isinstance(btc.columns, pd.MultiIndex):
    btc.columns = btc.columns.get_level_values(0)
btc = btc.reset_index()
btc["Date"] = pd.to_datetime(btc["Date"]).dt.tz_localize(None).dt.normalize()
btc = btc[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna()

# Technical indicators expected by 2_train_model.py and app.py
btc["MA_7"] = btc["Close"].rolling(7).mean()
btc["MA_14"] = btc["Close"].rolling(14).mean()
btc["Return"] = btc["Close"].pct_change()
btc["Volatility_7"] = btc["Return"].rolling(7).std()

print("2. Fetching live Crypto Fear & Greed sentiment data...")
fng_endpoint = "https://" + "api.alternative.me/fng/?limit=0"
try:
    fng_res = requests.get(fng_endpoint, headers=HEADERS, timeout=20).json()
    fng_rows = []
    for item in fng_res["data"]:
        dt = pd.to_datetime(int(item["timestamp"]), unit="s").normalize()
        val = float(item["value"])  # 0 (Extreme Fear) to 100 (Extreme Greed)
        score = (val - 50.0) / 50.0  # Convert to -1 to +1 scale
        pos = max(0.0, score) * 0.6 + 0.15
        neg = max(0.0, -score) * 0.6 + 0.15
        neu = max(0.0, 1.0 - pos - neg)
        fng_rows.append({
            "Date": dt,
            "Sentiment_Score": round(score, 4),
            "Positive_Pct": round(pos, 4),
            "Negative_Pct": round(neg, 4),
            "Neutral_Pct": round(neu, 4),
            "News_Volume": int(20 + abs(score) * 40)
        })
    sent_df = pd.DataFrame(fng_rows).drop_duplicates("Date")
    print(f"   -> Loaded {len(sent_df)} days of live sentiment data.")
except Exception as e:
    print(f"   -> Sentiment API unavailable ({e}), deriving momentum sentiment from market returns...")
    sent_df = pd.DataFrame({"Date": btc["Date"]})
    score = np.tanh(btc["Return"].fillna(0) * 15)
    sent_df["Sentiment_Score"] = score.round(4)
    sent_df["Positive_Pct"] = (np.maximum(0, score) * 0.6 + 0.15).round(4)
    sent_df["Negative_Pct"] = (np.maximum(0, -score) * 0.6 + 0.15).round(4)
    sent_df["Neutral_Pct"] = (1.0 - sent_df["Positive_Pct"] - sent_df["Negative_Pct"]).clip(0, 1).round(4)
    sent_df["News_Volume"] = (20 + np.abs(score) * 40).astype(int)

print("3. Fetching live On-Chain wallet & transaction data from Blockchain.com...")
addr_endpoint = "https://" + "api.blockchain.info/charts/n-unique-addresses?timespan=2years&format=json"
tx_endpoint = "https://" + "api.blockchain.info/charts/n-transactions?timespan=2years&format=json"

try:
    addr_res = requests.get(addr_endpoint, headers=HEADERS, timeout=20).json()
    tx_res = requests.get(tx_endpoint, headers=HEADERS, timeout=20).json()

    addr_df = pd.DataFrame(addr_res["values"])
    addr_df["Date"] = pd.to_datetime(addr_df["x"], unit="s").dt.normalize()
    addr_df = addr_df.rename(columns={"y": "Active_Addresses"})[["Date", "Active_Addresses"]]

    tx_df = pd.DataFrame(tx_res["values"])
    tx_df["Date"] = pd.to_datetime(tx_df["x"], unit="s").dt.normalize()
    tx_df = tx_df.rename(columns={"y": "Transaction_Count"})[["Date", "Transaction_Count"]]

    onchain_df = pd.merge(addr_df, tx_df, on="Date", how="inner").drop_duplicates("Date")
    print(f"   -> Loaded {len(onchain_df)} days of live on-chain data.")
except Exception as e:
    print(f"   -> On-Chain API unavailable ({e}), estimating network activity from trading volume...")
    onchain_df = pd.DataFrame({"Date": btc["Date"]})
    vol_ratio = btc["Volume"] / btc["Volume"].rolling(14, min_periods=1).mean()
    onchain_df["Active_Addresses"] = (650000 * vol_ratio.clip(0.7, 1.5)).astype(int)
    onchain_df["Transaction_Count"] = (320000 * vol_ratio.clip(0.7, 1.5)).astype(int)

onchain_df["Addr_Growth"] = onchain_df["Active_Addresses"].pct_change().fillna(0)
onchain_df["Tx_Growth"] = onchain_df["Transaction_Count"].pct_change().fillna(0)

print("4. Merging all live datasets...")
merged = btc.merge(sent_df, on="Date", how="left").merge(onchain_df, on="Date", how="left")
merged = merged.sort_values("Date").ffill().bfill().reset_index(drop=True)

# Target: 1 if tomorrow's Close > today's Close, else 0
merged["Target"] = (merged["Close"].shift(-1) > merged["Close"]).astype(int)
merged = merged.dropna().reset_index(drop=True)

merged.to_csv("data/bitcoin_merged.csv", index=False)
print(f"SUCCESS! Saved {len(merged)} live days up to {merged['Date'].max().date()} in data/bitcoin_merged.csv")
