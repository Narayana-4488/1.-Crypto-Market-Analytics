import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

print("1. Loading data/bitcoin_merged.csv...")
df = pd.read_csv("data/bitcoin_merged.csv")
df = df.sort_values("Date").reset_index(drop=True)

# Define the 3 experimental feature sets
market_features = ["Close", "Volume", "Daily_Return", "MA_7", "MA_14", "Volatility_7d"]
sentiment_features = ["Sentiment_Score", "Positive_Pct", "Negative_Pct", "News_Volume"]
onchain_features = [
    c for c in ["Active_Addresses", "Transaction_Count", "Transaction_Volume_USD", "Tx_Growth", "Addr_Growth"]
    if c in df.columns
]

feature_sets = {
    "Model A (Market Only)": market_features,
    "Model B (Market + Sentiment)": market_features + sentiment_features,
    "Model C (Market + Sentiment + On-Chain)": market_features + sentiment_features + onchain_features
}

# Chronological 80/20 Train-Test Split (No random shuffling for time-series)
split_idx = int(len(df) * 0.80)
train_df = df.iloc[:split_idx]
test_df = df.iloc[split_idx:]

print(f"   Train period: {train_df['Date'].min()} to {train_df['Date'].max()} ({len(train_df)} days)")
print(f"   Test period:  {test_df['Date'].min()} to {test_df['Date'].max()} ({len(test_df)} days)\n")

algorithms = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric="logloss")
}

results = []
best_f1 = -1.0
best_bundle = None

for set_name, cols in feature_sets.items():
    X_train = train_df[cols]
    y_train = train_df["Target"]
    X_test = test_df[cols]
    y_test = test_df["Target"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    for algo_name, model in algorithms.items():
        # Use scaled features for Logistic Regression; raw features work cleanly for trees
        if algo_name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
            probs = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            probs = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        cm = confusion_matrix(y_test, preds).tolist()

        results.append({
            "Feature_Set": set_name,
            "Algorithm": algo_name,
            "Accuracy": round(acc * 100, 2),
            "Precision": round(prec * 100, 2),
            "Recall": round(rec * 100, 2),
            "F1_Score": round(f1 * 100, 2),
            "Confusion_Matrix": str(cm)
        })

        # Track the best combined model (or overall best) for the dashboard
        if set_name == "Model C (Market + Sentiment + On-Chain)" and f1 > best_f1:
            best_f1 = f1
            best_bundle = {
                "model": model,
                "scaler": scaler if algo_name == "Logistic Regression" else None,
                "features": cols,
                "algo_name": algo_name,
                "set_name": set_name
            }

results_df = pd.DataFrame(results)
results_df.to_csv("model_results.csv", index=False)
joblib.dump(best_bundle, "crypto_model.pkl")

print("=== EXPERIMENTAL RESULTS (TEST SET) ===")
print(results_df[["Feature_Set", "Algorithm", "Accuracy", "Precision", "Recall", "F1_Score"]].to_string(index=False))
print(f"\nSaved comparison table to model_results.csv")
print(f"Saved best combined model ({best_bundle['algo_name']}) to crypto_model.pkl")
