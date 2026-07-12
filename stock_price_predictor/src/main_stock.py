# src/main_stock.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import yfinance as yf

# 1. Download historical data
ticker = "RELIANCE.NS"  # Change to any stock (e.g., "TCS.NS", "AAPL")
data = yf.download(ticker, start="2015-01-01", end="2024-12-31")

df = data[['Close']].copy()
df = df.dropna()

# 2. Create features: use past N days to predict next day
N = 5  # number of past days
df['Target'] = df['Close'].shift(-1)  # next day's price

for i in range(1, N + 1):
    df[f'Close_{i}d'] = df['Close'].shift(i)

df = df.dropna()

# 3. Features and target
feature_cols = [f'Close_{i}d' for i in range(1, N + 1)]
X = df[feature_cols]
y = df['Target']

# 4. Train-test split (time-based, no shuffle)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# 5. Train Linear Regression model
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

mse_lr = mean_squared_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

print("=== Linear Regression ===")
print(f"MSE: {mse_lr:.4f}")
print(f"R2: {r2_lr:.4f}")

# 6. Train Random Forest model (optional, more advanced)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

mse_rf = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print("\n=== Random Forest Regressor ===")
print(f"MSE: {mse_rf:.4f}")
print(f"R2: {r2_rf:.4f}")

# 7. Plot actual vs predicted (using Linear Regression)
plt.figure(figsize=(10, 5))
plt.plot(y_test.index, y_test, label="Actual")
plt.plot(y_test.index, y_pred_lr, label="Predicted (LR)", linestyle="--")
plt.title(f"{ticker} - Actual vs Predicted Close Price")
plt.xlabel("Day")
plt.ylabel("Close Price")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()

# 8. Predict next day using last N days
last_n_days = df[feature_cols].iloc[-1].values
next_day_pred_lr = lr_model.predict([last_n_days])[0]
next_day_pred_rf = rf_model.predict([last_n_days])[0]

print(f"\nPredicted next day close price:")
print(f"  Linear Regression: {next_day_pred_lr:.4f}")
print(f"  Random Forest: {next_day_pred_rf:.4f}")