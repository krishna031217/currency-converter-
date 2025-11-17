import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

print("Fetching data...")
data = yf.download("USDINR=X", start="2018-01-01", end="2025-01-01")

# Defensive: check data was downloaded
if data is None or data.empty:
    raise SystemExit("No data downloaded. Check your network or ticker symbol.")

# Work with a copy of close prices
close_series = data['Close'].dropna().copy()
if close_series.empty:
    raise SystemExit("No 'Close' price data available after dropna().")

# Prepare dataframe where Target = next day's close
df = pd.DataFrame({'Close': close_series})
df['Target'] = df['Close'].shift(-1)

# We'll keep df_with_target for training (drop the last row which has NaN target)
df_with_target = df.dropna().copy()

# Features and target
X = df_with_target[['Close']].values  # 2D array
y = df_with_target['Target'].values   # 1D array

# Train / test split (time-series style: no shuffle)
split_index = int(len(X) * 0.8)
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
pred = model.predict(X_test)
mse = mean_squared_error(y_test, pred)
print(f"Model trained successfully ✅\nMean Squared Error: {mse:.6f}")

# Predict next day rate using the actual most-recent close from downloaded data
most_recent_close = close_series.iloc[-1]   # from original close_series (not df_with_target)
last_rate = np.array([[most_recent_close]])
next_rate_arr = model.predict(last_rate)
next_rate = float(next_rate_arr[0])  # ensure Python float

print(f"\nMost recent Close (from data): {most_recent_close:.4f}")
print(f"Predicted Next Day USD → INR rate: {next_rate:.4f}")

# Visualization (will work in most environments)
plt.figure(figsize=(10,6))
plt.plot(y_test, label='Actual (test)')
plt.plot(pred, label='Predicted (test)')
plt.legend()
plt.title("USD to INR — Actual vs Predicted (test set)")
plt.xlabel("Test sample index")
plt.ylabel("Exchange Rate (INR)")
plt.tight_layout()
plt.show()

# Conversion function with error handling for user input
def convert(amount_usd, rate):
    return amount_usd * rate

try:
    amount_usd = float(input("\nEnter amount in USD to convert: ").strip())
    converted = convert(amount_usd, next_rate)
    print(f"\nPredicted Conversion: {amount_usd:.2f} USD ≈ {converted:.2f} INR")
except ValueError:
    print("Invalid amount entered. Please enter a numeric value like 12.50.")
except Exception as e:
    print("An unexpected error occurred:", str(e))
