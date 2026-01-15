# stock_prediction_csv_final.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# -------------------------------
# 1. Load CSV
# -------------------------------
csv_path = r"D:\Python_Codenera\Assignments\DS_project\stock_data.csv"  # Use your actual CSV path
data = pd.read_csv(csv_path)
print("Data loaded successfully:")
print(data.head())

# -------------------------------
# 2. Use 'Close' prices
# -------------------------------
prices = data['Close'].values.reshape(-1, 1)

# -------------------------------
# 3. Scale data
# -------------------------------
scaler = MinMaxScaler()
prices_scaled = scaler.fit_transform(prices)

# -------------------------------
# 4. Random Forest
# -------------------------------
X = np.arange(len(prices)).reshape(-1, 1)
y = prices.flatten()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# -------------------------------
# 5. LSTM
# -------------------------------
def create_sequences(data, seq_len=5):
    X_seq, y_seq = [], []
    for i in range(len(data)-seq_len):
        X_seq.append(data[i:i+seq_len])
        y_seq.append(data[i+seq_len])
    return np.array(X_seq), np.array(y_seq)

seq_len = 5
X_lstm, y_lstm = create_sequences(prices_scaled, seq_len)
split = int(len(X_lstm)*0.8)
X_train_lstm, X_test_lstm = X_lstm[:split], X_lstm[split:]
y_train_lstm, y_test_lstm = y_lstm[:split], y_lstm[split:]

model = Sequential()
model.add(LSTM(50, activation='relu', input_shape=(seq_len,1)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')
model.fit(X_train_lstm, y_train_lstm, epochs=10, verbose=0)

y_pred_lstm = model.predict(X_test_lstm)
y_pred_lstm_rescaled = scaler.inverse_transform(y_pred_lstm)

# -------------------------------
# 6. ARIMA
# -------------------------------
arima_order = (5, 1, 0)
arima_model = ARIMA(y_train, order=arima_order)
arima_model_fit = arima_model.fit()
y_pred_arima = arima_model_fit.forecast(steps=len(y_test))

# -------------------------------
# 7. Align lengths
# -------------------------------
min_len = min(len(y_test), len(y_pred_rf), len(y_pred_lstm_rescaled), len(y_pred_arima))
y_test_aligned = y_test[:min_len]
y_pred_rf_aligned = y_pred_rf[:min_len]
y_pred_lstm_aligned = y_pred_lstm_rescaled.flatten()[:min_len]
y_pred_arima_aligned = y_pred_arima[:min_len]

# -------------------------------
# 8. Evaluate
# -------------------------------
rmse_rf = np.sqrt(mean_squared_error(y_test_aligned, y_pred_rf_aligned))
mae_rf = mean_absolute_error(y_test_aligned, y_pred_rf_aligned)

rmse_lstm = np.sqrt(mean_squared_error(y_test_aligned, y_pred_lstm_aligned))
mae_lstm = mean_absolute_error(y_test_aligned, y_pred_lstm_aligned)

rmse_arima = np.sqrt(mean_squared_error(y_test_aligned, y_pred_arima_aligned))
mae_arima = mean_absolute_error(y_test_aligned, y_pred_arima_aligned)

print(f"Random Forest -> RMSE: {rmse_rf:.2f}, MAE: {mae_rf:.2f}")
print(f"LSTM          -> RMSE: {rmse_lstm:.2f}, MAE: {mae_lstm:.2f}")
print(f"ARIMA         -> RMSE: {rmse_arima:.2f}, MAE: {mae_arima:.2f}")

# -------------------------------
# 9. Save predictions
# -------------------------------
results = pd.DataFrame({
    'Actual': y_test_aligned,
    'RandomForest_Pred': y_pred_rf_aligned,
    'LSTM_Pred': y_pred_lstm_aligned,
    'ARIMA_Pred': y_pred_arima_aligned
})
results.to_csv('stock_predictions.csv', index=False)
print("Predictions saved to 'stock_predictions.csv'")

# -------------------------------
# 10. Plot predictions
# -------------------------------
plt.figure(figsize=(12,6))
plt.plot(y_test_aligned, label='Actual')
plt.plot(y_pred_rf_aligned, label='Random Forest')
plt.plot(y_pred_lstm_aligned, label='LSTM')
plt.plot(y_pred_arima_aligned, label='ARIMA')
plt.xlabel('Time')
plt.ylabel('Stock Price')
plt.legend()
plt.tight_layout()
plt.savefig('stock_price_plot.png')
print("Plot saved as 'stock_price_plot.png'")
