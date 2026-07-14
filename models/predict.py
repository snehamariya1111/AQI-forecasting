import numpy as np
import pandas as pd
import joblib
import json
from tensorflow.keras.models import load_model

# -----------------------------
# Load model (NO compile)
# -----------------------------
model = load_model(
    "models/aqi_lstm_live.h5",
    compile=False
)

# -----------------------------
# Load scaler & features
# -----------------------------
scaler = joblib.load("models/aqi_scaler.pkl")

with open("models/aqi_features.json") as f:
    feature_cols = json.load(f)

LOOKBACK = 30


# -----------------------------
# Recursive AQI Forecast
# -----------------------------
def forecast_aqi(last_30_df, days=7):
    """
    last_30_df : DataFrame with EXACT feature_cols (last 30 timesteps)
    days       : forecast horizon
    """

    # Copy histories
    aqi_history = list(last_30_df["aqi_lag_1"].values[::-1])
    pm25_history = list(last_30_df["pm25_lag_1"].values[::-1])
    pm10_history = list(last_30_df["pm10_lag_1"].values[::-1])

    last_30 = last_30_df.copy()
    forecasts = []

    for _ in range(days):

        # -------------------------
        # AQI lag features
        # -------------------------
        aqi_lag_1  = aqi_history[-1]
        aqi_lag_3  = aqi_history[-3]
        aqi_lag_7  = aqi_history[-7]
        aqi_lag_14 = aqi_history[-14]
        aqi_lag_30 = aqi_history[0]

        # -------------------------
        # PM lag features
        # -------------------------
        pm25_lag_1  = pm25_history[-1]
        pm25_lag_3  = pm25_history[-3]
        pm25_lag_7  = pm25_history[-7]
        pm25_lag_14 = pm25_history[-14]
        pm25_lag_30 = pm25_history[0]

        pm10_lag_1  = pm10_history[-1]
        pm10_lag_3  = pm10_history[-3]
        pm10_lag_7  = pm10_history[-7]
        pm10_lag_14 = pm10_history[-14]
        pm10_lag_30 = pm10_history[0]

        # -------------------------
        # Rolling stats
        # -------------------------
        aqi_roll_mean_7  = np.mean(aqi_history[-7:])
        aqi_roll_std_7   = np.std(aqi_history[-7:])

        aqi_roll_mean_14 = np.mean(aqi_history[-14:])
        aqi_roll_std_14  = np.std(aqi_history[-14:])

        aqi_roll_mean_30 = np.mean(aqi_history)
        aqi_roll_std_30  = np.std(aqi_history)

        # -------------------------
        # Build future row
        # (Static features reused)
        # -------------------------
        base = last_30.iloc[-1].to_dict()

        base.update({
            "aqi_lag_1": aqi_lag_1,
            "aqi_lag_3": aqi_lag_3,
            "aqi_lag_7": aqi_lag_7,
            "aqi_lag_14": aqi_lag_14,
            "aqi_lag_30": aqi_lag_30,

            "pm25_lag_1": pm25_lag_1,
            "pm25_lag_3": pm25_lag_3,
            "pm25_lag_7": pm25_lag_7,
            "pm25_lag_14": pm25_lag_14,
            "pm25_lag_30": pm25_lag_30,

            "pm10_lag_1": pm10_lag_1,
            "pm10_lag_3": pm10_lag_3,
            "pm10_lag_7": pm10_lag_7,
            "pm10_lag_14": pm10_lag_14,
            "pm10_lag_30": pm10_lag_30,

            "aqi_roll_mean_7": aqi_roll_mean_7,
            "aqi_roll_std_7": aqi_roll_std_7,
            "aqi_roll_mean_14": aqi_roll_mean_14,
            "aqi_roll_std_14": aqi_roll_std_14,
            "aqi_roll_mean_30": aqi_roll_mean_30,
            "aqi_roll_std_30": aqi_roll_std_30,
        })

        future_row = pd.DataFrame([base])[feature_cols]

        # -------------------------
        # Scale & reshape
        # -------------------------
        future_scaled = scaler.transform(future_row)

        X = np.vstack([
            last_30.values[1:],
            future_scaled
        ]).reshape(1, LOOKBACK, len(feature_cols))

        # -------------------------
        # Predict
        # -------------------------
        pred = float(model.predict(X, verbose=0)[0][0])
        forecasts.append(round(pred, 2))

        # -------------------------
        # Recursive update
        # -------------------------
        aqi_history.append(pred); aqi_history.pop(0)
        pm25_history.append(base["pm2_5"]); pm25_history.pop(0)
        pm10_history.append(base["pm10"]); pm10_history.pop(0)

        last_30 = pd.concat(
            [last_30.iloc[1:], future_row],
            ignore_index=True
        )

    return forecasts
