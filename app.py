from flask import Flask, render_template, request
from data.live_data import get_lat_lon, get_pollutants
from models.predict import forecast_aqi

import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime, timedelta

app = Flask(__name__)

# ======================================================
# LOAD MODEL ASSETS
# ======================================================
SCALER_PATH = "models/aqi_scaler.pkl"
FEATURE_PATH = "models/aqi_features.json"
DATA_PATH = "data/phase1_feature_engineered_dataset.csv"

scaler = joblib.load(SCALER_PATH)

with open(FEATURE_PATH) as f:
    FEATURE_COLS = json.load(f)

# Load dataset once
df = pd.read_csv(DATA_PATH, parse_dates=["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)



#=======================================================
def explain_aqi(pollutants):
    mapping = {
        "PM2.5": pollutants.get("pm2_5", 0),
        "PM10": pollutants.get("pm10", 0),
        "NO2": pollutants.get("no2", 0),
        "SO2": pollutants.get("so2", 0),
        "CO": pollutants.get("co", 0),
        "NH3": pollutants.get("nh3", 0)
    }

    dominant = max(mapping, key=mapping.get)

    explanations = {
        "PM2.5": "Fine particles that penetrate deep into lungs and bloodstream.",
        "PM10": "Dust particles affecting respiratory system.",
        "NO2": "Traffic-related gas causing airway inflammation.",
        "SO2": "Industrial emissions affecting breathing.",
        "CO": "Reduces oxygen delivery in the body.",
        "NH3": "Agricultural pollutant causing irritation."
    }

    return dominant, explanations[dominant]
#==============================================
# ======================================================
# EXPLAINABLE AI FUNCTIONS
# ======================================================

def pollutant_contribution(pollutants):
    weights = {
        "PM2.5": 0.35,
        "PM10": 0.25,
        "NO2": 0.15,
        "SO2": 0.10,
        "CO": 0.10,
        "NH3": 0.05
    }

    values = {
        "PM2.5": pollutants.get("pm2_5", 0),
        "PM10": pollutants.get("pm10", 0),
        "NO2": pollutants.get("no2", 0),
        "SO2": pollutants.get("so2", 0),
        "CO": pollutants.get("co", 0),
        "NH3": pollutants.get("nh3", 0)
    }

    score = {k: values[k] * weights[k] for k in weights}
    total = sum(score.values()) or 1

    return {k: round((v / total) * 100, 2) for k, v in score.items()}


def aqi_reasoning(aqi, dominant_pollutant):
    if aqi <= 50:
        return f"AQI is low due to minimal {dominant_pollutant} concentration."
    elif aqi <= 100:
        return f"Moderate AQI mainly driven by {dominant_pollutant}."
    elif aqi <= 200:
        return f"High AQI caused by elevated {dominant_pollutant} levels."
    else:
        return f"Severe AQI dominated by extreme {dominant_pollutant} pollution."


def health_advisory(aqi):
    if aqi <= 50:
        return "Air quality is satisfactory. Ideal for outdoor activities."
    elif aqi <= 100:
        return "Sensitive individuals should limit prolonged outdoor exertion."
    elif aqi <= 200:
        return "People with respiratory issues should avoid outdoor activity."
    else:
        return "Everyone should avoid outdoor exposure."


# ======================================================
# ROUTES
# ======================================================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    global df

    city = request.form.get("city")

    # ------------------------------
    # Get live coordinates
    # ------------------------------
    lat, lon = get_lat_lon(city)
    if lat is None:
        return render_template("index.html", error="City not found")

    # ------------------------------
    # Get live pollutants
    # ------------------------------
    pollutants = get_pollutants(lat, lon)
    now = datetime.now()



    # ------------------------------
    # Compute AQI (placeholder logic)
    # ------------------------------
    current_aqi = round(pollutants["pm2_5"] * 2)
    

# ------------------------------
# Explainable AQI
# ------------------------------
    dominant_pollutant, explanation = explain_aqi(pollutants)
    contribution = pollutant_contribution(pollutants)
    aqi_reason = aqi_reasoning(current_aqi, dominant_pollutant)
    health_msg = health_advisory(current_aqi)
# --- NEW: prepare values for textual bars ---
    dominant_pct = contribution[dominant_pollutant]  # dominant pollutant %
    pollutant_bars = {}
    for k, v in contribution.items():
         bar_length = int(v // 2)  # scale contribution to ~50 blocks
         pollutant_bars[k] = "█" * bar_length + f" {v}%"


    # ------------------------------
    # Feature Engineering
    # ------------------------------
    dow = now.weekday()
    month = now.month

    dow_sin = np.sin(2 * np.pi * dow / 7)
    dow_cos = np.cos(2 * np.pi * dow / 7)
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)

    last_30 = df.tail(30)

    aqi_hist = list(last_30["aqi"])
    pm25_hist = list(last_30["pm2_5"])
    pm10_hist = list(last_30["pm10"])

    city_id = last_30["city_id"].iloc[-1]

    new_row = {
        "datetime": now,
        "pm2_5": pollutants["pm2_5"],
        "pm10": pollutants["pm10"],
        "no": pollutants.get("no", 0.0),
        "no2": pollutants["no2"],
        "so2": pollutants["so2"],
        "nh3": pollutants.get("nh3", 0.0),
        "co": pollutants["co"],

        "dayofweek": dow,
        "month": month,
        "dow_sin": dow_sin,
        "dow_cos": dow_cos,
        "month_sin": month_sin,
        "month_cos": month_cos,

        "aqi_lag_1": aqi_hist[-1],
        "pm25_lag_1": pm25_hist[-1],
        "pm10_lag_1": pm10_hist[-1],

        "aqi_lag_3": aqi_hist[-3],
        "pm25_lag_3": pm25_hist[-3],
        "pm10_lag_3": pm10_hist[-3],

        "aqi_lag_7": aqi_hist[-7],
        "pm25_lag_7": pm25_hist[-7],
        "pm10_lag_7": pm10_hist[-7],

        "aqi_lag_14": aqi_hist[-14],
        "pm25_lag_14": pm25_hist[-14],
        "pm10_lag_14": pm10_hist[-14],

        "aqi_lag_30": aqi_hist[0],
        "pm25_lag_30": pm25_hist[0],
        "pm10_lag_30": pm10_hist[0],

        "aqi_roll_mean_7": np.mean(aqi_hist[-7:]),
        "aqi_roll_std_7": np.std(aqi_hist[-7:]),
        "aqi_roll_mean_14": np.mean(aqi_hist[-14:]),
        "aqi_roll_std_14": np.std(aqi_hist[-14:]),
        "aqi_roll_mean_30": np.mean(aqi_hist),
        "aqi_roll_std_30": np.std(aqi_hist),

        "city_id": city_id,
        "aqi": current_aqi
    }

    # ------------------------------
    # Append & persist CSV
    # ------------------------------
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(DATA_PATH, index=False)

    # ------------------------------
    # Forecast
    # ------------------------------
    last_30_df = df[FEATURE_COLS].tail(30)

    forecast_7 = forecast_aqi(last_30_df, days=7) 
    forecast_30 = forecast_aqi(last_30_df, days=30)
    # ------------------------------
    # Generate real dates
    # ------------------------------
    forecast_7_dates = [
        (now + timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range(1, 8)
    ]

    forecast_30_dates = [
        (now + timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range(1, 31)
    ]

    # ------------------------------
    # Send to dashboard
    # ------------------------------

    data = {
        "city": city,
        "lat": lat,
        "lon": lon,
        "current_aqi": current_aqi,
        "category": (
            "Good" if current_aqi <= 50 else
            "Satisfactory" if current_aqi <= 100 else
            "Moderate" if current_aqi <= 200 else
            "Poor"
        ),
        "pollutants": pollutants,
        "pollutant_contribution": contribution,
        "aqi_reason": aqi_reason,
        "health_msg": health_msg,
        "forecast_7": forecast_7,
        "forecast_30": forecast_30,
        "forecast_7_dates": forecast_7_dates,
        "forecast_30_dates": forecast_30_dates,
        "dominant_pollutant": dominant_pollutant,
        "explanation": explanation,
        # <- add these if you want textual bars
        "pollutant_bars": pollutant_bars,
        "dominant_pct": dominant_pct,
    }

    return render_template("dashboard.html", data=data)


if __name__ == "__main__":
    app.run(debug=True)   