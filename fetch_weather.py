#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 14 20:02:13 2025
@author: osamaessa
"""

import requests
import pandas as pd
from datetime import date, timedelta
import os

# 🌍 Coordinates for Uganda districts
DISTRICTS = {
    "Busia": (0.46, 34.12),
    "Gulu": (2.77, 32.30),
    "Arua": (3.03, 30.91)
}

def fetch_weather(lat, lon, days=30):
    """Fetch NASA POWER weather data for given coordinates."""
    today = date.today()
    start = (today - timedelta(days=days)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")

    url = (
        f"https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters=T2M,RH2M,PRECTOTCORR"
        f"&community=AG"
        f"&start={start}&end={end}"
        f"&latitude={lat}&longitude={lon}&format=JSON"
    )

    print(f"⏳ Fetching weather data for ({lat}, {lon}) …")
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    data = r.json()["properties"]["parameter"]

    df = pd.DataFrame({
        "Date": list(data["T2M"].keys()),
        "Temperature_C": list(data["T2M"].values()),
        "Humidity_%": list(data["RH2M"].values()),
        "Rainfall_mm": list(data["PRECTOTCORR"].values())
    })
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[(df["Temperature_C"] > -50) & (df["Humidity_%"] > 0) & (df["Rainfall_mm"] >= 0)]

    # Print summary
    print(f"✅ {len(df)} records | Avg Temp: {df['Temperature_C'].mean():.1f}°C | "
          f"Avg Humidity: {df['Humidity_%'].mean():.1f}% | "
          f"Total Rainfall: {df['Rainfall_mm'].sum():.1f} mm")

    return df


def fetch_all_districts():
    """Fetch and save data for all Ugandan districts."""
    os.makedirs("data", exist_ok=True)
    for name, (lat, lon) in DISTRICTS.items():
        df = fetch_weather(lat, lon)
        path = f"data/{name}_weather.csv"
        df.to_csv(path, index=False)
        print(f"💾 Saved {name} data → {path}\n")


if __name__ == "__main__":
    fetch_all_districts()