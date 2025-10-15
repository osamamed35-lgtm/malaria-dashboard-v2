#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 15 2025
Refactored by ChatGPT (GPT-5)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from fetch_weather import fetch_weather, DISTRICTS

# 🧭 PAGE SETUP
st.set_page_config(
    page_title="Malaria Early-Warning Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 🎨 LOAD CUSTOM CSS
with open("styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# 🧩 LOAD DATA + MODEL
districts = {
    "Busia": "busia_malaria_enriched.csv",
    "Gulu":  "busia_malaria_enriched.csv",
    "Arua":  "busia_malaria_enriched.csv"
}

rf = joblib.load("malaria_rf_model.pkl")
st.title("🦟 Multi-District Malaria Early-Warning System")

# 🌍 Sidebar Inputs
district = st.sidebar.selectbox("🌍 Select District", list(districts.keys()))
use_live = st.sidebar.toggle("🔄 Use Live Weather Data", value=False)
df = pd.read_csv(districts[district], parse_dates=["Month"])
features = ["Busia_Malaria_Cases_per_100k", "Malaria_prev1",
            "Rainfall_mm_prev1", "Humidity_%_prev1", "VC_Index"]

curr_cases = st.sidebar.number_input("Current malaria cases/100k", 0.0, 1000.0, 150.0)
prev_cases = st.sidebar.number_input("Previous month malaria cases/100k", 0.0, 1000.0, 120.0)

if use_live:
    st.sidebar.info(f"Fetching NASA weather for **{district}** ⏳")
    lat, lon = DISTRICTS[district]
    wx = fetch_weather(lat, lon, days=30)
    rainfall = float(wx["Rainfall_mm"].sum())
    humidity = float(wx["Humidity_%"].mean())
    temp = float(wx["Temperature_C"].mean())
    st.sidebar.success(f"✅ Live data loaded!\nRainfall {rainfall:.1f} mm | Humidity {humidity:.1f}% | Temp {temp:.1f}°C")
else:
    rainfall = st.sidebar.slider("Rainfall (mm)", 0.0, 500.0, 180.0)
    humidity = st.sidebar.slider("Humidity (%)", 20.0, 100.0, 80.0)
    temp = st.sidebar.slider("Temperature (°C)", 15.0, 40.0, 28.0)

# 🧮 Compute VC Index
rain = (rainfall - df["Rainfall_mm_prev1"].min()) / (df["Rainfall_mm_prev1"].max() - df["Rainfall_mm_prev1"].min())
temp_n = (temp - df["Temperature_C_prev1"].min()) / (df["Temperature_C_prev1"].max() - df["Temperature_C_prev1"].min())
hum = (humidity - df["Humidity_%_prev1"].min()) / (df["Humidity_%_prev1"].max() - df["Humidity_%_prev1"].min())
vc_index = (rain * (temp_n**2) * (hum**3)) / (1 - hum + 1e-6)

new_obs = pd.DataFrame({
    "Busia_Malaria_Cases_per_100k": [curr_cases],
    "Malaria_prev1": [prev_cases],
    "Rainfall_mm_prev1": [rainfall],
    "Humidity_%_prev1": [humidity],
    "VC_Index": [vc_index]
})

prob = rf.predict_proba(new_obs)[:, 1][0]
pred = rf.predict(new_obs)[0]
risk = prob * 100

# 🧱 DEFINE COLOR HELPERS
def risk_color(r):
    if r <= 40: return "#00b050"
    elif r <= 60: return "#ffd700"
    elif r <= 80: return "#ff8c00"
    else: return "#ff0000"

# ===========================================================
# 📊 LAYOUT: TABS
# ===========================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🏠 Overview", "📅 Forecast", "🚨 Alerts", "🗺️ Map", "🧩 Scenarios"]
)

# -----------------------------------------------------------
# 🏠 OVERVIEW — AI-Style Glowing Metric Card
# -----------------------------------------------------------
with tab1:
    glow_color = risk_color(risk)
    risk_text = (
        "LOW" if risk <= 40 else
        "MODERATE" if risk <= 60 else
        "HIGH" if risk <= 80 else
        "CRITICAL"
    )
    st.markdown(f"""
    <div style="
        background: rgba(255,255,255,0.8);
        border-radius: 20px;
        padding: 30px;
        text-align: center;
        box-shadow: 0 0 30px {glow_color}80;
        animation: pulseGlow 2s infinite alternate;
        backdrop-filter: blur(6px);
    ">
        <h2 style="color:#045d56; margin-bottom:4px;">🦟 MALARIA RISK MONITOR</h2>
        <h1 style="color:{glow_color}; font-size:64px; margin:0;">{risk:.1f}%</h1>
        <h3 style="color:{glow_color}; margin-top:4px;">{risk_text} RISK</h3>
        <p style="color:#333; font-size:14px;">
            Conditions → Rain {rainfall:.0f} mm | Humidity {humidity:.0f}% | Temp {temp:.1f}°C
        </p>
    </div>
    <style>
    @keyframes pulseGlow {{
      from {{ box-shadow: 0 0 10px {glow_color}40; }}
      to   {{ box-shadow: 0 0 30px {glow_color}B0; }}
    }}
    </style>
    """, unsafe_allow_html=True)

    if pred == 1:
        st.error(f"🚨 ALERT: High malaria risk expected in {district} ({risk:.1f}%)")
    else:
        st.success(f"✅ Normal risk expected in {district} ({risk:.1f}%)")

# -----------------------------------------------------------
# 📅 FORECAST — NASA-linked 3-Month Outlook
# -----------------------------------------------------------
with tab2:
    try:
        weather = pd.read_csv("data/today_weather.csv")
        avg_rain = weather["Rainfall_mm"].mean()
        avg_temp = weather["Temperature_C"].mean()
        avg_hum  = weather["Humidity_%"].mean()

        rain_dev = (avg_rain - df["Rainfall_mm_prev1"].mean()) / df["Rainfall_mm_prev1"].std()
        temp_dev = (avg_temp - df["Temperature_C_prev1"].mean()) / df["Temperature_C_prev1"].std()
        hum_dev  = (avg_hum  - df["Humidity_%_prev1"].mean())  / df["Humidity_%_prev1"].std()

        base = risk
        forecast_data = [
            {"month": "Nov", "risk": base * (1 + 0.05 * rain_dev + 0.03 * hum_dev - 0.02 * temp_dev)},
            {"month": "Dec", "risk": base * (1 + 0.03 * rain_dev + 0.02 * hum_dev)},
            {"month": "Jan", "risk": base * (1 + 0.04 * hum_dev - 0.01 * temp_dev)}
        ]
        st.success("✅ Linked with real NASA weather trends (30-day window)")
    except Exception as e:
        st.warning(f"⚠️ Could not fetch NASA data: {e}")
        forecast_data = [
            {"month": "Nov", "risk": risk * 1.05},
            {"month": "Dec", "risk": risk * 0.95},
            {"month": "Jan", "risk": risk * 1.10}
        ]

    st.markdown("### 📅 3-Month Risk Outlook")
    cols = st.columns(3)
    for i, fc in enumerate(forecast_data):
        color = risk_color(fc["risk"])
        with cols[i]:
            st.markdown(
                f"""
                <div style="background-color:white; border-radius:16px; padding:16px;
                            text-align:center; box-shadow:0 4px 10px rgba(0,0,0,0.1);">
                    <h3 style="color:{color}; margin:0;">{fc["month"]}</h3>
                    <p style="font-size:28px; color:{color}; margin:8px 0;">{fc["risk"]:.1f}%</p>
                    <small>Predicted malaria risk</small>
                </div>
                """, unsafe_allow_html=True
            )

# -----------------------------------------------------------
# 🚨 ALERTS — Environmental anomalies
# -----------------------------------------------------------
with tab3:
    st.markdown("### 🚨 Environmental Alerts")
    alert_html = ""
    if rainfall > df["Rainfall_mm_prev1"].mean() + 2 * df["Rainfall_mm_prev1"].std():
        alert_html += "<div class='alert-card'><h4>🌧️ Rainfall Alert</h4><span>Rainfall unusually high — breeding may surge.</span></div>"
    if humidity > 85:
        alert_html += "<div class='alert-card'><h4>💧 Humidity Notice</h4><span>High humidity may extend vector lifespan.</span></div>"
    if temp > 33:
        alert_html += "<div class='alert-card'><h4>🔥 Temperature Alert</h4><span>Extreme heat may affect vector survival.</span></div>"

    if alert_html:
        st.markdown(alert_html, unsafe_allow_html=True)
    else:
        st.info("✅ No major environmental anomalies detected.")

# -----------------------------------------------------------
## -----------------------------------------------------------
# 🗺️ MAP — District-Level Risk Intelligence Dashboard
# -----------------------------------------------------------
with tab4:
    st.markdown("### 🗺️ District-Level Risk Intelligence Dashboard")

    # District coordinates (Uganda)
    district_coords = {
        "Busia":  (0.4347, 34.2422),
        "Gulu":   (2.7724, 32.2881),
        "Arua":   (3.03, 30.91)
    }

    # --- Build summary data for all districts ---
    rows = []
    for d, csv_path in districts.items():
        df_d = pd.read_csv(csv_path, parse_dates=["Month"])
        Xd = df_d[features].tail(1)
        risk_d = float(rf.predict_proba(Xd)[:, 1] * 100)
        lat, lon = district_coords[d]

        # Compute simplified environment stats
        rain_last = df_d["Rainfall_mm_prev1"].iloc[-1]
        hum_last = df_d["Humidity_%_prev1"].iloc[-1]
        temp_last = df_d["Temperature_C_prev1"].iloc[-1]

        # Risk classification + action recommendations
        if risk_d > 80:
            alert = "🚨 High"
            action = "Initiate emergency response and vector control"
        elif risk_d > 60:
            alert = "⚠️ Moderate"
            action = "Intensify surveillance and community sensitization"
        else:
            alert = "✅ Normal"
            action = "Maintain routine surveillance"

        rows.append({
            "District": d, "Lat": lat, "Lon": lon, "Risk_%": risk_d,
            "Alert": alert, "Action": action,
            "Rainfall_mm": rain_last, "Humidity_%": hum_last, "Temperature_C": temp_last
        })

    map_df = pd.DataFrame(rows)

    # --- Build Interactive Map ---
    fig_map = px.scatter_mapbox(
        map_df, lat="Lat", lon="Lon",
        color="Risk_%", size="Risk_%",
        hover_name="District",
        hover_data={
            "Risk_%": ':.1f',
            "Alert": True,
            "Action": True,
            "Rainfall_mm": ':.1f',
            "Humidity_%": ':.1f',
            "Temperature_C": ':.1f',
            "Lat": False, "Lon": False
        },
        color_continuous_scale=[
            (0.0, "#00b050"), (0.4, "#00b050"),
            (0.6, "#ffd700"), (0.8, "#ff8c00"), (1.0, "#ff0000")
        ],
        zoom=6, height=420
    )
    fig_map.update_layout(
        mapbox_style="open-street-map",
        margin=dict(l=0, r=0, t=40, b=0),
        title="🗺️ Current Malaria Risk and Recommended Actions"
    )
    st.plotly_chart(fig_map, use_container_width=True)

    # --- Drill-down District Analytics ---
    st.markdown("### 🔍 District Drill-Down Analytics")
    st.info("Expand any district below to explore recent malaria and climate trends:")

    for d in map_df["District"]:
        with st.expander(f"📍 {d} — {map_df.loc[map_df['District']==d, 'Alert'].iloc[0]} Risk"):
            df_d = pd.read_csv(districts[d], parse_dates=["Month"])

            # Short-term malaria trend
            fig_trend = px.line(
                df_d.tail(6), x="Month", y="Busia_Malaria_Cases_per_100k",
                title=f"{d}: 6-Month Malaria Trend", markers=True,
                color_discrete_sequence=["#009688"]
            )
            fig_trend.update_layout(
                paper_bgcolor="#ffffff",
                plot_bgcolor="#f7f8fa",
                yaxis_title="Cases per 100k"
            )
            st.plotly_chart(fig_trend, use_container_width=True)

            # Climate overview for same period
            fig_env = px.line(
                df_d.tail(6), x="Month",
                y=["Rainfall_mm_prev1", "Humidity_%_prev1", "Temperature_C_prev1"],
                title=f"{d}: Climate Indicators (Past 6 Months)",
                markers=True,
                color_discrete_map={
                    "Rainfall_mm_prev1": "#0074D9",
                    "Humidity_%_prev1": "#2ECC40",
                    "Temperature_C_prev1": "#FF4136"
                }
            )
            fig_env.update_layout(
                paper_bgcolor="#ffffff",
                plot_bgcolor="#f7f8fa",
                yaxis_title="Value"
            )
            st.plotly_chart(fig_env, use_container_width=True)

            # Action guidance
            action = map_df.loc[map_df["District"]==d, "Action"].iloc[0]
            st.markdown(
                f"""
                <div style="background:rgba(255,255,255,0.85);
                            border-left:6px solid #009688;
                            padding:12px 18px;
                            border-radius:10px;
                            box-shadow:0 2px 8px rgba(0,0,0,0.08);">
                    <b>🧭 Recommended Action:</b> {action}
                </div>
                """, unsafe_allow_html=True
            )
# 🧩 SCENARIOS — What-if simulation
# -----------------------------------------------------------
with tab5:
    st.markdown("### 🧩 Scenario Simulator")
    st.markdown("Explore how climate changes affect malaria risk.")

    col1, col2, col3 = st.columns(3)
    with col1:
        rain_factor = st.slider("🌧️ Rainfall multiplier", 0.5, 1.5, 1.0, 0.05)
    with col2:
        hum_add = st.slider("💧 Humidity change (%)", -10, 10, 0, 1)
    with col3:
        temp_add = st.slider("🌡️ Temperature change (°C)", -3.0, 3.0, 0.0, 0.1)

    sim_rain = max(0.0, rainfall * rain_factor)
    sim_hum = max(20.0, min(100.0, humidity + hum_add))
    sim_temp = max(10.0, min(45.0, temp + temp_add))

    rain_n = (sim_rain - df["Rainfall_mm_prev1"].min()) / (df["Rainfall_mm_prev1"].max() - df["Rainfall_mm_prev1"].min() + 1e-9)
    temp_n = (sim_temp - df["Temperature_C_prev1"].min()) / (df["Temperature_C_prev1"].max() - df["Temperature_C_prev1"].min() + 1e-9)
    hum_n = (sim_hum - df["Humidity_%_prev1"].min()) / (df["Humidity_%_prev1"].max() - df["Humidity_%_prev1"].min() + 1e-9)
    vc_new = (rain_n * (temp_n**2) * (hum_n**3)) / (1 - hum_n + 1e-6)

    sim_input = pd.DataFrame({
        "Busia_Malaria_Cases_per_100k": [curr_cases],
        "Malaria_prev1": [prev_cases],
        "Rainfall_mm_prev1": [sim_rain],
        "Humidity_%_prev1": [sim_hum],
        "VC_Index": [vc_new]
    })
    sim_prob = float(rf.predict_proba(sim_input)[:, 1] * 100)
    color = risk_color(sim_prob)
    st.markdown(
        f"""
        <div style="background-color:white; border-radius:20px; padding:20px; text-align:center;
                    box-shadow:0 4px 12px rgba(0,0,0,0.1);">
            <h3 style="color:{color};">Predicted Malaria Risk</h3>
            <p style="font-size:38px; color:{color}; margin:8px 0;">{sim_prob:.1f}%</p>
            <small>Based on simulated environmental conditions</small>
        </div>
        """, unsafe_allow_html=True
    )