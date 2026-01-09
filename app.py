import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# ------------------- PAGE CONFIG -------------------
st.set_page_config(page_title="Exploring the Cosmos", page_icon="🌌", layout="wide")
st.title("🌌 Exploring the Cosmos")
st.write("Machine Learning Space Analysis App – Asteroids, Exoplanets, and Galaxies")

# ------------------- EMBEDDED DATASETS -------------------

# Asteroid sample data
neo_data = pd.DataFrame({
    "absolute_magnitude": [22.1, 18.5, 20.3, 19.7, 21.0],
    "estimated_diameter_min": [0.1, 0.5, 0.3, 0.2, 0.25],
    "estimated_diameter_max": [0.3, 1.0, 0.7, 0.4, 0.5],
    "relative_velocity": [50000, 25000, 40000, 30000, 35000],
    "miss_distance": [900000, 1200000, 700000, 1500000, 1000000],
    "is_hazardous": [1, 0, 1, 0, 1]
})

# Exoplanet sample data
kepler_data = pd.DataFrame({
    "koi_period": [10, 20, 5, 15, 12],
    "koi_duration": [5, 10, 2, 7, 4],
    "koi_depth": [200, 500, 100, 300, 150],
    "koi_prad": [2.0, 3.5, 1.2, 2.8, 1.5],
    "koi_teq": [800, 900, 700, 850, 780],
    "koi_disposition": [1, 0, 1, 0, 1]
})

# Galaxy sample data
sdss_data = pd.DataFrame({
    "u": [18, 19, 17, 20, 18.5],
    "g": [17, 18, 16, 19, 17.5],
    "r": [16, 17, 15, 18, 16.5],
    "i": [15, 16, 14, 17, 15.5],
    "z": [14, 15, 13, 16, 14.5],
    "class": ["GALAXY", "QSO", "STAR", "GALAXY", "STAR"]
})

# ------------------- TRAIN MODELS -------------------

# Asteroid model
X_ast = neo_data[["absolute_magnitude", "estimated_diameter_min", "estimated_diameter_max", "relative_velocity", "miss_distance"]]
y_ast = neo_data["is_hazardous"]
scaler_ast = StandardScaler().fit(X_ast)
X_ast_scaled = scaler_ast.transform(X_ast)
ast_model = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_ast_scaled, y_ast)

# Exoplanet model
X_exo = kepler_data[["koi_period", "koi_duration", "koi_depth", "koi_prad", "koi_teq"]]
y_exo = kepler_data["koi_disposition"]
scaler_exo = StandardScaler().fit(X_exo)
X_exo_scaled = scaler_exo.transform(X_exo)
exo_model = LogisticRegression(max_iter=1000).fit(X_exo_scaled, y_exo)

# Galaxy model
X_gal = sdss_data[["u", "g", "r", "i", "z"]]
y_gal = sdss_data["class"]
scaler_gal = StandardScaler().fit(X_gal)
X_gal_scaled = scaler_gal.transform(X_gal)
gal_model = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_gal_scaled, y_gal)

# ------------------- SIDEBAR -------------------
module = st.sidebar.selectbox("Choose Module", ["Asteroid Hazard", "Exoplanet Prediction", "Galaxy Classification"])

# ------------------- ASTEROID MODULE -------------------
if module == "Asteroid Hazard":
    st.header("🪨 Asteroid Hazard Prediction")
    mag = st.number_input("Absolute Magnitude", value=20.0)
    diam_min = st.number_input("Diameter Min (km)", value=0.2)
    diam_max = st.number_input("Diameter Max (km)", value=0.4)
    velocity = st.number_input("Relative Velocity (km/h)", value=40000)
    miss = st.number_input("Miss Distance (km)", value=1000000)
    if st.button("Predict Hazard"):
        X_input = scaler_ast.transform([[mag, diam_min, diam_max, velocity, miss]])
        pred = ast_model.predict(X_input)
        st.success("🚨 Hazardous" if pred[0]==1 else "✅ Not Hazardous")
        st.subheader("Sample Dataset Classification Report")
        st.text(classification_report(y_ast, ast_model.predict(X_ast_scaled)))

# ------------------- EXOPLANET MODULE -------------------
elif module == "Exoplanet Prediction":
    st.header("🪐 Exoplanet Detection")
    period = st.number_input("Orbital Period", value=10)
    duration = st.number_input("Transit Duration", value=5)
    depth = st.number_input("Transit Depth", value=200)
    prad = st.number_input("Planet Radius", value=2.0)
    teq = st.number_input("Equilibrium Temperature", value=800)
    if st.button("Predict Exoplanet"):
        X_input = scaler_exo.transform([[period, duration, depth, prad, teq]])
        pred = exo_model.predict(X_input)
        st.success("✅ Confirmed Exoplanet" if pred[0]==1 else "❌ False Positive")
        st.subheader("Sample Dataset Classification Report")
        st.text(classification_report(y_exo, exo_model.predict(X_exo_scaled)))

# ------------------- GALAXY MODULE -------------------
else:
    st.header("🌌 Galaxy Classification")
    u = st.number_input("u magnitude", value=18)
    g = st.number_input("g magnitude", value=17)
    r = st.number_input("r magnitude", value=16)
    i = st.number_input("i magnitude", value=15)
    z = st.number_input("z magnitude", value=14)
    if st.button("Classify Galaxy"):
        X_input = scaler_gal.transform([[u, g, r, i, z]])
        pred = gal_model.predict(X_input)
        st.success(f"Predicted Class: {pred[0]}")
        st.subheader("Sample Dataset Classification Report")
        st.text(classification_report(y_gal, gal_model.predict(X_gal_scaled)))
