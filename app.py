import streamlit as st
import numpy as np
import joblib

# ============================================
# LOAD TRAINED MODEL AND SCALER
# ============================================

model = joblib.load("depression_model.pkl")
scaler = joblib.load("scaler.pkl")

# ============================================
# UI DESIGN
# ============================================

st.set_page_config(page_title="Depression Risk Analysis", layout="centered")

st.title("🎵 Depression Risk Analysis Using Music Features")
st.write("This system predicts depression risk using acoustic properties of music tracks.")

st.sidebar.header("About")
st.sidebar.info(
    "This model uses a Random Forest classifier trained on acoustic features "
    "to estimate depression risk based on proxy-based modeling."
)

st.subheader("Enter Music Features")

# ============================================
# INPUT FIELDS (8 FEATURES ONLY)
# ============================================

danceability = st.slider("Danceability", 0.0, 1.0, 0.5)
energy = st.slider("Energy", 0.0, 1.0, 0.5)
valence = st.slider("Valence (Positivity)", 0.0, 1.0, 0.5)
acousticness = st.slider("Acousticness", 0.0, 1.0, 0.5)
instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0)
speechiness = st.slider("Speechiness", 0.0, 1.0, 0.1)
tempo = st.number_input("Tempo", min_value=0.0, value=120.0)
loudness = st.slider("Loudness (Normalized 0–1)", 0.0, 1.0, 0.5)

# ============================================
# PREDICTION BUTTON
# ============================================

if st.button("🔍 Predict Depression Risk"):

    # Arrange features in SAME ORDER used in training
    features = np.array([[danceability, energy, valence,
                          acousticness, instrumentalness,
                          speechiness, tempo, loudness]])

    # Scale features
    features_scaled = scaler.transform(features)

    # Prediction
    prediction = model.predict(features_scaled)
    probability = model.predict_proba(features_scaled)

    # Display Result
    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error(f"⚠ High Depression Risk")
        st.write(f"Confidence: {probability[0][1]*100:.2f}%")
    else:
        st.success(f"✅ Low Depression Risk")
        st.write(f"Confidence: {probability[0][0]*100:.2f}%")

   
