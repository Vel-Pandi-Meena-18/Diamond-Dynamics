import os
import streamlit as st
import pandas as pd
import joblib

# -----------------------------------
# Page Configuration
# -----------------------------------
st.set_page_config(
    page_title="Diamond Dynamics App",
    page_icon="💎",
    layout="wide"
)

# -----------------------------------
# Load Saved Models and Scalers
# -----------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

price_model = joblib.load(os.path.join(BASE_DIR, "diamond_price_model .pkl"))
cluster_model = joblib.load(os.path.join(BASE_DIR, "diamond_cluster_model .pkl"))
price_scaler = joblib.load(os.path.join(BASE_DIR, "scaler .pkl"))
cluster_scaler = joblib.load(os.path.join(BASE_DIR, "cluster_scaler .pkl"))

# -----------------------------------
# Cluster Name Mapping
# -----------------------------------
cluster_names = {
    0: "Premium Heavy Diamonds",
    1: "Affordable Small Diamonds",
    2: "Mid-range Balanced Diamonds"
}

# -----------------------------------
# Title and Intro
# -----------------------------------
st.title("💎 Diamond Dynamics: Price Prediction and Market Segmentation")
st.markdown("""
This app helps:
- predict **diamond price in INR**
- identify the **market segment** of a diamond
""")

st.info("""
Enter the diamond details below.

**Inputs required**
- Numeric: carat, x, y, z
- Select box: cut, color, clarity
""")

# -----------------------------------
# Input Section
# -----------------------------------
st.subheader("📥 Enter Diamond Attributes")

col1, col2 = st.columns(2)

with col1:
    carat = st.number_input(
        "Carat",
        min_value=0.1,
        max_value=10.0,
        value=0.50,
        step=0.01
    )

    x = st.number_input(
        "Length (x)",
        min_value=0.1,
        max_value=20.0,
        value=5.00,
        step=0.01
    )

    y = st.number_input(
        "Width (y)",
        min_value=0.1,
        max_value=20.0,
        value=5.00,
        step=0.01
    )

    z = st.number_input(
        "Depth (z)",
        min_value=0.1,
        max_value=20.0,
        value=3.00,
        step=0.01
    )

with col2:
    cut = st.selectbox(
        "Cut",
        ["Fair", "Good", "Very Good", "Premium", "Ideal"]
    )

    color = st.selectbox(
        "Color",
        ["J", "I", "H", "G", "F", "E", "D"]
    )

    clarity = st.selectbox(
        "Clarity",
        ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
    )

# -----------------------------------
# Encoding Maps
# -----------------------------------
cut_map = {
    "Fair": 0,
    "Good": 1,
    "Very Good": 2,
    "Premium": 3,
    "Ideal": 4
}

color_map = {
    "J": 0,
    "I": 1,
    "H": 2,
    "G": 3,
    "F": 4,
    "E": 5,
    "D": 6
}

clarity_map = {
    "I1": 0,
    "SI2": 1,
    "SI1": 2,
    "VS2": 3,
    "VS1": 4,
    "VVS2": 5,
    "VVS1": 6,
    "IF": 7
}

cut_encoded = cut_map[cut]
color_encoded = color_map[color]
clarity_encoded = clarity_map[clarity]

# -----------------------------------
# Derived Features
# -----------------------------------
volume = x * y * z
dimension_ratio = (x + y) / (2 * z)

if carat < 0.5:
    carat_category = 0
    carat_category_label = "Light"
elif carat <= 1.5:
    carat_category = 1
    carat_category_label = "Medium"
else:
    carat_category = 2
    carat_category_label = "Heavy"

# -----------------------------------
# Prepare Price Prediction Input
# Final regression features:
# carat, volume, y
# -----------------------------------
price_input = pd.DataFrame([{
    "carat": carat,
    "volume": volume,
    "y": y
}])

# -----------------------------------
# Buttons
# -----------------------------------
btn1, btn2 = st.columns(2)

with btn1:
    predict_price = st.button("💰 Predict Price", use_container_width=True)

with btn2:
    predict_cluster = st.button("📊 Predict Cluster", use_container_width=True)

# -----------------------------------
# Prediction Logic
# -----------------------------------
predicted_price_inr = None

if predict_price or predict_cluster:
    price_input_scaled = price_scaler.transform(price_input)
    predicted_price_inr = float(price_model.predict(price_input_scaled)[0])

# -----------------------------------
# Price Prediction Output
# -----------------------------------
if predict_price and predicted_price_inr is not None:
    st.success(f"Predicted Diamond Price in INR: ₹ {predicted_price_inr:,.2f}")

# -----------------------------------
# Cluster Prediction Output
# Clustering features:
# carat, price_inr, volume
# -----------------------------------
if predict_cluster and predicted_price_inr is not None:
    cluster_input = pd.DataFrame([{
        "carat": carat,
        "price_inr": predicted_price_inr,
        "volume": volume
    }])

    cluster_input_scaled = cluster_scaler.transform(cluster_input)
    predicted_cluster = int(cluster_model.predict(cluster_input_scaled)[0])
    predicted_cluster_name = cluster_names.get(predicted_cluster, "Unknown Segment")

    st.success(f"Predicted Price in INR (used for clustering): ₹ {predicted_price_inr:,.2f}")
    st.success(f"Predicted Cluster Number: {predicted_cluster}")
    st.info(f"Predicted Market Segment: **{predicted_cluster_name}**")

# -----------------------------------
# Derived Values Section
# -----------------------------------
st.markdown("---")
st.subheader("📌 Derived Values")

derived_df = pd.DataFrame([{
    "Volume": round(volume, 4),
    "Dimension Ratio": round(dimension_ratio, 4),
    "Carat Category": carat_category_label,
    "Cut Encoded": cut_encoded,
    "Color Encoded": color_encoded,
    "Clarity Encoded": clarity_encoded
}])

st.dataframe(derived_df, use_container_width=True)

# -----------------------------------
# Footer
# -----------------------------------
st.markdown("---")
st.caption("Built with Streamlit for Diamond Dynamics Project")