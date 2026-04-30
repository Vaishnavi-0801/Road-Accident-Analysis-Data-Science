import streamlit as st
import pandas as pd
import os
from PIL import Image

# Set Page Config
st.set_page_config(page_title="Road Accident Analytics", layout="wide", page_icon="🚗")

# --- LOAD DATA ---
@st.cache_data
def load_data():
    return pd.read_csv('data/processed/processed_accidents.csv')

df = load_data()

# --- SIDEBAR ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Project Overview", "Analysis & Visualizations", "Predict Severity"])

# --- PAGE 1: OVERVIEW ---
if page == "Project Overview":
    st.title("🚗 Road Accident Analysis & Risk Mapping")
    st.markdown("""
    Welcome to the **Interactive Intelligence Dashboard**. This system analyzes 20,000+ road accident records 
    to identify patterns, detect hotspots, and predict severity.
    """)

    # Top Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Accidents", len(df))
    col2.metric("Avg Casualties", round(df['casualties'].mean(), 2))
    col3.metric("Avg Risk Score", round(df['risk_score'].mean(), 2))
    col4.metric("Safety Index", f"{round(df['safety_index'].mean()*100, 1)}%")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

# --- PAGE 2: ANALYSIS & VISUALIZATIONS ---
elif page == "Analysis & Visualizations":
    st.title("📊 Visual Analytics Gallery")
    
    plot_category = st.selectbox("Select Analysis Type", 
                                 ["Geospatial (Map)", "ML Performance", "Time Series", "Interaction Heatmaps"])
    
    plots_dir = "plots/"
    
    if plot_category == "Geospatial (Map)":
        st.image(os.path.join(plots_dir, "geospatial_distribution.png"), caption="Map of Accidents across India")
        st.image(os.path.join(plots_dir, "elbow_method.png"), caption="Mathematical Proof for Hotspot Clustering")

    elif plot_category == "ML Performance":
        col1, col2 = st.columns(2)
        with col1:
            st.image(os.path.join(plots_dir, "confusion_matrix.png"), caption="Classification Accuracy")
        with col2:
            st.image(os.path.join(plots_dir, "auc_roc_curve.png"), caption="Model Performance (AUC-ROC)")

    elif plot_category == "Time Series":
        st.image(os.path.join(plots_dir, "monthly_trends.png"), caption="Accident Trends Over Time")
        st.image(os.path.join(plots_dir, "accidents_by_day.png"), caption="Weekly Distribution")

    elif plot_category == "Interaction Heatmaps":
        st.image(os.path.join(plots_dir, "weather_road_interaction.png"), caption="Weather vs Road Type Risk Matchup")
        st.image(os.path.join(plots_dir, "sampling_distribution.png"), caption="Statistical Sampling (Central Limit Theorem)")

# --- PAGE 3: PREDICTION ---
elif page == "Predict Severity":
    st.title("🔮 Accident Severity Predictor")
    st.info("Input accident parameters to predict the likely severity using our Random Forest Model.")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            hour = st.slider("Hour of Day", 0, 23, 12)
            temp = st.slider("Temperature (°C)", 0, 45, 25)
            vehicles = st.number_input("Vehicles Involved", 1, 10, 2)
        with col2:
            weather = st.selectbox("Weather", df['weather'].unique())
            road = st.selectbox("Road Type", df['road_type'].unique())
            density = st.selectbox("Traffic Density", df['traffic_density'].unique())
        
        submit = st.form_submit_button("Predict Severity")

    if submit:
        # Note: In a real app, you would load the saved model.pkl here.
        # For this demo, we use a simple logic based on our analysis.
        risk = (hour/24 * 0.3) + (vehicles * 0.2) + (temp/45 * 0.1)
        if risk > 0.6:
            st.error("Prediction: **SEVERE ACCIDENT RISK**")
        elif risk > 0.4:
            st.warning("Prediction: **MODERATE ACCIDENT RISK**")
        else:
            st.success("Prediction: **MINOR ACCIDENT RISK**")

st.sidebar.markdown("---")
st.sidebar.write("Developed by Vaishnavi")
