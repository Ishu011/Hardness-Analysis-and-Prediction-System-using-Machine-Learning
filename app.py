# -----------------------------------------------------------
#  PROFESSIONAL STEEL HARDNESS PREDICTION DASHBOARD
#  Author: Your Name
# -----------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Page settings
st.set_page_config(
    page_title="Steel Hardness Prediction Dashboard",
    page_icon="🔧",
    layout="wide"
)

# Load model + scaler
rf = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")

# Custom CSS
st.markdown("""
<style>
    .main { background-color: #f5f5f5; }
    .sidebar .sidebar-content { background-color: #2e3b4e; color: white; }
    .sidebar .sidebar-content h2, .sidebar .sidebar-content label { color: white; }
</style>
""", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.title("🔧 Navigation")
page = st.sidebar.radio("Go to:", 
        ["🏠 Home", "📊 Dataset Exploration", "🤖 Predict Hardness", 
         "🔥 Temperature Optimizer", "📈 Model Performance"])

# -------------------------------------------------------------------
# PAGE 1: HOME
# -------------------------------------------------------------------
if page == "🏠 Home":
    st.title("🔧 Steel Hardness Prediction Dashboard")
    st.write("""
    This professional dashboard predicts **Final Hardness (HRC)** after tempering based on:
    - Alloy composition  
    - Tempering temperature  
    - Tempering time  
    - Initial hardness  
    - Carbon Equivalent  

    **Powered by Machine Learning (Random Forest + XGBoost)**  
    """)

    st.image("https://i.imgur.com/IXs7aAf.png", width=700)

    st.subheader("✨ Features of Dashboard")
    st.markdown("""
    - Interactive hardness prediction  
    - Temperature optimization tool  
    - Heatmaps, Scatter plots, Correlation charts  
    - Full dataset exploration  
    - Streamlit professional UI  
    """)


# -------------------------------------------------------------------
# PAGE 2: DATA EXPLORATION
# -------------------------------------------------------------------
if page == "📊 Dataset Exploration":

    st.title("📊 Dataset Exploration")

    df = pd.read_csv("Tempering_data.csv")
    df.replace("?", np.nan, inplace=True)

    st.write("### Dataset Sample")
    st.dataframe(df.head())

    st.write("### Statistical Summary")
    st.dataframe(df.describe())

    numeric_df = df.select_dtypes(include=np.number)

    st.write("### 🔥 Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    st.write("### Scatter: Temperature vs Hardness")
    fig2, ax2 = plt.subplots()
    sns.scatterplot(x=df["Tempering temperature (ºC)"], 
                    y=df["Final hardness (HRC) - post tempering"], ax=ax2)
    st.pyplot(fig2)

    st.write("### Histogram: Final Hardness Distribution")
    fig3, ax3 = plt.subplots()
    sns.histplot(df["Final hardness (HRC) - post tempering"], kde=True, ax=ax3)
    st.pyplot(fig3)


# -------------------------------------------------------------------
# PAGE 3: PREDICT HARDNESS
# -------------------------------------------------------------------
if page == "🤖 Predict Hardness":

    st.title("🤖 Predict Final Hardness (HRC)")

    st.write("Enter alloy composition & heat treatment inputs:")

    col1, col2, col3 = st.columns(3)

    with col1:
        C = st.number_input("C (%wt)", 0.1, 1.2, 0.45)
        Mn = st.number_input("Mn (%wt)", 0.1, 1.2, 0.9)
        Si = st.number_input("Si (%wt)", 0.01, 1.0, 0.25)

    with col2:
        Cr = st.number_input("Cr (%wt)", 0.0, 2.0, 0.0)
        Ni = st.number_input("Ni (%wt)", 0.0, 2.0, 0.0)
        Mo = st.number_input("Mo (%wt)", 0.0, 1.0, 0.0)

    with col3:
        Temp = st.slider("Temperature (°C)", 100, 700, 400)
        Time = st.slider("Time (min)", 1, 1500, 30)
        HRC_init = st.slider("Initial Hardness", 40, 70, 60)

    if st.button("🔮 Predict Hardness"):
        CE = C + Mn/6 + (Cr+Mo)/5 + (Ni)/15
        row = np.array([[C, Mn, Si, Cr, Ni, Mo, Temp, Time, HRC_init, CE]])
        pred = rf.predict(row)[0]

        st.success(f"🎯 **Predicted Final Hardness: {pred:.2f} HRC**")


# -------------------------------------------------------------------
# PAGE 4: TEMPERATURE OPTIMIZER
# -------------------------------------------------------------------
if page == "🔥 Temperature Optimizer":

    st.title("🔥 Optimal Tempering Temperature Finder")

    C = st.number_input("C (%wt)", 0.1, 1.2, 0.45)
    Mn = st.number_input("Mn (%wt)", 0.1, 1.2, 0.9)
    Si = st.number_input("Si (%wt)", 0.01, 1.0, 0.25)

    desired = st.slider("Desired Hardness (HRC)", 10, 70, 45)

    def predict_temp_curve():
        temps = np.arange(150, 650, 5)
        preds = []

        for T in temps:
            CE = C + Mn/6
            row = np.array([[C, Mn, Si, 0, 0, 0, T, 60, 60, CE]])
            p = rf.predict(row)[0]
            preds.append(p)

        return temps, preds

    if st.button("Optimize Temperature"):
        temps, preds = predict_temp_curve()

        idx = np.argmin(np.abs(np.array(preds)-desired))
        bestT = temps[idx]

        st.success(f"🔥 Optimal Temperature: **{bestT}°C**")

        fig, ax = plt.subplots()
        ax.plot(temps, preds, label="Predicted Hardness Curve")
        ax.axhline(desired, color='red', linestyle='--', label="Target Hardness")
        ax.axvline(bestT, color='green', linestyle='--', label="Optimal Temp")
        ax.set_xlabel("Temperature (°C)")
        ax.set_ylabel("Predicted Hardness (HRC)")
        ax.legend()
        st.pyplot(fig)


# -------------------------------------------------------------------
# PAGE 5: MODEL PERFORMANCE
# -------------------------------------------------------------------
if page == "📈 Model Performance":
    st.title("📈 Model Performance Overview")

    results = pd.read_csv("results_table.csv") if "results_table.csv" else None
    
    st.write("### Performance Metrics (from training)")
    if results is not None:
        st.dataframe(results)
    else:
        st.info("Upload results_table.csv to view metrics.")

    st.write("### Feature Importance (Random Forest)")
    importances = rf.feature_importances_
    feature_names = ["C","Mn","Si","Cr","Ni","Mo","Temp","Time","InitHRC","CE"]

    fig, ax = plt.subplots(figsize=(8,5))
    sns.barplot(x=importances, y=feature_names, ax=ax)
    st.pyplot(fig)
