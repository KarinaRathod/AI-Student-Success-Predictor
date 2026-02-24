import os
import logging
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# --- CONFIGURATION & SETUP ---
# Configure basic logging for production monitoring
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Constants for file paths (makes it easier to update later)
MODEL_PATH = "model.pkl"
ENCODER_GENDER_PATH = "le_gender.pkl"
ENCODER_MAJOR_PATH = "le_major.pkl"
DATA_PATH = "student_data.csv"

# --- CORE FUNCTIONS ---
@st.cache_resource(show_spinner="Loading ML assets...")
def load_ml_assets() -> tuple:
    """Loads and caches the trained model and encoders safely."""
    try:
        model = joblib.load(MODEL_PATH)
        le_gender = joblib.load(ENCODER_GENDER_PATH)
        le_major = joblib.load(ENCODER_MAJOR_PATH)
        logging.info("ML assets loaded successfully.")
        return model, le_gender, le_major
    except FileNotFoundError as e:
        logging.error(f"Missing essential ML asset file: {e}")
        st.error("⚠️ System Error: Missing model files. Please contact the administrator.")
        st.stop()  # Halts execution cleanly

@st.cache_data(show_spinner=False)
def load_historical_data() -> pd.DataFrame:
    """Loads historical student data for baseline comparisons."""
    try:
        return pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        logging.warning("Historical data file not found. Skipping baseline load.")
        return pd.DataFrame()

# --- UI COMPONENTS ---
def render_sidebar(le_gender, le_major) -> pd.DataFrame:
    """Renders the sidebar inputs and returns a formatted DataFrame."""
    st.sidebar.header("📋 Student Profile")
    st.sidebar.markdown("Enter current metrics to generate a forecast.")

    gender = st.sidebar.selectbox("Gender", le_gender.classes_)
    major = st.sidebar.selectbox("Major", le_major.classes_)
    
    st.sidebar.divider()
    
    age = st.sidebar.slider("Age", 17, 30, 20)
    attendance = st.sidebar.slider("Attendance %", 50, 100, 80, help="Percentage of classes attended this semester.")
    study_hours = st.sidebar.slider("Study Hours/Day", 0.0, 15.0, 4.0, step=0.5)
    previous_gpa = st.sidebar.slider("Previous GPA", 0.0, 4.0, 3.0, step=0.1)
    
    st.sidebar.divider()
    
    sleep_hours = st.sidebar.slider("Sleep Hours/Night", 3.0, 12.0, 7.0, step=0.5)
    social_hours = st.sidebar.slider("Social Hours/Week", 0.0, 40.0, 10.0, step=1.0)

    # Feature definitions must perfectly match training data
    feature_names = [
        "Gender", "Age", "Major", "Attendance_Pct", 
        "Study_Hours_Per_Day", "Previous_GPA", 
        "Sleep_Hours", "Social_Hours_Week"
    ]

    input_data = pd.DataFrame([[
        le_gender.transform([gender])[0], age, le_major.transform([major])[0],
        attendance, study_hours, previous_gpa, sleep_hours, social_hours
    ]], columns=feature_names)

    return input_data, attendance, study_hours, previous_gpa

def render_results(prediction: float, attendance: int, study_hours: float, previous_gpa: float):
    """Renders the prediction metrics and actionable insights."""
    st.subheader("📊 Forecasted Performance")
    
    # Dynamic metric coloring based on threshold
    delta_color = "normal" if prediction >= 3.0 else "inverse"
    st.metric(label="Predicted Final CGPA", value=f"{prediction:.2f}", delta_color=delta_color)
    
    if prediction > 3.5:
        st.success("⭐ **Status:** High Performer - On track for excellence.")
    elif prediction > 3.0:
        st.info("📘 **Status:** Average Performer - Doing well, but room to optimize.")
    else:
        st.error("⚠️ **Status:** At Risk - Immediate intervention recommended.")

    st.markdown("### 💡 Actionable Insights")
    insights = []
    if attendance < 75: insights.append("📉 **Attendance Alert:** Pushing attendance above 75% significantly correlates with higher grades.")
    if study_hours < 3: insights.append("⏱️ **Study Volume:** Increasing daily study time by just 1 hour could shift the trajectory.")
    if previous_gpa < 2.5: insights.append("🎯 **Academic Focus:** Utilize campus tutoring for core subjects to build foundational knowledge.")
    
    if not insights:
        st.write("✅ Current habits align well with top-performing academic profiles. Keep it up!")
    else:
        for insight in insights:
            st.write(insight)

def render_feature_importance(model, feature_names):
    """Safely extracts and plots feature importance if supported by the model."""
    st.subheader("🔍 Key Driving Factors")
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feat_importances = pd.Series(importances, index=feature_names).sort_values(ascending=True)
        
        # Matplotlib production styling
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.spines[['top', 'right']].set_visible(False)
        feat_importances.plot(kind='barh', color='#4CAF50', ax=ax)
        plt.title("Impact on Final CGPA", fontsize=12, pad=10)
        plt.xlabel("Relative Importance")
        fig.tight_layout()
        
        st.pyplot(fig)
        plt.close(fig) # Prevent memory leaks in production
    else:
        st.info("Global importance chart is not natively supported by this specific algorithm.")

# --- MAIN APPLICATION ENTRY POINT ---
def main():
    st.set_page_config(page_title="Student Success AI", page_icon="🎓", layout="wide")
    
    # Load Data & Models
    model, le_gender, le_major = load_ml_assets()
    
    # Header area
    st.title("🎓 AI Student Success Predictor")
    st.markdown("An enterprise-grade forecasting tool to identify academic trajectories based on behavioral and demographic data.")
    st.divider()

    # Sidebar inputs
    input_df, attendance, study_hours, previous_gpa = render_sidebar(le_gender, le_major)

    # Main area actions
    if st.sidebar.button("Run Predictive Analysis", type="primary", use_container_width=True):
        with st.spinner("Analyzing profile..."):
            prediction = model.predict(input_df)[0]
        
        col1, col2 = st.columns([1, 1], gap="large")
        
        with col1:
            render_results(prediction, attendance, study_hours, previous_gpa)
            
        with col2:
            render_feature_importance(model, input_df.columns)
    else:
        # Default empty state
        st.info("👈 Adjust the student profile in the sidebar and click **Run Predictive Analysis** to generate a forecast.")

if __name__ == "__main__":
    main()