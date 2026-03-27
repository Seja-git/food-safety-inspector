
# app.py - Food Safety Inspector Demo
import streamlit as st
import numpy as np
import joblib
import pandas as pd

# Page config
st.set_page_config(
    page_title="Food Safety Inspector",
    page_icon="🍽️",
    layout="wide"
)

# Title
st.title("🍽️ Food Safety Inspector")
st.markdown("### Predict restaurant health risk before inspection")

# Load model
@st.cache_resource
def load_model():
    try:
        model = joblib.load('../models/random_forest.pkl')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model()

# Sidebar - Input Form
st.sidebar.header("📋 Restaurant Details")

st.sidebar.markdown("Enter restaurant information to predict risk level:")

# Create input fields for all 6 features
st.sidebar.subheader("Location Information")

index = st.sidebar.number_input("Index ID", min_value=0, max_value=10000, value=100)

risk_level = st.sidebar.selectbox(
    "Risk Level",
    [1, 2, 3],
    help="1=Low Risk, 2=Medium Risk, 3=High Risk"
)

zip_code = st.sidebar.number_input("Zip Code", min_value=10000, max_value=99999, value=60601)

latitude = st.sidebar.number_input("Latitude", min_value=-90.0, max_value=90.0, value=41.8781, format="%.6f")

longitude = st.sidebar.number_input("Longitude", min_value=-180.0, max_value=180.0, value=-87.6298, format="%.6f")

ward = st.sidebar.number_input("Ward Number", min_value=1, max_value=50, value=42)

# Predict button
predict_btn = st.sidebar.button("🔍 Predict Risk", type="primary")

# Main area - 2 columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 About This Tool")
    st.markdown("""
    This AI model predicts whether a restaurant is **high risk** for food safety violations.
    
    **How it works:**
    - Uses machine learning trained on real inspection data
    - Analyzes location, risk level, and geographic factors
    - Predicts risk before official inspection
    """)
    
    st.subheader("📍 Features Used")
    st.markdown("""
    - Index ID
    - Risk Level (1=Low, 2=Medium, 3=High)
    - Zip Code
    - Latitude
    - Longitude
    - Ward Number
    """)

with col2:
    st.subheader("🎯 Model Performance")
    st.markdown("""
    | Metric | Score |
    |--------|-------|
    | Accuracy | **70.5%** |
    | Precision | **67.6%** |
    | Recall | **70.7%** |
    | F1 Score | **69.1%** |
    """)
    
    st.subheader("📈 Sample Data")
    st.markdown("""
    - Total restaurants: 1,000+
    - High risk: ~500
    - Low risk: ~500
    """)

# Prediction result
st.markdown("---")
st.subheader("🔮 Prediction Result")

if predict_btn:
    if model is not None:
        # Prepare input in correct order
        features = np.array([[index, risk_level, zip_code, latitude, longitude, ward]])
        
        # Show input values
        with st.expander("View Input Values"):
            st.write({
                "Index": index,
                "Risk Level": risk_level,
                "Zip Code": zip_code,
                "Latitude": latitude,
                "Longitude": longitude,
                "Ward": ward
            })
        
        # Predict
        prediction = model.predict(features)[0]
        proba = model.predict_proba(features)[0]
        
        # Display result
        result_col1, result_col2 = st.columns(2)
        
        with result_col1:
            if prediction == 1:
                st.error("🔴 **HIGH RISK RESTAURANT**")
                st.markdown("⚠️ Immediate inspection recommended")
            else:
                st.success("🟢 **LOW RISK RESTAURANT**")
                st.markdown("✅ Routine inspection only")
        
        with result_col2:
            risk_percent = proba[1] * 100
            safe_percent = proba[0] * 100
            st.metric("Risk Probability", f"{risk_percent:.1f}%")
        
        # Progress bar
        st.subheader("Risk Score")
        st.progress(risk_percent / 100)
        
        # Show both probabilities
        st.markdown("**Detailed Probabilities:**")
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Low Risk", f"{safe_percent:.1f}%")
        with col_b:
            st.metric("High Risk", f"{risk_percent:.1f}%")
        
        # Recommendation based on risk level
        st.markdown("---")
        st.subheader("📋 Recommendation")
        
        if prediction == 1:
            st.warning("""
            **Schedule Immediate Inspection**
            - High risk restaurants need priority inspection
            - Focus on food handling practices
            - Check temperature controls
            - Review employee hygiene
            """)
        else:
            st.info("""
            **Schedule Routine Inspection**
            - Low risk restaurants can follow standard schedule
            - Continue regular monitoring
            - Maintain current practices
            """)
        
    else:
        st.error("⚠️ Model not loaded. Please train models first.")

# Footer
st.markdown("---")
st.markdown("📅 *Powered by Random Forest Classifier | Trained on real inspection data*")
st.markdown("💡 *Tip: Adjust values to see how prediction changes*")