import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime

# Page config
st.set_page_config(page_title="Melbourne Housing Price Predictor", page_icon="🏠")

# Clear cache button at the top
if st.button("🔄 Clear Cache & Refresh"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.rerun()

st.title("🏠 Melbourne Housing Price Predictor - Debug Version")

# Load models without caching to test
@st.cache_resource
def load_models():
    try:
        models = {
            'Linear Regression': joblib.load('models/linear_regression_model.pkl'),
            'Random Forest': joblib.load('models/random_forest_model.pkl'),
        }
        imputer = joblib.load('models/imputer.pkl')
        
        with open('data/feature_info.json', 'r') as f:
            feature_info = json.load(f)
            
        return models, imputer, feature_info
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

models, imputer, feature_info = load_models()

if models is None:
    st.error("Failed to load models. Please check if model files exist.")
    st.stop()

# Simple form without caching
st.header("Property Details")

col1, col2, col3 = st.columns(3)

with col1:
    suburb = st.selectbox("Suburb", ["Toorak", "Carlton", "Brighton"], key="suburb_select")
    property_type = st.selectbox("Property Type", ["House", "Unit", "Apartment", "Townhouse"], key="type_select")

with col2:
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=6, value=3, key="bed_input")
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=4, value=2, key="bath_input")

with col3:
    year_built = st.number_input("Year Built", min_value=1900, max_value=2024, value=1990, key="year_input")
    land_size = st.number_input("Land Size (sqm)", min_value=0, max_value=2000, value=400, key="land_input")

# Additional simple inputs
parking = st.slider("Parking Spaces", 0, 4, 1, key="parking_slider")
distance_to_cbd = st.slider("Distance to CBD (km)", 0.0, 50.0, 10.0, key="distance_slider")

# Calculate property age
property_age = 2024 - year_built

# Show current inputs for debugging
st.subheader("🔍 Current Inputs (Live Update)")
st.write(f"**Suburb:** {suburb}")
st.write(f"**Property Type:** {property_type}")
st.write(f"**Bedrooms:** {bedrooms}")
st.write(f"**Bathrooms:** {bathrooms}")
st.write(f"**Year Built:** {year_built} (Age: {property_age} years)")
st.write(f"**Land Size:** {land_size} sqm")
st.write(f"**Parking:** {parking}")
st.write(f"**Distance to CBD:** {distance_to_cbd} km")

# Simple prediction function
def simple_predict(inputs, model_name):
    try:
        # Create basic feature vector
        feature_vector = pd.DataFrame(0, index=[0], columns=feature_info['all_features'])
        
        # Fill numerical features
        feature_vector['bedrooms'] = inputs['bedrooms']
        feature_vector['bathrooms'] = inputs['bathrooms']
        feature_vector['parking'] = inputs['parking']
        feature_vector['land_size'] = inputs['land_size'] if inputs['land_size'] > 0 else np.nan
        feature_vector['distance_to_cbd'] = inputs['distance_to_cbd']
        feature_vector['year_built'] = inputs['year_built']
        feature_vector['property_age'] = inputs['property_age']
        feature_vector['schools_nearby'] = 3  # Default
        feature_vector['public_transport_score'] = 7  # Default
        feature_vector['total_rooms'] = inputs['bedrooms'] + inputs['bathrooms']
        
        # One-hot encode suburb
        suburb_col = f"suburb_{inputs['suburb']}"
        if suburb_col in feature_vector.columns:
            feature_vector[suburb_col] = 1
            
        # One-hot encode property type
        type_col = f"property_type_{inputs['property_type']}"
        if type_col in feature_vector.columns:
            feature_vector[type_col] = 1
        
        # Handle missing values
        feature_vector_imputed = pd.DataFrame(
            imputer.transform(feature_vector), 
            columns=feature_vector.columns
        )
        
        # Make prediction
        model = models[model_name]
        prediction = model.predict(feature_vector_imputed)[0]
        
        return max(0, prediction)
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None

# Predict button
if st.button("🔮 Predict Price", type="primary"):
    st.write("### 💰 Predictions")
    
    inputs = {
        'suburb': suburb,
        'property_type': property_type,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'parking': parking,
        'land_size': land_size,
        'distance_to_cbd': distance_to_cbd,
        'year_built': year_built,
        'property_age': property_age
    }
    
    # Show timestamp to verify button click
    st.write(f"**Prediction made at:** {datetime.now().strftime('%H:%M:%S')}")
    
    for model_name in ['Linear Regression', 'Random Forest']:
        prediction = simple_predict(inputs, model_name)
        if prediction:
            st.metric(f"{model_name}", f"${prediction:,.0f}")
            
# Auto-update section (updates as you change inputs)
st.write("---")
st.subheader("🚀 Auto Prediction (Live)")
st.write("This updates automatically as you change the inputs above:")

# This will update automatically when inputs change
inputs_auto = {
    'suburb': suburb,
    'property_type': property_type,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'parking': parking,
    'land_size': land_size,
    'distance_to_cbd': distance_to_cbd,
    'year_built': year_built,
    'property_age': property_age
}

# Show live prediction for Linear Regression
try:
    live_prediction = simple_predict(inputs_auto, 'Linear Regression')
    if live_prediction:
        st.metric("Live Linear Regression Prediction", f"${live_prediction:,.0f}")
        
        # Show a hash of inputs to verify they're changing
        import hashlib
        input_hash = hashlib.md5(str(inputs_auto).encode()).hexdigest()[:8]
        st.caption(f"Input hash: {input_hash} (changes when inputs change)")
except Exception as e:
    st.error(f"Live prediction error: {e}")

st.write("---")
st.caption("If the live prediction changes when you modify inputs, the app is working correctly!")