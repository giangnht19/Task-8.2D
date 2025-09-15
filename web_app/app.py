import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

# Set page config
st.set_page_config(
    page_title="Melbourne Housing Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load models and data
@st.cache_data
def load_models_and_data():
    """Load all models and preprocessing objects"""
    try:
        # Load models
        models = {
            'Linear Regression': joblib.load('models/linear_regression_model.pkl'),
            'Ridge Regression': joblib.load('models/ridge_regression_model.pkl'),
            'Random Forest': joblib.load('models/random_forest_model.pkl'),
            'XGBoost': joblib.load('models/xgboost_model.pkl'),
            'SVR': joblib.load('models/svr_model.pkl')
        }
        
        # Load preprocessing objects
        scaler = joblib.load('models/scaler.pkl')
        
        # Load feature info
        with open('data/feature_info.json', 'r') as f:
            feature_info = json.load(f)
            
        # Load model comparison
        model_comparison = pd.read_csv('models/model_comparison.csv')
        
        # Load best model info
        with open('models/best_model_info.json', 'r') as f:
            best_model_info = json.load(f)
            
        return models, scaler, feature_info, model_comparison, best_model_info
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, None, None, None

# Load everything
models, scaler, feature_info, model_comparison, best_model_info = load_models_and_data()

def create_feature_vector(inputs, feature_info):
    """Create feature vector from user inputs"""
    # Initialize feature vector with zeros
    feature_vector = pd.DataFrame(0, index=[0], columns=feature_info['all_features'])
    
    # Fill numerical features
    numerical_features = feature_info['numerical_features']
    for feature in numerical_features:
        if feature in inputs:
            feature_vector[feature] = inputs[feature]
    
    # Fill categorical features (one-hot encoded)
    # Suburb
    suburb_col = f"suburb_{inputs['suburb']}"
    if suburb_col in feature_vector.columns:
        feature_vector[suburb_col] = 1
    
    # Property type
    prop_type_col = f"property_type_{inputs['property_type']}"
    if prop_type_col in feature_vector.columns:
        feature_vector[prop_type_col] = 1
    
    # Property age category
    if 'property_age_category' in inputs:
        age_cat_col = f"property_age_category_{inputs['property_age_category']}"
        if age_cat_col in feature_vector.columns:
            feature_vector[age_cat_col] = 1
    
    return feature_vector

def predict_price(inputs, model_name):
    """Make price prediction using specified model"""
    try:
        # Create feature vector
        feature_vector = create_feature_vector(inputs, feature_info)
        
        # Scale numerical features
        numerical_features = feature_info['numerical_features']
        feature_vector[numerical_features] = scaler.transform(feature_vector[numerical_features])
        
        # Make prediction
        model = models[model_name]
        prediction = model.predict(feature_vector)[0]
        
        return max(0, prediction)  # Ensure non-negative price
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None

# Main app
def main():
    st.title("🏠 Melbourne Housing Price Predictor")
    st.markdown("### Predict property prices using machine learning models")
    
    if models is None:
        st.error("Could not load models. Please ensure all model files are available.")
        return
    
    # Sidebar for model information
    with st.sidebar:
        st.header("📊 Model Performance")
        if model_comparison is not None:
            st.dataframe(model_comparison.round(0))
        
        st.header("🏆 Best Model")
        if best_model_info is not None:
            st.write(f"**Model:** {best_model_info['best_model_name']}")
            st.write(f"**MAE:** ${best_model_info['best_model_mae']:,.0f}")
            st.write(f"**R²:** {best_model_info['best_model_r2']:.3f}")
    
    # Main prediction interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🔮 Price Prediction")
        
        # Create input form
        with st.form("prediction_form"):
            # Basic property details
            st.subheader("Property Details")
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                suburb = st.selectbox("Suburb", ["Toorak", "Carlton", "Brighton"])
                property_type = st.selectbox("Property Type", ["House", "Unit", "Apartment", "Townhouse"])
            
            with col_b:
                bedrooms = st.number_input("Bedrooms", min_value=1, max_value=6, value=3)
                bathrooms = st.number_input("Bathrooms", min_value=1, max_value=4, value=2)
            
            with col_c:
                parking = st.number_input("Parking Spaces", min_value=0, max_value=4, value=1)
                land_size = st.number_input("Land Size (sqm)", min_value=0, max_value=2000, value=400)
            
            # Additional features
            st.subheader("Additional Features")
            col_d, col_e, col_f = st.columns(3)
            
            with col_d:
                year_built = st.number_input("Year Built", min_value=1900, max_value=2024, value=1990)
                property_age = 2024 - year_built
                
            with col_e:
                distance_to_cbd = st.number_input("Distance to CBD (km)", min_value=0.0, max_value=50.0, value=10.0, step=0.5)
                schools_nearby = st.number_input("Schools Nearby", min_value=0, max_value=10, value=3)
            
            with col_f:
                public_transport_score = st.slider("Public Transport Score", min_value=1, max_value=10, value=7)
                has_pool = st.checkbox("Has Pool")
                has_garage = st.checkbox("Has Garage", value=True)
                has_garden = st.checkbox("Has Garden", value=True)
            
            # Model selection
            st.subheader("Model Selection")
            selected_models = st.multiselect(
                "Choose models for prediction",
                list(models.keys()),
                default=[best_model_info['best_model_name']] if best_model_info else ['Random Forest']
            )
            
            submit_button = st.form_submit_button("🔮 Predict Price", use_container_width=True)
        
        # Make predictions when form is submitted
        if submit_button and selected_models:
            # Prepare inputs
            inputs = {
                'suburb': suburb,
                'property_type': property_type,
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'parking': parking,
                'land_size': land_size,
                'distance_to_cbd': distance_to_cbd,
                'schools_nearby': schools_nearby,
                'public_transport_score': public_transport_score,
                'property_age': property_age,
                'year_built': year_built,
                'has_pool': int(has_pool),
                'has_garage': int(has_garage),
                'has_garden': int(has_garden),
                'total_rooms': bedrooms + bathrooms
            }
            
            # Make predictions with selected models
            predictions = {}
            for model_name in selected_models:
                prediction = predict_price(inputs, model_name)
                if prediction is not None:
                    predictions[model_name] = prediction
            
            if predictions:
                st.success("✅ Predictions completed!")
                
                # Display predictions
                st.subheader("💰 Price Predictions")
                
                # Create comparison chart
                if len(predictions) > 1:
                    pred_df = pd.DataFrame(list(predictions.items()), columns=['Model', 'Predicted Price'])
                    fig = px.bar(pred_df, x='Model', y='Predicted Price', 
                               title="Price Predictions by Model",
                               text='Predicted Price')
                    fig.update_traces(texttemplate='$%{text:,.0f}', textposition='outside')
                    fig.update_layout(yaxis_title="Predicted Price ($)")
                    st.plotly_chart(fig, use_container_width=True)
                
                # Display individual predictions
                for model_name, price in predictions.items():
                    st.metric(
                        label=f"{model_name} Prediction",
                        value=f"${price:,.0f}",
                        delta=f"${price - list(predictions.values())[0]:,.0f}" if len(predictions) > 1 else None
                    )
    
    with col2:
        st.header("📈 Market Insights")
        
        # Sample market data visualization
        st.subheader("Average Prices by Suburb")
        sample_prices = {
            'Toorak': 2500000,
            'Carlton': 1200000,
            'Brighton': 1800000
        }
        
        price_df = pd.DataFrame(list(sample_prices.items()), columns=['Suburb', 'Average Price'])
        fig_suburb = px.bar(price_df, x='Suburb', y='Average Price',
                           title="Average Property Prices",
                           text='Average Price')
        fig_suburb.update_traces(texttemplate='$%{text:,.0f}', textposition='outside')
        fig_suburb.update_layout(yaxis_title="Average Price ($)")
        st.plotly_chart(fig_suburb, use_container_width=True)
        
        # Feature importance (if available)
        if best_model_info and 'top_features' in best_model_info:
            st.subheader("🎯 Most Important Features")
            for i, feature in enumerate(best_model_info['top_features'][:5], 1):
                st.write(f"{i}. {feature.replace('_', ' ').title()}")
        
        # Property tips
        st.subheader("💡 Property Investment Tips")
        tips = [
            "Location proximity to CBD significantly affects price",
            "Number of bedrooms is a key price driver",
            "Public transport accessibility adds value",
            "Property age impacts pricing differently by suburb",
            "Land size is particularly important for houses"
        ]
        
        for tip in tips:
            st.write(f"• {tip}")

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center'>
            <p>🎓 Melbourne Housing Price Predictor | Built with Streamlit & Machine Learning</p>
            <p>⚠️ Predictions are for educational purposes only. Always consult real estate professionals for investment decisions.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()