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
@st.cache_resource
def load_models_and_data():
    """Load all models and preprocessing objects"""
    try:
        # Load models
        models = {
            'Linear Regression': joblib.load('models/linear_regression_model.pkl'),
            'Ridge Regression': joblib.load('models/ridge_regression_model.pkl'),
            'Random Forest': joblib.load('models/random_forest_model.pkl'),
            'XGBoost': joblib.load('models/xgboost_model.pkl')
        }
        
        # Load preprocessing objects
        imputer = joblib.load('models/imputer.pkl')
        
        # Load feature info
        with open('data/feature_info.json', 'r') as f:
            feature_info = json.load(f)
            
        # Load model comparison
        model_comparison = pd.read_csv('models/model_comparison.csv')
        
        # Load best model info
        with open('models/best_model_info.json', 'r') as f:
            best_model_info = json.load(f)
            
        return models, imputer, feature_info, model_comparison, best_model_info
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, None, None, None

# Load everything
models, imputer, feature_info, model_comparison, best_model_info = load_models_and_data()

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
    age = inputs.get('property_age', 0)
    if age <= 10:
        age_cat = 'New'
    elif age <= 25:
        age_cat = 'Modern'
    elif age <= 50:
        age_cat = 'Established'
    else:
        age_cat = 'Old'
    
    age_cat_col = f"property_age_category_{age_cat}"
    if age_cat_col in feature_vector.columns:
        feature_vector[age_cat_col] = 1
    
    return feature_vector

def predict_price(inputs, model_name):
    """Make price prediction using specified model"""
    try:
        # Debug: Show inputs being used
        st.write("🔍 **Debug Info:**")
        st.write(f"Suburb: {inputs['suburb']}, Type: {inputs['property_type']}")
        st.write(f"Bedrooms: {inputs['bedrooms']}, Bathrooms: {inputs['bathrooms']}")
        st.write(f"Year Built: {inputs['year_built']}, Age: {inputs['property_age']}")
        
        # Create feature vector
        feature_vector = create_feature_vector(inputs, feature_info)
        
        # Debug: Show some key features
        st.write(f"Land size: {feature_vector['land_size'].iloc[0]}")
        st.write(f"Distance to CBD: {feature_vector['distance_to_cbd'].iloc[0]}")
        
        # Handle missing values with imputer
        feature_vector_imputed = pd.DataFrame(
            imputer.transform(feature_vector), 
            columns=feature_vector.columns
        )
        
        # Make prediction
        model = models[model_name]
        prediction = model.predict(feature_vector_imputed)[0]
        
        return max(0, prediction)  # Ensure non-negative price
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        st.write(f"Error details: {e}")
        return None

# Main app
def main():
    st.title("🏠 Melbourne Housing Price Predictor")
    st.markdown("### Predict property prices using machine learning models trained on 180+ Melbourne properties")
    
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
                bedrooms = st.number_input("Bedrooms", min_value=1, max_value=6, value=3, key="bedrooms")
                bathrooms = st.number_input("Bathrooms", min_value=1, max_value=4, value=2, key="bathrooms")
            
            with col_c:
                parking = st.number_input("Parking Spaces", min_value=0, max_value=4, value=1, key="parking")
                land_size = st.number_input("Land Size (sqm)", min_value=0, max_value=2000, value=400, key="land_size")
                if property_type in ['Unit', 'Apartment'] and land_size == 400:
                    land_size = 0  # Default for units/apartments
            
            # Additional features
            st.subheader("Additional Features")
            col_d, col_e, col_f = st.columns(3)
            
            with col_d:
                year_built = st.number_input("Year Built", min_value=1900, max_value=2024, value=1990)
                property_age = 2024 - year_built
                
            with col_e:
                # Set default distance based on suburb
                default_distances = {'Toorak': 6.0, 'Carlton': 3.0, 'Brighton': 11.0}
                default_distance = default_distances.get(suburb, 10.0)
                distance_to_cbd = st.number_input("Distance to CBD (km)", min_value=0.0, max_value=50.0, value=default_distance, step=0.5)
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
                default=[best_model_info['best_model_name']] if best_model_info else ['Linear Regression']
            )
            
            submit_button = st.form_submit_button("🔮 Predict Price", use_container_width=True)
        
        # Display current time to show form is responsive
        st.caption(f"Last updated: {datetime.now().strftime('%H:%M:%S')}")
        
        # Make predictions when form is submitted
        if submit_button and selected_models:
            st.balloons()  # Visual feedback that form was submitted
            
            # Store form values in session state for debugging
            st.session_state.last_prediction = {
                'suburb': suburb,
                'property_type': property_type, 
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'year_built': year_built,
                'timestamp': datetime.now().strftime('%H:%M:%S')
            }
            # Prepare inputs
            inputs = {
                'suburb': suburb,
                'property_type': property_type,
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'parking': parking,
                'land_size': land_size if land_size > 0 else np.nan,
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
                
                # Show property summary
                st.subheader("📋 Property Summary")
                st.write(f"**{property_type}** in **{suburb}** with **{bedrooms}** bedrooms, **{bathrooms}** bathrooms")
                st.write(f"Built in **{year_built}** ({property_age} years old)")
                if land_size > 0:
                    st.write(f"Land size: **{land_size:,.0f} sqm**")
                st.write(f"Distance to CBD: **{distance_to_cbd} km**")
                
                # Debug information
                with st.expander("🔍 Debug Info"):
                    if 'last_prediction' in st.session_state:
                        st.write("Last prediction inputs:")
                        st.json(st.session_state.last_prediction)
                    st.write("Current form state:")
                    st.write(f"Suburb: {suburb}, Type: {property_type}, Bedrooms: {bedrooms}")
            else:
                st.warning("Please select at least one model to make predictions.")
    
    with col2:
        st.header("📈 Market Insights")
        
        # Sample market data visualization
        st.subheader("Average Prices by Suburb")
        sample_prices = {
            'Toorak': 3336511,
            'Carlton': 1996390,
            'Brighton': 2788456
        }
        
        price_df = pd.DataFrame(list(sample_prices.items()), columns=['Suburb', 'Average Price'])
        fig_suburb = px.bar(price_df, x='Suburb', y='Average Price',
                           title="Average Property Prices (from dataset)",
                           text='Average Price')
        fig_suburb.update_traces(texttemplate='$%{text:,.0f}', textposition='outside')
        fig_suburb.update_layout(yaxis_title="Average Price ($)")
        st.plotly_chart(fig_suburb, use_container_width=True)
        
        # Feature importance (if available)
        st.subheader("🎯 Most Important Features")
        important_features = [
            "Property Type (House vs Unit/Apartment)",
            "Suburb (Toorak > Brighton > Carlton)",
            "Distance to CBD",
            "Land Size",
            "Year Built",
            "Property Age",
            "Number of Bedrooms",
            "Schools Nearby"
        ]
        
        for i, feature in enumerate(important_features[:5], 1):
            st.write(f"{i}. {feature}")
        
        # Property tips
        st.subheader("💡 Key Price Drivers")
        tips = [
            "🏘️ Houses command premium over units/apartments",
            "📍 Toorak properties average 67% more than Carlton",
            "🚇 CBD proximity significantly affects value",
            "📏 Land size is crucial for houses",
            "🏗️ Newer properties generally cost more",
            "🎓 School proximity adds value",
            "🚗 Parking spaces increase property value"
        ]
        
        for tip in tips:
            st.write(f"• {tip}")

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center'>
            <p>🎓 Melbourne Housing Price Predictor | Machine Learning Project</p>
            <p>📊 Trained on 180 properties across Toorak, Carlton & Brighton</p>
            <p>⚠️ Predictions are for educational purposes only.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()