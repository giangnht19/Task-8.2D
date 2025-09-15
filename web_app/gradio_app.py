import gradio as gr
import pandas as pd
import numpy as np
import joblib
import json
import os

# Load models and preprocessing objects
def load_models():
    """Load all models and preprocessing objects"""
    try:
        models = {
            'Linear Regression': joblib.load('models/linear_regression_model.pkl'),
            'Ridge Regression': joblib.load('models/ridge_regression_model.pkl'),
            'Random Forest': joblib.load('models/random_forest_model.pkl'),
            'XGBoost': joblib.load('models/xgboost_model.pkl'),
            'SVR': joblib.load('models/svr_model.pkl')
        }
        
        scaler = joblib.load('models/scaler.pkl')
        
        with open('data/feature_info.json', 'r') as f:
            feature_info = json.load(f)
            
        with open('models/best_model_info.json', 'r') as f:
            best_model_info = json.load(f)
            
        return models, scaler, feature_info, best_model_info
    except Exception as e:
        print(f"Error loading models: {str(e)}")
        return None, None, None, None

models, scaler, feature_info, best_model_info = load_models()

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
    suburb_col = f"suburb_{inputs['suburb']}"
    if suburb_col in feature_vector.columns:
        feature_vector[suburb_col] = 1
    
    prop_type_col = f"property_type_{inputs['property_type']}"
    if prop_type_col in feature_vector.columns:
        feature_vector[prop_type_col] = 1
    
    return feature_vector

def predict_house_price(suburb, property_type, bedrooms, bathrooms, parking, land_size, 
                       year_built, distance_to_cbd, schools_nearby, public_transport_score,
                       has_pool, has_garage, has_garden, model_choice):
    """Make price prediction"""
    
    if models is None:
        return "Error: Models not loaded properly"
    
    try:
        # Prepare inputs
        property_age = 2024 - year_built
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
        
        # Create feature vector
        feature_vector = create_feature_vector(inputs, feature_info)
        
        # Scale numerical features
        numerical_features = feature_info['numerical_features']
        feature_vector[numerical_features] = scaler.transform(feature_vector[numerical_features])
        
        # Make prediction
        model = models[model_choice]
        prediction = model.predict(feature_vector)[0]
        predicted_price = max(0, prediction)
        
        # Format output
        result = f"""
        🏠 **Property Valuation Results**
        
        **Predicted Price: ${predicted_price:,.0f}**
        
        **Property Details:**
        • Location: {suburb}, Melbourne
        • Type: {property_type}
        • Bedrooms: {bedrooms} | Bathrooms: {bathrooms}
        • Parking: {parking} spaces
        • Land Size: {land_size:,} sqm
        • Year Built: {year_built} (Age: {property_age} years)
        • Distance to CBD: {distance_to_cbd} km
        
        **Additional Features:**
        • Schools Nearby: {schools_nearby}
        • Public Transport Score: {public_transport_score}/10
        • Pool: {'Yes' if has_pool else 'No'}
        • Garage: {'Yes' if has_garage else 'No'}
        • Garden: {'Yes' if has_garden else 'No'}
        
        **Model Used:** {model_choice}
        
        ⚠️ *This prediction is for educational purposes only.*
        """
        
        return result
        
    except Exception as e:
        return f"Error making prediction: {str(e)}"

# Create Gradio interface
def create_interface():
    """Create Gradio interface"""
    
    best_model = best_model_info['best_model_name'] if best_model_info else 'Random Forest'
    
    interface = gr.Interface(
        fn=predict_house_price,
        inputs=[
            gr.Dropdown(["Toorak", "Carlton", "Brighton"], label="Suburb", value="Carlton"),
            gr.Dropdown(["House", "Unit", "Apartment", "Townhouse"], label="Property Type", value="House"),
            gr.Number(label="Bedrooms", value=3, minimum=1, maximum=6),
            gr.Number(label="Bathrooms", value=2, minimum=1, maximum=4),
            gr.Number(label="Parking Spaces", value=1, minimum=0, maximum=4),
            gr.Number(label="Land Size (sqm)", value=400, minimum=0, maximum=2000),
            gr.Number(label="Year Built", value=1990, minimum=1900, maximum=2024),
            gr.Number(label="Distance to CBD (km)", value=10.0, minimum=0.0, maximum=50.0),
            gr.Number(label="Schools Nearby", value=3, minimum=0, maximum=10),
            gr.Slider(label="Public Transport Score", value=7, minimum=1, maximum=10),
            gr.Checkbox(label="Has Pool", value=False),
            gr.Checkbox(label="Has Garage", value=True),
            gr.Checkbox(label="Has Garden", value=True),
            gr.Dropdown(list(models.keys()), label="Model Choice", value=best_model)
        ],
        outputs=gr.Textbox(label="Price Prediction", lines=20),
        title="🏠 Melbourne Housing Price Predictor",
        description="Enter property details to get an estimated market price using machine learning models.",
        examples=[
            ["Toorak", "House", 4, 3, 2, 600, 1995, 6, 4, 8, False, True, True, best_model],
            ["Carlton", "Apartment", 2, 1, 1, 0, 2010, 3, 5, 9, False, True, False, best_model],
            ["Brighton", "Townhouse", 3, 2, 2, 200, 1985, 11, 3, 7, False, True, True, best_model]
        ],
        theme=gr.themes.Soft()
    )
    
    return interface

if __name__ == "__main__":
    if models is not None:
        app = create_interface()
        app.launch(share=False, server_name="127.0.0.1", server_port=7860)
    else:
        print("Failed to load models. Please ensure all model files are available.")