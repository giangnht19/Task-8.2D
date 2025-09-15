import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Set random seed
np.random.seed(42)

def train_models():
    """Train all models and save them"""
    
    # Load data
    X = pd.read_csv('data/features_scaled.csv')
    y = pd.read_csv('data/target.csv').squeeze()
    
    # Handle missing values
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Define models
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=10.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        'XGBoost': xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42),
        'SVR': SVR(kernel='rbf', C=100, gamma='scale'),
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Fit model
        model.fit(X_train, y_train)
        
        # Predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Metrics
        train_mae = mean_absolute_error(y_train, y_train_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                   scoring='neg_mean_absolute_error')
        cv_mae = -cv_scores.mean()
        cv_mae_std = cv_scores.std()
        
        # Store results
        result = {
            'Model': name,
            'Test MAE': test_mae,
            'Test RMSE': test_rmse,
            'Test R²': test_r2,
            'CV MAE': cv_mae,
            'CV MAE Std': cv_mae_std
        }
        results.append(result)
        trained_models[name] = model
        
        print(f"  Test MAE: ${test_mae:,.0f}")
        print(f"  Test R²: {test_r2:.4f}")
        print(f"  CV MAE: ${cv_mae:,.0f} (±${cv_mae_std:,.0f})")
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df.sort_values('Test MAE')
    
    print("\n" + "="*50)
    print("MODEL COMPARISON RESULTS")
    print("="*50)
    print(comparison_df.round(0))
    
    # Save models
    model_mapping = {
        'Linear Regression': 'linear_regression',
        'Ridge Regression': 'ridge_regression', 
        'Random Forest': 'random_forest',
        'XGBoost': 'xgboost',
        'SVR': 'svr'
    }
    
    for name, model in trained_models.items():
        filename = f"models/{model_mapping[name]}_model.pkl"
        joblib.dump(model, filename)
        print(f"Saved {name} model to {filename}")
    
    # Save imputer
    joblib.dump(imputer, 'models/imputer.pkl')
    
    # Save comparison results
    comparison_df.to_csv('models/model_comparison.csv', index=False)
    
    # Get best model info
    best_model_name = comparison_df.iloc[0]['Model']
    best_model_info = {
        'best_model_name': best_model_name,
        'best_model_mae': float(comparison_df.iloc[0]['Test MAE']),
        'best_model_rmse': float(comparison_df.iloc[0]['Test RMSE']),
        'best_model_r2': float(comparison_df.iloc[0]['Test R²']),
        'top_features': list(X.columns[:10])  # Top 10 features
    }
    
    with open('models/best_model_info.json', 'w') as f:
        json.dump(best_model_info, f, indent=2)
    
    # Feature importance for tree-based models
    if 'Random Forest' in trained_models:
        rf_model = trained_models['Random Forest']
        rf_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop 10 Most Important Features (Random Forest):")
        print(rf_importance.head(10))
        
        rf_importance.to_csv('models/feature_importance.csv', index=False)
    
    print(f"\nBest performing model: {best_model_name}")
    print(f"Best MAE: ${best_model_info['best_model_mae']:,.0f}")
    print(f"Best R²: {best_model_info['best_model_r2']:.4f}")
    
    return comparison_df, trained_models

if __name__ == "__main__":
    comparison_df, trained_models = train_models()