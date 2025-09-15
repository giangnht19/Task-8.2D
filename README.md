# Melbourne Housing Price Prediction

This project develops and evaluates regression models to predict housing prices in Melbourne using real estate data.

## Project Structure
```
Task 8.2D/
├── data/               # Raw and processed data
├── notebooks/          # Jupyter notebooks for analysis
├── models/            # Trained model files
├── web_app/           # Web application for deployment
├── requirements.txt   # Python dependencies
└── README.md         # This file
```

## Key Features
- Data collection from realestate.com.au
- Comprehensive data preprocessing and EDA
- Multiple regression models (Linear Regression, Random Forest, XGBoost)
- Feature importance analysis using SHAP values
- Web application for price predictions

## Installation
```bash
pip install -r requirements.txt
```

## Usage
1. Run data collection: `notebooks/01_data_collection.ipynb`
2. Perform EDA: `notebooks/02_exploratory_analysis.ipynb`
3. Train models: `notebooks/03_model_development.ipynb`
4. Launch web app: `streamlit run web_app/app.py`