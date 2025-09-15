@echo off
echo =========================================
echo Melbourne Housing Price Predictor
echo =========================================
echo.
echo This script will help you run the housing price prediction models.
echo.
echo Available options:
echo 1. Run Jupyter Notebooks (for data analysis and model development)
echo 2. Launch Streamlit Web App (comprehensive interface)
echo 3. Launch Gradio Web App (simple interface)
echo 4. Install/Update Requirements
echo.

:menu
set /p choice="Enter your choice (1-4): "

if "%choice%"=="1" goto jupyter
if "%choice%"=="2" goto streamlit
if "%choice%"=="3" goto gradio
if "%choice%"=="4" goto install
echo Invalid choice. Please try again.
goto menu

:jupyter
echo.
echo Starting Jupyter Notebook...
echo Navigate to the notebooks folder to access:
echo - 01_data_collection.ipynb
echo - 02_exploratory_analysis.ipynb
echo - 03_model_development.ipynb
echo.
jupyter notebook
goto end

:streamlit
echo.
echo Starting Streamlit Web App...
echo The app will open in your default web browser.
echo.
cd web_app
streamlit run app.py
goto end

:gradio
echo.
echo Starting Gradio Web App...
echo The app will be available at http://127.0.0.1:7860
echo.
cd web_app
python gradio_app.py
goto end

:install
echo.
echo Installing/Updating Python packages...
pip install -r requirements.txt
echo.
echo Packages updated successfully!
pause
goto menu

:end
echo.
echo Application closed.
pause