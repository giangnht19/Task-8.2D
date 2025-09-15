#!/usr/bin/env python3
"""
Simple launcher for the Melbourne Housing Price Predictor web app
"""
import subprocess
import sys
import os
import time

def run_streamlit():
    """Run the Streamlit app"""
    try:
        print("🏠 Starting Melbourne Housing Price Predictor...")
        print("📍 Web app will be available at: http://localhost:8501")
        print("🔄 Starting server...")
        
        # Change to project directory
        os.chdir(r"C:\Users\gn213\Downloads\SIT307\Task 8.2D")
        
        # Run streamlit with no email prompt
        env = os.environ.copy()
        env['STREAMLIT_EMAIL'] = ''
        
        process = subprocess.Popen([
            sys.executable, '-m', 'streamlit', 'run', 
            'web_app/streamlit_app.py',
            '--server.port', '8501',
            '--server.address', 'localhost',
            '--server.headless', 'true',
            '--browser.gatherUsageStats', 'false'
        ], env=env)
        
        print("✅ Server started successfully!")
        print("🌐 Open your browser and go to: http://localhost:8501")
        print("⏹️  Press Ctrl+C to stop the server")
        
        # Wait for the process
        process.wait()
        
    except KeyboardInterrupt:
        print("\n🛑 Stopping server...")
        process.terminate()
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        print("💡 Try running manually: streamlit run web_app/streamlit_app.py")

def run_gradio():
    """Run the Gradio app as alternative"""
    try:
        print("🏠 Starting Melbourne Housing Price Predictor (Gradio)...")
        print("📍 Web app will be available at: http://localhost:7860")
        
        # Change to project directory
        os.chdir(r"C:\Users\gn213\Downloads\SIT307\Task 8.2D")
        
        # Run the gradio app
        subprocess.run([sys.executable, 'web_app/gradio_app.py'])
        
    except Exception as e:
        print(f"❌ Error starting Gradio app: {e}")

if __name__ == "__main__":
    print("=" * 60)
    print("🏠 Melbourne Housing Price Predictor")
    print("=" * 60)
    print("Choose your preferred interface:")
    print("1. Streamlit (Comprehensive interface)")
    print("2. Gradio (Simple interface)")
    print("3. Exit")
    
    choice = input("\nEnter your choice (1-3): ").strip()
    
    if choice == "1":
        run_streamlit()
    elif choice == "2":
        run_gradio()
    elif choice == "3":
        print("👋 Goodbye!")
    else:
        print("❌ Invalid choice. Please run again and select 1, 2, or 3.")