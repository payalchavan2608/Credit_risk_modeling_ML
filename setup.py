# Setup and Installation Script for Credit Risk Modeling Project

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False
    return True

def run_model_training():
    """Run the model training script"""
    try:
        print("🚀 Starting model training...")
        subprocess.check_call([sys.executable, "model_training.py"])
        print("✅ Model training completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error during model training: {e}")
        return False
    return True

def check_files():
    """Check if required files exist"""
    required_files = ['model_training.py', 'streamlit_app.py', 'requirements.txt']
    missing_files = []
    
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing files: {missing_files}")
        return False
    
    print("✅ All required files found!")
    return True

def main():
    """Main setup function"""
    print("🔧 Credit Risk Modeling Project Setup")
    print("=" * 50)
    
    # Check files
    if not check_files():
        return
    
    # Install requirements
    print("\n📦 Installing requirements...")
    if not install_requirements():
        return
    
    # Run model training
    print("\n🤖 Training machine learning model...")
    if not run_model_training():
        return
    
    print("\n🎉 Setup completed successfully!")
    print("\n🚀 To run the Streamlit application:")
    print("   streamlit run streamlit_app.py")
    print("\n📊 To access the application:")
    print("   Open your browser and go to: http://localhost:8501")
    
    # Optional: Ask if user wants to start Streamlit
    start_streamlit = input("\nWould you like to start the Streamlit app now? (y/n): ")
    if start_streamlit.lower() in ['y', 'yes']:
        try:
            subprocess.check_call([sys.executable, "-m", "streamlit", "run", "streamlit_app.py"])
        except subprocess.CalledProcessError as e:
            print(f"❌ Error starting Streamlit: {e}")
            print("You can start it manually with: streamlit run streamlit_app.py")

if __name__ == "__main__":
    main()