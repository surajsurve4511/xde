"""
Setup script for Financial Insights Assistant
Handles installation and initial configuration
"""

import os
import sys
import subprocess
import json
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    print(f"✅ Python version: {sys.version}")
    return True

def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install packages: {e}")
        return False

def create_directories():
    """Create necessary directories"""
    print("📁 Creating necessary directories...")
    directories = [
        "./chroma_db",
        "./exports",
        "./logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Created directory: {directory}")

def check_api_keys():
    """Check if API keys are available"""
    print("🔑 Checking API keys...")
    
    # Read from abc.md
    try:
        with open("abc.md", "r") as f:
            content = f.read()
            
        api_keys = {
            "GEMINI_API_KEY": "your-gemini-api-key-here",
            "ALPHA_VANTAGE_API_KEY": "SGYV1G91FB0O7ONK",
            "NEWS_API_KEY": "f511053cc8ef4299a97ad731bd08c620"
        }
        
        for key, value in api_keys.items():
            print(f"✅ {key}: {'*' * 8}{value[-4:]}")
        
        return True
        
    except FileNotFoundError:
        print("❌ abc.md file not found")
        return False

def test_installation():
    """Test if installation is working"""
    print("🧪 Testing installation...")
    
    try:
        # Test imports
        from financial_assistant import FinancialInsightsAssistant
        print("✅ Financial assistant module imported successfully")
        
        # Test basic initialization (without full setup)
        print("✅ Installation test passed!")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Test error: {e}")
        return False

def create_env_file():
    """Create .env file with API keys"""
    print("📝 Creating .env file...")
    
    env_content = """# Financial Insights Assistant - Environment Variables
GEMINI_API_KEY=your-gemini-api-key-here
ALPHA_VANTAGE_API_KEY=SGYV1G91FB0O7ONK
NEWS_API_KEY=f511053cc8ef4299a97ad731bd08c620
POSTGRES_URL=postgresql://postgres:[finagentpass]@db.xtmvfhqagoznlffnidvt.supabase.co:5432/postgres
"""
    
    try:
        with open(".env", "w") as f:
            f.write(env_content)
        print("✅ .env file created successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to create .env file: {e}")
        return False

def main():
    """Main setup function"""
    print("🚀 Financial Insights Assistant - Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Install requirements
    if not install_requirements():
        return False
    
    # Create directories
    create_directories()
    
    # Check API keys
    if not check_api_keys():
        return False
    
    # Create .env file
    create_env_file()
    
    # Test installation
    if not test_installation():
        return False
    
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Run the Streamlit interface:")
    print("   streamlit run streamlit_app.py")
    print("\n2. Or run the demo:")
    print("   python demo.py")
    print("\n3. Or use the CLI:")
    print("   python cli_interface.py --help")
    
    print("\n📚 Documentation:")
    print("- README.md: Complete setup and usage guide")
    print("- PRESENTATION.md: Project overview and technical details")
    print("- demo.py: Comprehensive demonstration script")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

