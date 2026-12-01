"""
Dependency Installation Script for Financial Insights Assistant
Handles installation of dependencies with error handling and fallbacks
"""

import subprocess
import sys
import os
from typing import List, Tuple

def run_command(command: str) -> Tuple[bool, str]:
    """Run a command and return success status and output"""
    try:
        result = subprocess.run(
            command, 
            shell=True, 
            capture_output=True, 
            text=True, 
            check=True
        )
        return True, result.stdout
    except subprocess.CalledProcessError as e:
        return False, e.stderr

def install_package(package: str) -> bool:
    """Install a single package with error handling"""
    print(f"Installing {package}...")
    success, output = run_command(f"pip install {package}")
    
    if success:
        print(f"✅ {package} installed successfully")
        return True
    else:
        print(f"❌ Failed to install {package}: {output}")
        return False

def install_core_dependencies():
    """Install core dependencies that are essential"""
    core_packages = [
        "torch>=2.1.1",
        "transformers>=4.35.2", 
        "sentence-transformers>=2.2.2",
        "numpy>=1.24.3",
        "pandas>=2.1.3",
        "scikit-learn>=1.3.2",
        "streamlit>=1.28.1",
        "plotly>=5.17.0",
        "matplotlib>=3.7.0",
        "requests>=2.31.0",
        "yfinance>=0.2.18",
        "nltk>=3.8.1",
        "textblob>=0.17.1",
        "vaderSentiment>=3.3.2",
        "python-dotenv>=1.0.0",
        "chromadb>=0.4.15",
        "flask>=2.3.0",
        "flask-cors>=4.0.0",
        "scipy>=1.11.0"
    ]
    
    print("🚀 Installing core dependencies...")
    failed_packages = []
    
    for package in core_packages:
        if not install_package(package):
            failed_packages.append(package)
    
    return failed_packages

def install_optional_dependencies():
    """Install optional dependencies that might fail"""
    optional_packages = [
        "tensorflow>=2.13.0",
        "keras>=2.13.0",
        "seaborn>=0.12.0",
        "alpha-vantage>=2.3.1",
        "newsapi-python>=0.2.7",
        "beautifulsoup4>=4.12.2",
        "google-genai>=0.6.0",
        "langchain>=0.0.350",
        "langchain-community>=0.0.10",
        "statsmodels>=0.14.0",
        "openpyxl>=3.1.0",
        "xlsxwriter>=3.1.0",
        "bokeh>=3.2.0",
        "altair>=5.1.0",
        "psutil>=5.9.0"
    ]
    
    print("\n🔧 Installing optional dependencies...")
    failed_packages = []
    
    for package in optional_packages:
        if not install_package(package):
            failed_packages.append(package)
            print(f"⚠️  {package} failed - continuing with other packages")
    
    return failed_packages

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def main():
    """Main installation function"""
    print("=" * 60)
    print("Financial Insights Assistant - Dependency Installer")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Upgrade pip first
    print("\n📦 Upgrading pip...")
    success, output = run_command("python -m pip install --upgrade pip")
    if success:
        print("✅ pip upgraded successfully")
    else:
        print("⚠️  pip upgrade failed, continuing...")
    
    # Install core dependencies
    failed_core = install_core_dependencies()
    
    # Install optional dependencies
    failed_optional = install_optional_dependencies()
    
    # Summary
    print("\n" + "=" * 60)
    print("INSTALLATION SUMMARY")
    print("=" * 60)
    
    if not failed_core:
        print("✅ All core dependencies installed successfully!")
    else:
        print("❌ Some core dependencies failed:")
        for package in failed_core:
            print(f"   - {package}")
    
    if not failed_optional:
        print("✅ All optional dependencies installed successfully!")
    else:
        print("⚠️  Some optional dependencies failed (this is normal):")
        for package in failed_optional:
            print(f"   - {package}")
    
    if not failed_core:
        print("\n🎉 Installation completed successfully!")
        print("You can now run the Financial Insights Assistant:")
        print("   streamlit run advanced_streamlit_app.py")
        print("   python api_server.py")
        print("   python demo.py")
        return True
    else:
        print("\n❌ Installation failed due to core dependency issues.")
        print("Please check the error messages above and try again.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
