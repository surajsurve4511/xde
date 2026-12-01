# 🚀 Installation Guide - Financial Insights Assistant

## Quick Start (Recommended)

### Option 1: Automated Installation
```bash
# Run the automated installer
python install_dependencies.py
```

### Option 2: Manual Installation
```bash
# Install core dependencies only
pip install -r requirements_core.txt

# Or install all dependencies (some may fail)
pip install -r requirements.txt
```

## Step-by-Step Installation

### 1. Prerequisites
- Python 3.8 or higher
- pip (Python package installer)

### 2. Clone/Download the Project
```bash
# If using git
git clone <repository-url>
cd financial-insights-assistant

# Or download and extract the ZIP file
```

### 3. Install Dependencies

#### Method A: Core Dependencies Only (Recommended)
```bash
pip install -r requirements_core.txt
```

#### Method B: All Dependencies (Advanced)
```bash
pip install -r requirements.txt
```

**Note**: Some packages in the full requirements.txt may fail to install due to system dependencies. This is normal and the core functionality will still work.

### 4. Verify Installation
```bash
python -c "import streamlit, pandas, numpy, yfinance; print('✅ Core packages installed successfully!')"
```

### 5. Run the Application

#### Streamlit Web Interface
```bash
streamlit run advanced_streamlit_app.py
```

#### API Server
```bash
python api_server.py
```

#### Demo Script
```bash
python demo.py
```

## Troubleshooting

### Common Issues

#### 1. SQLite3 Error
```
ERROR: Could not find a version that satisfies the requirement sqlite3
```
**Solution**: `sqlite3` is a built-in Python module. Remove it from requirements.txt or use `requirements_core.txt`.

#### 2. TensorFlow Installation Issues
```
ERROR: Could not find a version that satisfies the requirement tensorflow
```
**Solution**: TensorFlow is optional. The system works without it, but some advanced features may be limited.

#### 3. TA-Lib Installation Issues
```
ERROR: Could not find a version that satisfies the requirement TA-Lib
```
**Solution**: TA-Lib requires system dependencies. It's commented out in requirements_core.txt.

#### 4. Memory Issues
```
ERROR: Out of memory during installation
```
**Solution**: Install packages one by one or use `requirements_core.txt` for minimal installation.

### Platform-Specific Issues

#### Windows
- Some packages may require Visual C++ Build Tools
- Use `requirements_core.txt` for easier installation

#### macOS
- Some packages may require Xcode command line tools
- Use `pip install --upgrade pip` before installation

#### Linux
- Some packages may require system dependencies
- Use your package manager to install build tools

## Minimal Installation

If you want to install only the essential packages:

```bash
pip install streamlit pandas numpy yfinance requests matplotlib plotly
```

This will give you basic functionality without advanced features.

## Verification

After installation, verify everything works:

```bash
# Test core functionality
python -c "
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
print('✅ All core packages working!')
"

# Test advanced features (if installed)
python -c "
try:
    import transformers
    import chromadb
    print('✅ Advanced features available!')
except ImportError:
    print('⚠️  Advanced features not available - using core features only')
"
```

## Getting Help

If you encounter issues:

1. **Check Python version**: `python --version` (should be 3.8+)
2. **Update pip**: `python -m pip install --upgrade pip`
3. **Use core requirements**: `pip install -r requirements_core.txt`
4. **Check error messages**: Look for specific package installation errors
5. **Try individual packages**: Install problematic packages one by one

## Success Indicators

You'll know the installation was successful when you can:

1. Run `streamlit run advanced_streamlit_app.py` without errors
2. See the web interface load in your browser
3. Perform basic financial analysis (sentiment, portfolio analysis)
4. Access the API endpoints at `http://localhost:5000`

## Next Steps

Once installed successfully:

1. **Read the README.md** for usage instructions
2. **Check ADVANCED_PROJECT_SUMMARY.md** for feature overview
3. **Run the demo**: `python demo.py`
4. **Explore the API**: Visit `http://localhost:5000/api/docs`

Happy analyzing! 🚀💰📊
