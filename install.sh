#!/bin/bash

# Installation script for Reviews Analysis Pipeline

echo "🚀 Installing Reviews Analysis Pipeline..."

# Check Python version
python_version=$(python3 --version 2>&1 | grep -o '[0-9]\+\.[0-9]\+')
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "❌ Python 3.8 or higher is required. Current version: $python_version"
    exit 1
fi

echo "✅ Python version check passed: $python_version"

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "📋 Installing Python dependencies..."
pip install -r requirements.txt

# Check if Chrome is installed
if command -v google-chrome &> /dev/null || command -v chromium-browser &> /dev/null; then
    echo "✅ Chrome/Chromium browser found"
else
    echo "⚠️  Chrome/Chromium browser not found. Please install Chrome for scraping functionality."
fi

# Try to install ChromeDriver automatically
echo "🌐 Installing ChromeDriver..."
pip install webdriver-manager

# Try to download spaCy model
echo "🧠 Downloading spaCy language model..."
python -m spacy download en_core_web_sm || echo "⚠️  Could not download spaCy model. Some text processing features may be limited."

# Create necessary directories
echo "📁 Creating project directories..."
mkdir -p data/raw data/processed models logs

echo ""
echo "🎉 Installation completed successfully!"
echo ""
echo "Next steps:"
echo "1. Activate the virtual environment: source venv/bin/activate"
echo "2. Run the quick start: python examples/full_pipeline.py"
echo "3. Or use the CLI: python main.py --help"
echo ""
echo "For detailed usage instructions, see README.md"