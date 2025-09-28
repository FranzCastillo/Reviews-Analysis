#!/usr/bin/env python3
"""
Test script to verify the project setup and basic functionality.
"""

import os
import sys
import traceback

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test that all modules can be imported."""
    print("🧪 Testing module imports...")
    
    try:
        from utils import ConfigLoader
        print("  ✅ Utils module imported successfully")
        
        config = ConfigLoader()
        print("  ✅ ConfigLoader initialized successfully")
        
        # Test configuration loading
        scraper_config = config.get_scraper_config()
        preprocessing_config = config.get_preprocessing_config()
        models_config = config.get_models_config()
        
        print("  ✅ Configuration loaded successfully")
        print(f"     - Scraper config keys: {list(scraper_config.keys())}")
        print(f"     - Preprocessing config keys: {list(preprocessing_config.keys())}")
        print(f"     - Models config keys: {list(models_config.keys())}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Import test failed: {str(e)}")
        traceback.print_exc()
        return False

def test_optional_imports():
    """Test optional dependencies."""
    print("\n🔍 Testing optional dependencies...")
    
    optional_modules = [
        ('selenium', 'Web scraping functionality'),
        ('nltk', 'Natural language processing'),
        ('spacy', 'Advanced text processing'),
        ('transformers', 'Transformer models'),
        ('torch', 'PyTorch for deep learning'),
        ('tensorflow', 'TensorFlow for deep learning'),
    ]
    
    available_modules = []
    missing_modules = []
    
    for module_name, description in optional_modules:
        try:
            __import__(module_name)
            print(f"  ✅ {module_name}: Available ({description})")
            available_modules.append(module_name)
        except ImportError:
            print(f"  ❌ {module_name}: Not available ({description})")
            missing_modules.append(module_name)
    
    return available_modules, missing_modules

def test_directory_structure():
    """Test that the required directory structure exists."""
    print("\n📁 Testing directory structure...")
    
    required_dirs = [
        'src',
        'src/scraper',
        'src/preprocessing', 
        'src/models',
        'config',
        'data',
        'data/raw',
        'data/processed',
        'models',
        'logs',
        'examples',
        'utils'
    ]
    
    missing_dirs = []
    
    for directory in required_dirs:
        if os.path.exists(directory):
            print(f"  ✅ {directory}/")
        else:
            print(f"  ❌ {directory}/ (missing)")
            missing_dirs.append(directory)
    
    return len(missing_dirs) == 0

def test_config_file():
    """Test that the configuration file is valid."""
    print("\n⚙️  Testing configuration file...")
    
    config_file = 'config/config.yaml'
    
    if not os.path.exists(config_file):
        print(f"  ❌ Configuration file not found: {config_file}")
        return False
    
    try:
        import yaml
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
        
        print(f"  ✅ Configuration file loaded successfully")
        
        # Check required sections
        required_sections = ['scraper', 'preprocessing', 'models', 'paths']
        for section in required_sections:
            if section in config:
                print(f"     ✅ Section '{section}' found")
            else:
                print(f"     ❌ Section '{section}' missing")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Error loading configuration: {str(e)}")
        return False

def main():
    """Run all tests."""
    print("🧪 Reviews Analysis Pipeline - Setup Test")
    print("=" * 50)
    
    tests_passed = 0
    total_tests = 4
    
    # Test 1: Module imports
    if test_imports():
        tests_passed += 1
    
    # Test 2: Optional dependencies
    available, missing = test_optional_imports()
    if len(available) > 0:  # At least some modules are available
        tests_passed += 1
    
    # Test 3: Directory structure
    if test_directory_structure():
        tests_passed += 1
    
    # Test 4: Configuration file
    if test_config_file():
        tests_passed += 1
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 TEST SUMMARY")
    print("=" * 50)
    print(f"Tests passed: {tests_passed}/{total_tests}")
    
    if tests_passed == total_tests:
        print("🎉 All tests passed! The project is ready to use.")
        
        print("\n📋 Next steps:")
        print("1. Install missing dependencies: pip install -r requirements.txt")
        print("2. Run the full pipeline: python examples/full_pipeline.py")
        print("3. Or use the CLI: python main.py --help")
        
        return True
    else:
        print(f"⚠️  {total_tests - tests_passed} test(s) failed. Please check the errors above.")
        
        if missing:
            print(f"\n📦 Missing dependencies: {', '.join(missing)}")
            print("   Install with: pip install -r requirements.txt")
        
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)