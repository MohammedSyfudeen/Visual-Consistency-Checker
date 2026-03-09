#!/usr/bin/env python3
"""
Test script to verify the complete Text-to-Image Relevance Checker setup.
This script checks all components and dependencies.
"""

import os
import sys
import subprocess
from pathlib import Path

def print_header(title):
    print("\n" + "="*60)
    print(f" {title}")
    print("="*60)

def print_success(message):
    print(f"✅ {message}")

def print_error(message):
    print(f"❌ {message}")

def print_warning(message):
    print(f"⚠️  {message}")

def check_file_exists(file_path, description):
    """Check if a file exists and print status."""
    if os.path.exists(file_path):
        size = os.path.getsize(file_path)
        print_success(f"{description} exists ({size:,} bytes)")
        return True
    else:
        print_error(f"{description} missing: {file_path}")
        return False

def check_python_imports():
    """Check if required Python packages can be imported."""
    print_header("Checking Python Dependencies")
    
    required_packages = [
        ('flask', 'Flask web framework'),
        ('PIL', 'Pillow image processing'),
        ('torch', 'PyTorch deep learning'),
        ('transformers', 'Hugging Face transformers'),
        ('sentence_transformers', 'Sentence transformers'),
        ('sklearn', 'Scikit-learn'),
        ('nltk', 'Natural Language Toolkit')
    ]
    
    all_imports_ok = True
    
    for package, description in required_packages:
        try:
            __import__(package)
            print_success(f"{description} imported successfully")
        except ImportError as e:
            print_error(f"{description} not available: {e}")
            all_imports_ok = False
    
    return all_imports_ok

def check_project_structure():
    """Check if all required files and directories exist."""
    print_header("Checking Project Structure")
    
    base_path = Path(__file__).parent
    
    required_files = [
        ("requirements.txt", "Python dependencies file"),
        ("src/ai_models/image_captioning.py", "Image captioning AI module"),
        ("src/ai_models/semantic_analyzer.py", "Semantic analysis AI module"),
        ("src/web_app/app.py", "Flask web application"),
        ("src/web_app/templates/index.html", "HTML template"),
        ("src/web_app/static/css/style.css", "CSS styling"),
        ("src/web_app/static/js/app.js", "JavaScript functionality"),
    ]
    
    all_files_ok = True
    
    for file_path, description in required_files:
        full_path = base_path / file_path
        if not check_file_exists(full_path, description):
            all_files_ok = False
    
    # Check directories
    required_dirs = [
        "src",
        "src/ai_models",
        "src/web_app",
        "src/web_app/templates",
        "src/web_app/static",
        "src/web_app/static/css",
        "src/web_app/static/js",
    ]
    
    for dir_path in required_dirs:
        full_path = base_path / dir_path
        if full_path.exists() and full_path.is_dir():
            print_success(f"Directory exists: {dir_path}")
        else:
            print_error(f"Directory missing: {dir_path}")
            all_files_ok = False
    
    return all_files_ok

def check_model_files():
    """Check for AI model files."""
    print_header("Checking AI Model Files")
    
    base_path = Path(__file__).parent
    model_info = [
        ("yolo11n.pt", "YOLO model (legacy)", False),  # Optional
    ]
    
    for model_file, description, required in model_info:
        full_path = base_path / model_file
        if full_path.exists():
            print_success(f"{description} found")
        elif required:
            print_error(f"{description} missing (required)")
        else:
            print_warning(f"{description} not found (will be downloaded automatically)")

def test_flask_imports():
    """Test Flask application imports."""
    print_header("Testing Flask Application")
    
    try:
        sys.path.insert(0, str(Path(__file__).parent / "src"))
        
        # Test AI modules
        from ai_models.image_captioning import ImageCaptioningEngine
        print_success("Image captioning module imported")
        
        from ai_models.semantic_analyzer import SemanticSimilarityAnalyzer
        print_success("Semantic analyzer module imported")
        
        # Test Flask app
        sys.path.insert(0, str(Path(__file__).parent / "src" / "web_app"))
        from app import app
        print_success("Flask application imported")
        
        return True
        
    except Exception as e:
        print_error(f"Flask application import failed: {e}")
        return False

def run_quick_ai_test():
    """Run a quick test of AI functionality."""
    print_header("Testing AI Components")
    
    try:
        sys.path.insert(0, str(Path(__file__).parent / "src"))
        
        # Test image captioning initialization
        from ai_models.image_captioning import ImageCaptioningEngine
        print("Initializing image captioning engine...")
        captioning_engine = ImageCaptioningEngine()
        print_success("Image captioning engine initialized")
        
        # Test semantic analyzer initialization
        from ai_models.semantic_analyzer import SemanticSimilarityAnalyzer
        print("Initializing semantic analyzer...")
        semantic_analyzer = SemanticSimilarityAnalyzer()
        print_success("Semantic analyzer initialized")
        
        return True
        
    except Exception as e:
        print_error(f"AI component test failed: {e}")
        print_warning("This is normal on first run - models will be downloaded automatically")
        return False

def main():
    """Main test function."""
    print_header("Text-to-Image Relevance Checker - System Check")
    print("This script verifies that all components are properly set up.")
    
    results = []
    
    # Check project structure
    results.append(("Project Structure", check_project_structure()))
    
    # Check Python dependencies
    results.append(("Python Dependencies", check_python_imports()))
    
    # Check model files
    check_model_files()
    
    # Test Flask imports
    results.append(("Flask Application", test_flask_imports()))
    
    # Test AI components (optional)
    ai_test_result = run_quick_ai_test()
    results.append(("AI Components", ai_test_result))
    
    # Summary
    print_header("Test Summary")
    
    all_passed = True
    for test_name, passed in results:
        if passed:
            print_success(f"{test_name}: PASSED")
        else:
            print_error(f"{test_name}: FAILED")
            all_passed = False
    
    print("\n" + "-"*60)
    
    if all_passed:
        print_success("All tests passed! Your system is ready.")
        print("\nTo start the application:")
        print("1. cd src/web_app")
        print("2. python app.py")
        print("3. Open http://localhost:5000 in your browser")
    else:
        print_error("Some tests failed. Please check the issues above.")
        print("\nTo install missing dependencies:")
        print("pip install -r requirements.txt")
    
    print("-"*60)

if __name__ == "__main__":
    main()