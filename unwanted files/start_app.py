#!/usr/bin/env python3
"""
Startup script for Visual Consistency Checker Flask App
"""

import os
import sys
from pathlib import Path

# Add the current directory to Python path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

# Change to the correct directory
os.chdir(current_dir)

try:
    from app.visual_consistency_app import app
    
    print("🚀 Starting Visual Consistency Checker Web App")
    print("=" * 60)
    print("📱 Features:")
    print("  • Twitter-like UI/UX")
    print("  • Upload images and describe them")
    print("  • YOLO object detection")
    print("  • Consistency analysis between text and detections")
    print("  • Real-time confidence scoring")
    print()
    print("🌐 Access the app at: http://127.0.0.1:5000")
    print("📖 Instructions:")
    print("  1. Upload an image")
    print("  2. Describe what you see in the text box")
    print("  3. Click 'Analyze Consistency' to see results")
    print()
    print("⚡ Press Ctrl+C to stop the server")
    print("=" * 60)
    
    app.run(debug=True, host='127.0.0.1', port=5000)
    
except KeyboardInterrupt:
    print("\n👋 Visual Consistency Checker stopped. Goodbye!")
except Exception as e:
    print(f"❌ Error starting the app: {e}")
    print("💡 Make sure all dependencies are installed:")
    print("   pip install -r requirements.txt")