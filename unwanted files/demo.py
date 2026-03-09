#!/usr/bin/env python3
"""
Visual Consistency Checker - Demo & Usage Guide
"""

import webbrowser
import time
import subprocess
import sys
from pathlib import Path

def print_banner():
    print("""
╔══════════════════════════════════════════════════════════════╗
║                  VISUAL CONSISTENCY CHECKER                  ║
║                     🎯 Demo & Guide 🎯                      ║
╚══════════════════════════════════════════════════════════════╝
    """)

def print_features():
    print("🌟 KEY FEATURES:")
    print("   • Twitter-like UI/UX with dark theme")
    print("   • Drag & drop image upload")
    print("   • Real-time YOLO object detection")
    print("   • Text vs. image consistency analysis")
    print("   • Confidence scoring and detailed feedback")
    print("   • Responsive design for mobile/desktop")
    print()

def print_usage():
    print("📋 HOW TO USE:")
    print("   1. 📝 Type your image description in the text box")
    print("   2. 🖼️  Upload or drag & drop an image")
    print("   3. 🔍 Click 'Analyze Consistency'")
    print("   4. 📊 View your consistency score and analysis")
    print()

def print_examples():
    print("💡 EXAMPLE SCENARIOS:")
    print("   ✅ GOOD MATCH:")
    print("      Text: 'A person walking with a dog'")
    print("      Image: Photo of person and dog → High consistency!")
    print()
    print("   ⚠️  PARTIAL MATCH:")
    print("      Text: 'A cat and a bird in the garden'")
    print("      Image: Only shows a cat → Moderate consistency")
    print()
    print("   ❌ POOR MATCH:")
    print("      Text: 'A car on the road'")
    print("      Image: Shows a cat → Low consistency")
    print()

def print_tech_stack():
    print("🛠️  TECHNOLOGY STACK:")
    print("   • Backend: Flask (Python)")
    print("   • AI Model: YOLOv11 for object detection")
    print("   • Frontend: HTML5, CSS3, JavaScript")
    print("   • UI/UX: Twitter-inspired design")
    print("   • Image Processing: OpenCV, PIL")
    print()

def main():
    print_banner()
    print_features()
    print_usage()
    print_examples()
    print_tech_stack()
    
    print("🚀 QUICK START:")
    print("   Option 1: Run 'python start_app.py' to start the web app")
    print("   Option 2: Visit http://127.0.0.1:5000 if already running")
    print()
    
    # Check if we're in the right directory
    if not Path("yolo11n.pt").exists():
        print("⚠️  WARNING: yolo11n.pt model file not found!")
        print("   Make sure you're running this from the project directory")
        print()
    
    choice = input("🎮 What would you like to do?\n"
                  "   1. Start the web app\n"
                  "   2. Open browser to existing app\n"
                  "   3. View test images\n"
                  "   4. Exit\n"
                  "   Enter choice (1-4): ").strip()
    
    if choice == "1":
        print("\n🚀 Starting Visual Consistency Checker...")
        try:
            subprocess.run([sys.executable, "start_app.py"])
        except KeyboardInterrupt:
            print("\n👋 App stopped by user")
    
    elif choice == "2":
        print("\n🌐 Opening browser...")
        webbrowser.open("http://127.0.0.1:5000")
        print("   If the page doesn't load, make sure the app is running!")
    
    elif choice == "3":
        test_images_path = Path("test_images")
        if test_images_path.exists():
            print(f"\n📁 Test images available in '{test_images_path}':")
            for img in test_images_path.glob("*"):
                if img.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    print(f"   • {img.name}")
        else:
            print("\n❌ Test images folder not found!")
    
    elif choice == "4":
        print("\n👋 Goodbye! Thanks for checking out Visual Consistency Checker!")
    
    else:
        print("\n❌ Invalid choice. Please run the script again.")

if __name__ == "__main__":
    main()