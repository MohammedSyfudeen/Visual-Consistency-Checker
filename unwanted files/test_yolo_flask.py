#!/usr/bin/env python3
"""
Quick test to verify YOLO detection in Flask app context
"""

import os
import sys
from pathlib import Path

# Add the app directory to the path
sys.path.insert(0, str(Path(__file__).parent / 'app'))

from app.visual_consistency_app import load_yolo_model, detect_objects_in_image

def test_yolo_in_flask_context():
    """Test YOLO detection in the same context as Flask app"""
    print("🧪 Testing YOLO in Flask App Context")
    print("=" * 50)
    
    # Test model loading
    print("1. Testing YOLO model loading...")
    success = load_yolo_model()
    
    if not success:
        print("❌ YOLO model failed to load")
        return False
    
    print("✅ YOLO model loaded successfully")
    
    # Test detection with a sample image
    test_image_path = Path("test_images/cat.jpeg")
    if test_image_path.exists():
        print(f"\n2. Testing detection with {test_image_path}...")
        
        # Run detection
        results = detect_objects_in_image(str(test_image_path), confidence_threshold=0.3)
        
        if 'error' in results:
            print(f"❌ Detection failed: {results['error']}")
            return False
        
        print("✅ Detection completed successfully")
        print(f"📊 Results:")
        print(f"   Objects detected: {results['total_objects']}")
        print(f"   Classes found: {results['detected_classes']}")
        
        if results['detections']:
            print("   Detailed detections:")
            for i, detection in enumerate(results['detections'][:5]):  # Show first 5
                print(f"     {i+1}. {detection['class_name']}: {detection['confidence']:.3f}")
        
        return True
    else:
        print(f"⚠️ Test image not found: {test_image_path}")
        return False

if __name__ == "__main__":
    test_yolo_in_flask_context()