#!/usr/bin/env python3
"""
Test script for Visual Consistency Checker Flask App
"""

import requests
import json
from pathlib import Path

def test_flask_app():
    """Test the Flask application endpoints"""
    base_url = "http://127.0.0.1:5000"
    
    print("🧪 Testing Visual Consistency Checker Flask App")
    print("=" * 50)
    
    # Test health endpoint
    try:
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            health_data = response.json()
            print("✅ Health Check:")
            print(f"   Status: {health_data['status']}")
            print(f"   YOLO Loaded: {health_data['yolo_loaded']}")
        else:
            print("❌ Health check failed")
            return False
    except Exception as e:
        print(f"❌ Cannot connect to Flask app: {e}")
        print("   Make sure the app is running on http://127.0.0.1:5000")
        return False
    
    # Test main page
    try:
        response = requests.get(base_url)
        if response.status_code == 200:
            print("✅ Main page loads successfully")
        else:
            print("❌ Main page failed to load")
    except Exception as e:
        print(f"❌ Main page error: {e}")
    
    # Test with sample image
    test_image_path = Path("../test_images/cat.jpeg")
    if test_image_path.exists():
        try:
            with open(test_image_path, 'rb') as img_file:
                files = {'image': img_file}
                data = {'text': 'A cute cat sitting'}
                
                response = requests.post(f"{base_url}/analyze", files=files, data=data)
                
                if response.status_code == 200:
                    result = response.json()
                    print("✅ Analysis endpoint works:")
                    print(f"   Consistency Score: {result['analysis']['consistency_score']:.2%}")
                    print(f"   Level: {result['analysis']['consistency_level']}")
                    print(f"   Objects Detected: {len(result['detections']['detections'])}")
                else:
                    print(f"❌ Analysis failed: {response.text}")
        except Exception as e:
            print(f"❌ Analysis test error: {e}")
    else:
        print("⚠️  Skipping image analysis test (cat.jpeg not found)")
    
    print("\n🎉 Flask app testing completed!")
    print(f"🌐 Visit: {base_url}")
    return True

if __name__ == "__main__":
    test_flask_app()