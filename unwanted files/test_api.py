#!/usr/bin/env python3
"""
API Test for Visual Consistency Checker
Tests the /analyze endpoint with a real image
"""

import requests
import json
from pathlib import Path

def test_api():
    """Test the Flask API with a real image"""
    base_url = "http://127.0.0.1:5000"
    
    print("🧪 Testing Visual Consistency Checker API")
    print("=" * 50)
    
    # Test with cat image
    test_image_path = Path("test_images/cat.jpeg")
    if not test_image_path.exists():
        print(f"❌ Test image not found: {test_image_path}")
        return
    
    print(f"📁 Using test image: {test_image_path}")
    
    # Test different scenarios
    test_cases = [
        {
            "text": "A cat sitting",
            "confidence": 0.3,
            "expected": "high"
        },
        {
            "text": "A dog playing",
            "confidence": 0.3,
            "expected": "low"
        },
        {
            "text": "A cute cat relaxing",
            "confidence": 0.5,
            "expected": "high"
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n🧪 Test Case {i}:")
        print(f"   Text: '{test_case['text']}'")
        print(f"   Confidence: {test_case['confidence']}")
        
        try:
            with open(test_image_path, 'rb') as img_file:
                files = {'image': img_file}
                data = {
                    'text': test_case['text'],
                    'confidence': str(test_case['confidence'])
                }
                
                response = requests.post(f"{base_url}/analyze", files=files, data=data, timeout=30)
                
                if response.status_code == 200:
                    result = response.json()
                    
                    if result.get('success'):
                        print(f"   ✅ Success!")
                        print(f"   📋 Raw response keys: {list(result.keys())}")
                        
                        detections = result.get('detections', {})
                        analysis = result.get('analysis', {})
                        
                        print(f"   🔍 Detections keys: {list(detections.keys())}")
                        print(f"   📊 Analysis keys: {list(analysis.keys())}")
                        
                        if 'error' in detections:
                            print(f"   ❌ Detection error: {detections['error']}")
                        else:
                            print(f"   🎯 Objects detected: {detections.get('total_objects', 'N/A')}")
                            print(f"   🏷️  Classes: {detections.get('detected_classes', [])}")
                            
                        if 'error' in analysis:
                            print(f"   ❌ Analysis error: {analysis['error']}")
                        else:
                            print(f"   📊 Consistency: {analysis.get('consistency_level', 'N/A')} ({analysis.get('consistency_score', 0):.1%})")
                            print(f"   ✓ Matches: {analysis.get('matches', [])}")
                            print(f"   ❌ Mismatches: {analysis.get('mismatches', [])}")
                        
                        # Show detections if available
                        if detections.get('detections'):
                            print(f"   🔍 Detailed detections:")
                            for det in detections['detections'][:3]:  # Show first 3
                                print(f"      - {det['class_name']}: {det['confidence']:.3f}")
                    else:
                        print(f"   ❌ API returned success=false")
                        print(f"   📋 Full response: {json.dumps(result, indent=2)}")
                else:
                    print(f"   ❌ HTTP Error {response.status_code}: {response.text}")
                    
        except requests.exceptions.ConnectionError:
            print(f"   ❌ Cannot connect to {base_url}")
            print("   Make sure the Flask app is running!")
            break
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    print(f"\n✅ API testing completed!")

if __name__ == "__main__":
    test_api()