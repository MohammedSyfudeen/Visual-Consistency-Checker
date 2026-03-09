#!/usr/bin/env python3
"""
Test script to validate consecutive predictions work correctly
This script tests both CLIP and Mock checkers for consecutive prediction reliability
"""

import sys
import time
import requests
import json
from pathlib import Path
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont

# Add inference module to path
sys.path.append(str(Path(__file__).resolve().parent / 'inference'))

def create_test_image(text: str, filename: str, size=(400, 300)):
    """Create a simple test image with text"""
    img = Image.new('RGB', size, color='white')
    draw = ImageDraw.Draw(img)
    
    # Try to use a default font, fallback to basic if not available
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except:
        font = ImageFont.load_default()
    
    # Calculate text position to center it
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (size[0] - text_width) // 2
    y = (size[1] - text_height) // 2
    
    draw.text((x, y), text, fill='black', font=font)
    img.save(filename)
    return filename

def test_mock_checker_consecutive():
    """Test mock checker for consecutive predictions"""
    print("🧪 Testing Mock Checker - Consecutive Predictions")
    print("-" * 50)
    
    try:
        from mock_checker import MockConsistencyChecker
        
        checker = MockConsistencyChecker()
        test_cases = [
            ("man standing", "Test image 1"),
            ("person walking", "Test image 2"), 
            ("woman sitting", "Test image 3"),
            ("child playing", "Test image 4"),
            ("dog running", "Test image 5")
        ]
        
        # Create test images
        test_images = []
        for i, (caption, desc) in enumerate(test_cases):
            img_path = f"test_img_{i+1}.jpg"
            create_test_image(desc, img_path)
            test_images.append(img_path)
        
        # Run consecutive predictions
        results = []
        for i, (img_path, (caption, desc)) in enumerate(zip(test_images, test_cases)):
            print(f"Prediction {i+1}: '{caption}' -> {desc}")
            
            start_time = time.time()
            result = checker.check_consistency(img_path, caption)
            end_time = time.time()
            
            results.append({
                'prediction_num': i+1,
                'caption': caption,
                'score': result.get('similarity_score', 0),
                'consistent': result.get('consistent', False),
                'time_taken': end_time - start_time,
                'success': True
            })
            
            print(f"  ✓ Score: {result.get('similarity_score', 0):.3f}, "
                  f"Consistent: {result.get('consistent', False)}, "
                  f"Time: {end_time - start_time:.3f}s")
        
        # Cleanup test images
        for img_path in test_images:
            try:
                Path(img_path).unlink()
            except:
                pass
        
        # Analyze results
        success_rate = sum(1 for r in results if r['success']) / len(results) * 100
        avg_time = sum(r['time_taken'] for r in results) / len(results)
        
        print(f"\n📊 Mock Checker Results:")
        print(f"  Success Rate: {success_rate:.1f}%")
        print(f"  Average Time: {avg_time:.3f}s")
        print(f"  Total Predictions: {len(results)}")
        
        return results
        
    except Exception as e:
        print(f"❌ Mock Checker Test Failed: {e}")
        return []

def test_clip_checker_consecutive():
    """Test CLIP checker for consecutive predictions"""
    print("\n🧪 Testing CLIP Checker - Consecutive Predictions")
    print("-" * 50)
    
    try:
        from clip_checker import ConsistencyChecker
        
        # Use context manager for proper resource management
        with ConsistencyChecker() as checker:
            test_cases = [
                ("a person standing", "Person Image"),
                ("a man walking", "Walking Image"), 
                ("a woman sitting", "Sitting Image"),
                ("a child playing", "Playing Image"),
                ("outdoor scene", "Outdoor Image")
            ]
            
            # Create test images
            test_images = []
            for i, (caption, desc) in enumerate(test_cases):
                img_path = f"clip_test_img_{i+1}.jpg"
                create_test_image(desc, img_path)
                test_images.append(img_path)
            
            # Run consecutive predictions
            results = []
            for i, (img_path, (caption, desc)) in enumerate(zip(test_images, test_cases)):
                print(f"Prediction {i+1}: '{caption}' -> {desc}")
                
                try:
                    start_time = time.time()
                    result = checker.check_consistency(img_path, caption)
                    end_time = time.time()
                    
                    results.append({
                        'prediction_num': i+1,
                        'caption': caption,
                        'score': result.get('similarity_score', 0),
                        'consistent': result.get('consistent', False),
                        'time_taken': end_time - start_time,
                        'success': True,
                        'prediction_count': result.get('prediction_count', 0)
                    })
                    
                    print(f"  ✓ Score: {result.get('similarity_score', 0):.3f}, "
                          f"Consistent: {result.get('consistent', False)}, "
                          f"Time: {end_time - start_time:.3f}s, "
                          f"Count: {result.get('prediction_count', 0)}")
                          
                except Exception as pred_error:
                    print(f"  ❌ Prediction {i+1} failed: {pred_error}")
                    results.append({
                        'prediction_num': i+1,
                        'caption': caption,
                        'score': 0,
                        'consistent': False,
                        'time_taken': 0,
                        'success': False,
                        'error': str(pred_error)
                    })
        
        # Cleanup test images
        for img_path in test_images:
            try:
                Path(img_path).unlink()
            except:
                pass
        
        # Analyze results
        success_rate = sum(1 for r in results if r['success']) / len(results) * 100
        successful_results = [r for r in results if r['success']]
        avg_time = sum(r['time_taken'] for r in successful_results) / len(successful_results) if successful_results else 0
        
        print(f"\n📊 CLIP Checker Results:")
        print(f"  Success Rate: {success_rate:.1f}%")
        print(f"  Average Time: {avg_time:.3f}s")
        print(f"  Total Predictions: {len(results)}")
        print(f"  Successful Predictions: {len(successful_results)}")
        
        return results
        
    except ImportError:
        print("⚠️  CLIP Checker not available (transformers not installed)")
        return []
    except Exception as e:
        print(f"❌ CLIP Checker Test Failed: {e}")
        return []

def test_flask_app_consecutive():
    """Test Flask app consecutive predictions via HTTP"""
    print("\n🧪 Testing Flask App - Consecutive HTTP Requests")
    print("-" * 50)
    
    # Check if Flask app is running
    try:
        response = requests.get("http://localhost:5000", timeout=5)
        if response.status_code != 200:
            print("❌ Flask app not responding correctly")
            return []
    except requests.RequestException:
        print("⚠️  Flask app not running on localhost:5000")
        print("   Start the app with: python app/app_robust.py")
        return []
    
    # Create test images for HTTP upload
    test_cases = [
        ("man standing", "Standing Man"),
        ("person walking", "Walking Person"),
        ("woman sitting", "Sitting Woman")
    ]
    
    results = []
    for i, (caption, desc) in enumerate(test_cases):
        print(f"HTTP Request {i+1}: '{caption}' -> {desc}")
        
        try:
            # Create test image
            img_path = f"http_test_img_{i+1}.jpg"
            create_test_image(desc, img_path, size=(300, 200))
            
            # Upload via HTTP POST
            start_time = time.time()
            
            with open(img_path, 'rb') as img_file:
                files = {'image': (f'test_{i+1}.jpg', img_file, 'image/jpeg')}
                data = {'caption': caption}
                
                response = requests.post(
                    "http://localhost:5000",
                    files=files,
                    data=data,
                    timeout=30
                )
            
            end_time = time.time()
            
            success = response.status_code == 200
            results.append({
                'request_num': i+1,
                'caption': caption,
                'success': success,
                'status_code': response.status_code,
                'time_taken': end_time - start_time,
                'response_size': len(response.content)
            })
            
            print(f"  ✓ Status: {response.status_code}, "
                  f"Time: {end_time - start_time:.3f}s, "
                  f"Size: {len(response.content)} bytes")
            
            # Cleanup
            Path(img_path).unlink()
            
        except Exception as req_error:
            print(f"  ❌ Request {i+1} failed: {req_error}")
            results.append({
                'request_num': i+1,
                'caption': caption,
                'success': False,
                'error': str(req_error),
                'time_taken': 0
            })
    
    # Analyze results
    success_rate = sum(1 for r in results if r['success']) / len(results) * 100
    successful_results = [r for r in results if r['success']]
    avg_time = sum(r['time_taken'] for r in successful_results) / len(successful_results) if successful_results else 0
    
    print(f"\n📊 Flask App Results:")
    print(f"  Success Rate: {success_rate:.1f}%")
    print(f"  Average Time: {avg_time:.3f}s")
    print(f"  Total Requests: {len(results)}")
    
    return results

if __name__ == "__main__":
    print("🚀 Visual Consistency Checker - Consecutive Prediction Test")
    print("=" * 60)
    
    # Test all available checkers
    mock_results = test_mock_checker_consecutive()
    clip_results = test_clip_checker_consecutive()
    flask_results = test_flask_app_consecutive()
    
    print("\n" + "=" * 60)
    print("📋 SUMMARY")
    print("=" * 60)
    
    if mock_results:
        mock_success = sum(1 for r in mock_results if r['success']) / len(mock_results) * 100
        print(f"Mock Checker: {mock_success:.1f}% success rate ({len(mock_results)} predictions)")
    
    if clip_results:
        clip_success = sum(1 for r in clip_results if r['success']) / len(clip_results) * 100
        print(f"CLIP Checker: {clip_success:.1f}% success rate ({len(clip_results)} predictions)")
    
    if flask_results:
        flask_success = sum(1 for r in flask_results if r['success']) / len(flask_results) * 100
        print(f"Flask App: {flask_success:.1f}% success rate ({len(flask_results)} requests)")
    
    # Overall assessment
    all_tests = []
    if mock_results:
        all_tests.extend(mock_results)
    if clip_results:
        all_tests.extend(clip_results)
    if flask_results:
        all_tests.extend(flask_results)
    
    if all_tests:
        overall_success = sum(1 for t in all_tests if t.get('success', False)) / len(all_tests) * 100
        print(f"\n🎯 Overall Success Rate: {overall_success:.1f}%")
        
        if overall_success >= 95:
            print("✅ EXCELLENT: Consecutive predictions work reliably!")
        elif overall_success >= 80:
            print("✓ GOOD: Most consecutive predictions work correctly")
        elif overall_success >= 60:
            print("⚠️ MODERATE: Some issues with consecutive predictions")
        else:
            print("❌ POOR: Significant issues with consecutive predictions")
    else:
        print("❌ No tests could be run")
    
    print("\n💡 To run individual tests:")
    print("   python -c \"from test_consecutive_predictions import test_mock_checker_consecutive; test_mock_checker_consecutive()\"")
    print("   python -c \"from test_consecutive_predictions import test_clip_checker_consecutive; test_clip_checker_consecutive()\"")