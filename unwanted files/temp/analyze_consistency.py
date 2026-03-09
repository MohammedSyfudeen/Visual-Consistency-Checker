#!/usr/bin/env python3
"""
Simple Image-Text Consistency Analysis Script

A simple script to test image-text consistency using available checkers.
"""

import os
import sys
from pathlib import Path
import time

# Add inference modules to path
sys.path.append(str(Path(__file__).resolve().parent / 'inference'))

def test_image_text_consistency(image_path: str, text_description: str):
    """Test image-text consistency using available checker."""
    
    print(f"🔍 Analyzing Image-Text Consistency")
    print("=" * 50)
    print(f"🖼️  Image: {Path(image_path).name}")
    print(f"📝 Text: '{text_description}'")
    print("-" * 50)
    
    start_time = time.time()
    
    # Try to use the best available checker
    checker = None
    checker_type = "None"
    
    # Try CLIP first
    try:
        from clip_checker import ConsistencyChecker
        checker = ConsistencyChecker()
        checker_type = "CLIP"
        print("✅ Using CLIP model for analysis")
    except Exception as e:
        print(f"⚠️  CLIP not available: {e}")
        
        # Fallback to Mock checker
        try:
            from mock_checker import MockConsistencyChecker
            checker = MockConsistencyChecker()
            checker_type = "Mock"
            print("✅ Using Mock checker for analysis")
        except Exception as e:
            print(f"❌ Mock checker failed: {e}")
            return None
    
    if not checker:
        print("❌ No consistency checker available!")
        return None
    
    # Perform consistency check
    try:
        result = checker.check_consistency(image_path, text_description)
        processing_time = time.time() - start_time
        
        # Display results
        print(f"\n📊 ANALYSIS RESULTS ({checker_type})")
        print("=" * 50)
        print(f"✅ Consistent: {result.get('consistent', False)}")
        print(f"📊 Similarity Score: {result.get('similarity_score', 0.0):.3f}")
        print(f"🎯 Confidence: {result.get('confidence', 'Unknown')}")
        print(f"💭 Explanation: {result.get('explanation', 'No explanation provided')}")
        print(f"⏱️  Processing Time: {processing_time:.2f}s")
        
        # Cleanup if available
        if hasattr(checker, 'cleanup_resources'):
            checker.cleanup_resources()
            print("🧹 Resources cleaned up")
        
        return result
        
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        return None

def test_with_yolo_detection(image_path: str):
    """Test YOLO object detection on an image."""
    
    print(f"\n🔍 YOLO Object Detection Test")
    print("=" * 50)
    
    try:
        from yolo_detector import YOLODetector
        detector = YOLODetector()
        
        if not detector.is_available():
            print("❌ YOLO detector not available")
            return None
            
        print("✅ YOLO detector loaded successfully")
        
        # Detect objects
        detections = detector.detect_objects(image_path)
        
        if detections:
            print(f"📊 Found {len(detections)} objects:")
            for det in detections:
                print(f"   • {det['class']}: {det['confidence']:.2f} confidence")
            
            print(f"\n📝 Summary: {detector.format_detection_summary(detections)}")
            return detections
        else:
            print("🔍 No objects detected in the image")
            return []
            
    except Exception as e:
        print(f"⚠️  YOLO detection failed: {e}")
        return None

def interactive_test():
    """Interactive testing mode."""
    
    print("🚀 Interactive Image-Text Consistency Analyzer")
    print("=" * 60)
    
    while True:
        print("\n📋 Choose an option:")
        print("1. Test with custom image and text")
        print("2. Test with sample cases")
        print("3. Test YOLO object detection only")
        print("4. Exit")
        
        choice = input("\n👉 Enter your choice (1-4): ").strip()
        
        if choice == '1':
            image_path = input("🖼️  Enter image path: ").strip()
            if not os.path.exists(image_path):
                print("❌ Image file not found!")
                continue
                
            text_description = input("📝 Enter text description: ").strip()
            if not text_description:
                print("❌ Text description cannot be empty!")
                continue
            
            test_image_text_consistency(image_path, text_description)
            
        elif choice == '2':
            # Sample test cases
            base_dir = Path(__file__).parent / 'data' / 'images'
            sample_cases = [
                (str(base_dir / "sample_child_park.jpg"), "A child playing with a red ball in a park"),
                (str(base_dir / "sample_dog_beach.jpg"), "A golden retriever running on the beach"),
                (str(base_dir / "sample_city_night.jpg"), "A busy city street at night"),
                (str(base_dir / "sample_child_park.jpg"), "A dog running on the beach"),  # Inconsistent
            ]
            
            print(f"\n🧪 Running {len(sample_cases)} sample test cases...")
            
            for i, (img_path, text) in enumerate(sample_cases, 1):
                print(f"\n{'='*20} Test Case {i} {'='*20}")
                if os.path.exists(img_path):
                    test_image_text_consistency(img_path, text)
                else:
                    print(f"⚠️  Sample image not found: {img_path}")
                    # Try with any image in current directory
                    current_dir = Path('.')
                    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                        test_files = list(current_dir.glob(f"*{ext}"))
                        if test_files:
                            print(f"📷 Using test image: {test_files[0]}")
                            test_image_text_consistency(str(test_files[0]), text)
                            break
                    else:
                        print("📝 Testing with text-only analysis...")
                        
        elif choice == '3':
            image_path = input("🖼️  Enter image path for YOLO detection: ").strip()
            if not os.path.exists(image_path):
                print("❌ Image file not found!")
                continue
                
            test_with_yolo_detection(image_path)
            
        elif choice == '4':
            print("👋 Goodbye!")
            break
            
        else:
            print("❌ Invalid choice! Please enter 1, 2, 3, or 4.")

def main():
    """Main function."""
    
    if len(sys.argv) == 3:
        # Command line mode
        image_path = sys.argv[1]
        text_description = sys.argv[2]
        
        if not os.path.exists(image_path):
            print(f"❌ Error: Image file '{image_path}' not found!")
            return
            
        test_image_text_consistency(image_path, text_description)
        
    elif len(sys.argv) == 1:
        # Interactive mode
        interactive_test()
        
    else:
        print("Usage:")
        print("  python analyze_consistency.py <image_path> <text_description>")
        print("  python analyze_consistency.py  (for interactive mode)")
        print("\nExamples:")
        print("  python analyze_consistency.py photo.jpg \"A person standing in a park\"")
        print("  python analyze_consistency.py")

if __name__ == "__main__":
    main()