#!/usr/bin/env python3
"""
YOLO Model Usage Example for Visual Consistency Checker

This script demonstrates how to use the YOLO11n model for object detection
and integrate it with your consistency checking pipeline.
"""

import os
import sys
from pathlib import Path

# Add inference module to path
sys.path.append(str(Path(__file__).resolve().parent / 'inference'))

def demonstrate_yolo_usage():
    """Demonstrate YOLO model usage with different images"""
    print("🎯 YOLO Model Demonstration")
    print("=" * 50)
    
    from inference.yolo_detector import YOLODetector
    
    # Initialize YOLO detector
    detector = YOLODetector()
    
    if not detector.is_available():
        print("❌ YOLO detector not available")
        return
    
    print(f"✅ YOLO11n model loaded successfully!")
    print(f"📍 Model location: {Path(__file__).parent / 'models' / 'yolo11n.pt'}")
    
    # Test with available sample images
    data_dir = Path(__file__).parent / 'data' / 'images'
    sample_images = list(data_dir.glob('*.jpg')) + list(data_dir.glob('*.png'))
    
    if not sample_images:
        print("ℹ️  No sample images found in data/images directory")
        return
    
    print(f"\n🔍 Testing object detection on {len(sample_images)} images:")
    print("-" * 30)
    
    for image_path in sample_images[:3]:  # Test first 3 images
        print(f"\n📸 Analyzing: {image_path.name}")
        
        # Detect objects
        detections = detector.detect_objects(str(image_path), confidence_threshold=0.3)
        
        if detections:
            print(f"   Found {len(detections)} objects:")
            for det in detections:
                print(f"   • {det['class']}: {det['confidence']:.2f} confidence")
                
            # Show summary
            summary = detector.format_detection_summary(detections)
            print(f"   📝 {summary}")
            
            # Get object list for consistency checking
            objects = detector.get_object_list(detections)
            print(f"   🏷️  Object classes: {', '.join(objects)}")
        else:
            print("   ❌ No objects detected")

def integration_example():
    """Show how to integrate YOLO with consistency checking"""
    print("\n" + "=" * 50)
    print("🔗 Integration with Consistency Checking")
    print("=" * 50)
    
    from inference.yolo_detector import YOLODetector
    from inference.mock_checker import MockConsistencyChecker
    
    # Initialize both systems
    yolo_detector = YOLODetector()
    consistency_checker = MockConsistencyChecker()
    
    if not yolo_detector.is_available():
        print("❌ YOLO not available for integration demo")
        return
    
    # Example enhanced consistency check
    def enhanced_consistency_check(image_path: str, caption: str):
        """Enhanced consistency check using YOLO + semantic similarity"""
        
        # 1. Detect objects in image
        detections = yolo_detector.detect_objects(image_path, confidence_threshold=0.3)
        detected_objects = yolo_detector.get_object_list(detections)
        
        # 2. Check semantic consistency
        consistency_result = consistency_checker.check_consistency(image_path, caption)
        
        # 3. Enhance with object detection
        caption_lower = caption.lower()
        object_matches = []
        
        for obj in detected_objects:
            if obj.lower() in caption_lower:
                object_matches.append(obj)
        
        # 4. Calculate enhanced score
        base_score = consistency_result['similarity_score']
        object_bonus = len(object_matches) * 0.1  # Bonus for matching objects
        enhanced_score = min(base_score + object_bonus, 1.0)
        
        return {
            'base_consistency': consistency_result,
            'detected_objects': detected_objects,
            'object_matches': object_matches,
            'enhanced_score': enhanced_score,
            'object_detection_summary': yolo_detector.format_detection_summary(detections)
        }
    
    # Test enhanced checking
    data_dir = Path(__file__).parent / 'data' / 'images'
    sample_images = list(data_dir.glob('*.jpg'))
    
    if sample_images:
        test_image = sample_images[0]
        test_caption = "A child playing with a frisbee in the park"
        
        print(f"\n🧪 Enhanced Consistency Test:")
        print(f"   Image: {test_image.name}")
        print(f"   Caption: '{test_caption}'")
        
        result = enhanced_consistency_check(str(test_image), test_caption)
        
        print(f"\n📊 Results:")
        print(f"   Base Score: {result['base_consistency']['similarity_score']:.3f}")
        print(f"   Enhanced Score: {result['enhanced_score']:.3f}")
        print(f"   {result['object_detection_summary']}")
        print(f"   Object Matches: {result['object_matches'] or 'None'}")
        
        if result['enhanced_score'] > result['base_consistency']['similarity_score']:
            print("   ✅ Object detection improved consistency score!")
        else:
            print("   ℹ️  No object detection bonus applied")

def yolo_model_info():
    """Display information about the YOLO model"""
    print("\n" + "=" * 50)
    print("📋 YOLO Model Information")
    print("=" * 50)
    
    model_path = Path(__file__).parent / 'models' / 'yolo11n.pt'
    
    print(f"Model Path: {model_path}")
    print(f"Model Exists: {'✅ Yes' if model_path.exists() else '❌ No'}")
    
    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"Model Size: {size_mb:.1f} MB")
    
    print(f"Model Type: YOLO11n (Nano version)")
    print(f"Framework: Ultralytics")
    print(f"Classes: 80 COCO classes")
    
    # Show COCO classes
    coco_classes = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
        'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
        'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
        'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
        'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
        'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
        'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
        'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
    ]
    
    print(f"\n🏷️  Detectable Objects ({len(coco_classes)} classes):")
    for i, cls in enumerate(coco_classes):
        if i % 8 == 0:
            print()
        print(f"{cls:12}", end=" ")
    print("\n")

if __name__ == "__main__":
    print("🚀 YOLO Model Usage Guide")
    print("Visual Consistency Checker Integration")
    
    yolo_model_info()
    demonstrate_yolo_usage()
    integration_example()
    
    print("\n" + "=" * 50)
    print("💡 Usage Tips:")
    print("1. YOLO model is located at: models/yolo11n.pt")
    print("2. Use YOLODetector class for object detection")
    print("3. Integrate with consistency checking for enhanced accuracy")
    print("4. Adjust confidence_threshold (0.3-0.7) based on needs")
    print("5. Model detects 80 different object classes from COCO dataset")