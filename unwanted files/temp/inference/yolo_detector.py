"""
YOLO Object Detection Module for Visual Story Consistency Checker

This module provides object detection capabilities using YOLO11n to identify
objects in images and support enhanced consistency scoring.
"""

import os
from typing import List, Dict, Tuple, Optional
from PIL import Image
import torch

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("YOLO not available: ultralytics not installed")


class YOLODetector:
    """YOLO-based object detector for identifying objects in images."""
    
    def __init__(self, model_path: str = None):
        """Initialize YOLO detector.
        
        Args:
            model_path: Path to YOLO model file. If None, uses default yolo11n.pt
        """
        self.model = None
        self.model_loaded = False
        
        if not YOLO_AVAILABLE:
            print("⚠️  YOLO not available - object detection disabled")
            return
            
        try:
            # Default model path
            if model_path is None:
                script_dir = os.path.dirname(os.path.abspath(__file__))
                project_root = os.path.dirname(script_dir)
                model_path = os.path.join(project_root, 'models', 'yolo11n.pt')
            
            if os.path.exists(model_path):
                self.model = YOLO(model_path)
                self.model_loaded = True
                print(f"✅ YOLO11n model loaded from: {model_path}")
            else:
                # Try to download if not found
                print(f"🔄 Model not found at {model_path}, downloading YOLO11n...")
                self.model = YOLO('yolo11n.pt')
                self.model_loaded = True
                print("✅ YOLO11n model downloaded and loaded")
                
        except Exception as e:
            print(f"❌ Failed to load YOLO model: {str(e)}")
            self.model_loaded = False
    
    def detect_objects(self, image_path: str, confidence_threshold: float = 0.5) -> List[Dict]:
        """Detect objects in an image.
        
        Args:
            image_path: Path to the image file
            confidence_threshold: Minimum confidence score for detections
            
        Returns:
            List of detected objects with format:
            [
                {
                    'class': 'person',
                    'confidence': 0.85,
                    'bbox': [x1, y1, x2, y2],
                    'class_id': 0
                },
                ...
            ]
        """
        if not self.model_loaded:
            return []
            
        try:
            # Run inference
            results = self.model(image_path, conf=confidence_threshold, verbose=False)
            
            detections = []
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        # Extract detection information
                        bbox = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        class_name = self.model.names[class_id]
                        
                        detections.append({
                            'class': class_name,
                            'confidence': float(confidence),
                            'bbox': bbox.tolist(),
                            'class_id': class_id
                        })
            
            return detections
            
        except Exception as e:
            print(f"❌ Object detection failed: {str(e)}")
            return []
    
    def get_object_list(self, detections: List[Dict]) -> List[str]:
        """Extract unique object classes from detections.
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            List of unique object class names
        """
        return list(set([det['class'] for det in detections]))
    
    def format_detection_summary(self, detections: List[Dict]) -> str:
        """Create a human-readable summary of detections.
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            Formatted string describing detected objects
        """
        if not detections:
            return "No objects detected"
            
        # Count occurrences of each class
        class_counts = {}
        for det in detections:
            class_name = det['class']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # Format summary
        summary_parts = []
        for class_name, count in class_counts.items():
            if count == 1:
                summary_parts.append(f"1 {class_name}")
            else:
                summary_parts.append(f"{count} {class_name}s")
        
        return "Detected: " + ", ".join(summary_parts)
    
    def is_available(self) -> bool:
        """Check if YOLO detector is available and loaded."""
        return self.model_loaded


def test_yolo_detector():
    """Test function for YOLO detector."""
    print("🧪 Testing YOLO Detector...")
    
    detector = YOLODetector()
    
    if not detector.is_available():
        print("❌ YOLO detector not available")
        return False
    
    # Test with sample image if available
    sample_image_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'images', 'sample_child_park.jpg'
    )
    
    if os.path.exists(sample_image_path):
        print(f"🔍 Testing detection on: {sample_image_path}")
        detections = detector.detect_objects(sample_image_path)
        
        print(f"📊 Found {len(detections)} objects:")
        for det in detections:
            print(f"  - {det['class']}: {det['confidence']:.2f} confidence")
        
        print(f"📝 Summary: {detector.format_detection_summary(detections)}")
        return True
    else:
        print("ℹ️  No sample image found for testing")
        return True


if __name__ == "__main__":
    test_yolo_detector()