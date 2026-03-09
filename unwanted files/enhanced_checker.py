#!/usr/bin/env python3
"""
Enhanced Consistency Checker with YOLO Integration

This combines CLIP, YOLO object detection, and learned patterns for maximum accuracy.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'inference'))

from typing import Dict, Any, List
import logging
import numpy as np

try:
    from clip_checker import ConsistencyChecker as CLIPChecker
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False

try:
    from yolo_detector import YOLODetector
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

from mock_checker import MockConsistencyChecker

logger = logging.getLogger(__name__)

class EnhancedConsistencyChecker:
    """Multi-modal consistency checker combining CLIP, YOLO, and learned patterns"""
    
    def __init__(self, use_clip: bool = True, use_yolo: bool = True):
        """Initialize enhanced checker"""
        self.use_clip = use_clip and CLIP_AVAILABLE
        self.use_yolo = use_yolo and YOLO_AVAILABLE
        
        # Initialize components
        self.clip_checker = None
        self.yolo_detector = None
        self.mock_checker = MockConsistencyChecker()
        
        if self.use_clip:
            try:
                self.clip_checker = CLIPChecker()
                logger.info("CLIP checker initialized")
            except Exception as e:
                logger.error(f"CLIP initialization failed: {e}")
                self.use_clip = False
        
        if self.use_yolo:
            try:
                self.yolo_detector = YOLODetector()
                if self.yolo_detector.is_available():
                    logger.info("YOLO detector initialized")
                else:
                    self.use_yolo = False
            except Exception as e:
                logger.error(f"YOLO initialization failed: {e}")
                self.use_yolo = False
        
        # Fallback to mock if nothing else available
        if not self.use_clip and not self.use_yolo:
            logger.info("Using mock checker as fallback")
    
    def analyze_objects(self, image_path: str, caption: str) -> Dict[str, Any]:
        """Analyze objects in image and compare with caption"""
        if not self.use_yolo:
            return {"objects": [], "object_matches": [], "object_score": 0.0}
        
        # Detect objects
        detections = self.yolo_detector.detect_objects(image_path, confidence_threshold=0.3)
        detected_objects = [det['class'] for det in detections]
        
        # Find matches between detected objects and caption
        caption_lower = caption.lower()
        object_matches = []
        
        for obj in detected_objects:
            if obj.lower() in caption_lower:
                object_matches.append(obj)
                
        # Calculate object consistency score
        if detected_objects:
            object_score = len(object_matches) / len(detected_objects)
        else:
            object_score = 0.5  # Neutral if no objects detected
            
        return {
            "objects": detected_objects,
            "object_matches": object_matches,
            "object_score": object_score,
            "detection_summary": self.yolo_detector.format_detection_summary(detections) if detections else "No objects detected"
        }
    
    def get_semantic_similarity(self, image_path: str, caption: str) -> Dict[str, Any]:
        """Get semantic similarity using CLIP"""
        if not self.use_clip:
            return {"semantic_score": 0.0, "clip_available": False}
        
        try:
            result = self.clip_checker.check_consistency(image_path, caption)
            return {
                "semantic_score": result['similarity_score'],
                "clip_confidence": result['confidence'],
                "clip_available": True
            }
        except Exception as e:
            logger.error(f"CLIP analysis failed: {e}")
            return {"semantic_score": 0.0, "clip_available": False}
    
    def get_mock_analysis(self, image_path: str, caption: str) -> Dict[str, Any]:
        """Get mock checker analysis for comparison"""
        result = self.mock_checker.check_consistency(image_path, caption)
        return {
            "mock_score": result['similarity_score'],
            "mock_confidence": result['confidence']
        }
    
    def compute_combined_score(self, semantic_score: float, object_score: float, 
                             mock_score: float, weights: Dict[str, float] = None) -> float:
        """Combine different scores into final consistency score"""
        
        if weights is None:
            # Default weights based on availability and reliability
            weights = {
                "semantic": 0.6 if self.use_clip else 0.0,
                "object": 0.3 if self.use_yolo else 0.0,
                "mock": 0.4 if not self.use_clip else 0.1
            }
            
            # Normalize weights
            total_weight = sum(weights.values())
            if total_weight > 0:
                weights = {k: v/total_weight for k, v in weights.items()}
        
        # Combine scores
        combined_score = (
            weights.get("semantic", 0) * semantic_score +
            weights.get("object", 0) * object_score +
            weights.get("mock", 0) * mock_score
        )
        
        return min(max(combined_score, 0.0), 1.0)
    
    def check_consistency(self, image_path: str, caption: str, 
                         threshold: float = 0.30) -> Dict[str, Any]:
        """Enhanced consistency checking with multi-modal analysis"""
        
        # Get all analyses
        object_analysis = self.analyze_objects(image_path, caption)
        semantic_analysis = self.get_semantic_similarity(image_path, caption)
        mock_analysis = self.get_mock_analysis(image_path, caption)
        
        # Compute combined score
        combined_score = self.compute_combined_score(
            semantic_analysis.get("semantic_score", 0.0),
            object_analysis.get("object_score", 0.0),
            mock_analysis.get("mock_score", 0.0)
        )
        
        # Determine consistency
        is_consistent = combined_score >= threshold
        
        # Generate detailed explanation
        explanation_parts = []
        
        if self.use_clip and semantic_analysis.get("clip_available"):
            explanation_parts.append(f"Semantic similarity: {semantic_analysis['semantic_score']:.3f}")
        
        if self.use_yolo and object_analysis["objects"]:
            objects_str = ", ".join(object_analysis["objects"])
            matches_str = ", ".join(object_analysis["object_matches"]) if object_analysis["object_matches"] else "none"
            explanation_parts.append(f"Objects detected: {objects_str}")
            explanation_parts.append(f"Object matches: {matches_str}")
        
        explanation_parts.append(f"Combined analysis score: {combined_score:.3f}")
        
        # Determine confidence level
        if combined_score >= 0.8:
            confidence = "Very High"
            explanation_base = "Excellent consistency across all analysis methods"
        elif combined_score >= 0.6:
            confidence = "High"
            explanation_base = "Strong consistency detected"
        elif combined_score >= 0.4:
            confidence = "Medium"
            explanation_base = "Moderate consistency found"
        elif combined_score >= 0.2:
            confidence = "Low"
            explanation_base = "Limited consistency detected"
        else:
            confidence = "Very Low"
            explanation_base = "Poor consistency across analysis methods"
        
        explanation = f"{explanation_base}. {' | '.join(explanation_parts)} (Enhanced Multi-Modal)"
        
        return {
            "consistent": is_consistent,
            "similarity_score": round(combined_score, 3),
            "confidence": confidence,
            "explanation": explanation,
            "threshold_used": threshold,
            "analysis_details": {
                "semantic": semantic_analysis,
                "objects": object_analysis,
                "mock": mock_analysis
            },
            "methods_used": {
                "clip": self.use_clip,
                "yolo": self.use_yolo,
                "mock": True
            }
        }

def demo_enhanced_checker():
    """Demonstrate the enhanced checker capabilities"""
    print("🚀 Enhanced Multi-Modal Consistency Checker Demo")
    print("=" * 60)
    
    checker = EnhancedConsistencyChecker()
    
    # Test cases
    test_cases = [
        ("data/images/sample_child_park.jpg", "A child playing with a ball in a park"),
        ("data/images/sample_dog_beach.jpg", "A dog running on the beach"),
        ("data/images/sample_dog_beach.jpg", "A man standing in an office"),  # Mismatch
        ("data/images/sample_city_night.jpg", "A busy city street at night")
    ]
    
    for i, (image_path, caption) in enumerate(test_cases, 1):
        print(f"\n📋 Test Case {i}:")
        print(f"   Image: {Path(image_path).name}")
        print(f"   Caption: '{caption}'")
        
        try:
            result = checker.check_consistency(image_path, caption)
            
            print(f"   Score: {result['similarity_score']:.3f}")
            print(f"   Consistent: {'✅' if result['consistent'] else '❌'}")
            print(f"   Confidence: {result['confidence']}")
            print(f"   Methods: CLIP={result['methods_used']['clip']}, YOLO={result['methods_used']['yolo']}")
            
            # Show detailed analysis
            details = result['analysis_details']
            if details['semantic'].get('clip_available'):
                print(f"   CLIP Score: {details['semantic']['semantic_score']:.3f}")
            if details['objects']['objects']:
                print(f"   Objects: {', '.join(details['objects']['objects'])}")
                print(f"   Matches: {', '.join(details['objects']['object_matches']) if details['objects']['object_matches'] else 'none'}")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    print(f"\n📊 System Status:")
    print(f"   CLIP Available: {'✅' if checker.use_clip else '❌'}")
    print(f"   YOLO Available: {'✅' if checker.use_yolo else '❌'}")
    print(f"   Mock Fallback: ✅")

if __name__ == "__main__":
    demo_enhanced_checker()