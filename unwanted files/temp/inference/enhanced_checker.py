"""
Enhanced Visual Story Consistency Checker

This module combines CLIP-based similarity with YOLO object detection
to provide more accurate and detailed consistency analysis.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__)))

from clip_checker import ConsistencyChecker as CLIPChecker
from yolo_detector import YOLODetector
from typing import Dict, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedConsistencyChecker:
    """Enhanced consistency checker using both CLIP and YOLO"""
    
    def __init__(self):
        """Initialize both CLIP and YOLO components"""
        try:
            self.clip_checker = CLIPChecker()
            self.clip_available = True
            logger.info("CLIP checker initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize CLIP checker: {e}")
            self.clip_checker = None
            self.clip_available = False
        
        try:
            self.yolo_detector = YOLODetector()
            self.yolo_available = True
            logger.info("YOLO detector initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize YOLO detector: {e}")
            self.yolo_detector = None
            self.yolo_available = False
    
    def check_consistency(self, image_path: str, caption: str) -> Dict[str, Any]:
        """
        Enhanced consistency check using both CLIP and YOLO
        
        Args:
            image_path: Path to image file
            caption: Text caption to check
            
        Returns:
            Dictionary with comprehensive consistency analysis
        """
        result = {
            'clip_available': self.clip_available,
            'yolo_available': self.yolo_available,
            'clip_score': 0.0,
            'object_match_score': 0.0,
            'final_score': 0.0,
            'confidence': 'Unknown',
            'explanation': 'Analysis failed',
            'detected_objects': [],
            'recommendations': []
        }
        
        # CLIP-based semantic similarity
        if self.clip_available:
            try:
                clip_result = self.clip_checker.check_consistency(image_path, caption)
                result['clip_score'] = clip_result['score']
                result['clip_explanation'] = clip_result['explanation']
                result['clip_confidence'] = clip_result['confidence']
            except Exception as e:
                logger.error(f"CLIP analysis failed: {e}")
                result['clip_score'] = 0.0
        
        # YOLO-based object detection
        if self.yolo_available:
            try:
                object_match = self.yolo_detector.check_caption_object_match(image_path, caption)
                detection_summary = self.yolo_detector.get_detected_objects_summary(image_path)
                
                result['object_match_score'] = object_match['match_score']
                result['object_explanation'] = object_match['explanation']
                result['detected_objects'] = object_match['detected_objects']
                result['detection_summary'] = object_match['detection_summary']
                
            except Exception as e:
                logger.error(f"YOLO analysis failed: {e}")
                result['object_match_score'] = 0.0
        
        # Combine scores for final assessment
        clip_weight = 0.7
        object_weight = 0.3
        
        if self.clip_available and self.yolo_available:
            # Full enhanced mode
            result['final_score'] = (clip_weight * result['clip_score'] + 
                                   object_weight * result['object_match_score'])
            result['mode'] = 'Enhanced (CLIP + YOLO)'
            
        elif self.clip_available:
            # CLIP-only mode
            result['final_score'] = result['clip_score']
            result['mode'] = 'CLIP Only'
            
        elif self.yolo_available:
            # YOLO-only mode (less reliable for semantic similarity)
            result['final_score'] = result['object_match_score'] * 0.6  # Reduced confidence
            result['mode'] = 'YOLO Only (Limited)'
            
        else:
            # Fallback mode
            result['final_score'] = 0.0
            result['mode'] = 'Fallback'
        
        # Generate comprehensive explanation
        self._generate_explanation(result)
        
        # Generate recommendations
        self._generate_recommendations(result, caption)
        
        return result
    
    def _generate_explanation(self, result: Dict[str, Any]):
        """Generate comprehensive explanation based on all available data"""
        
        final_score = result['final_score']
        
        # Determine overall consistency
        if final_score >= 0.28:
            result['consistency'] = 'High'
            result['confidence'] = 'High' 
            base_explanation = "Strong consistency between image and caption"
        elif final_score >= 0.20:
            result['consistency'] = 'Good'
            result['confidence'] = 'Medium-High'
            base_explanation = "Good consistency between image and caption"
        elif final_score >= 0.15:
            result['consistency'] = 'Moderate'
            result['confidence'] = 'Medium'
            base_explanation = "Moderate consistency between image and caption"
        elif final_score >= 0.10:
            result['consistency'] = 'Low'
            result['confidence'] = 'Low'
            base_explanation = "Low consistency between image and caption"
        else:
            result['consistency'] = 'Very Low'
            result['confidence'] = 'Very Low'
            base_explanation = "Very low consistency between image and caption"
        
        # Add detailed breakdown
        explanation_parts = [base_explanation]
        
        if result.get('clip_available') and result.get('yolo_available'):
            explanation_parts.append(f"Semantic similarity: {result['clip_score']:.3f}")
            explanation_parts.append(f"Object match: {result['object_match_score']:.3f}")
            
            if result.get('detected_objects'):
                objects_str = ', '.join(result['detected_objects'][:3])
                explanation_parts.append(f"Detected objects: {objects_str}")
        
        elif result.get('clip_available'):
            explanation_parts.append(f"Based on semantic analysis (score: {result['clip_score']:.3f})")
        
        elif result.get('yolo_available'):
            explanation_parts.append(f"Based on object detection only (limited accuracy)")
        
        result['explanation'] = '. '.join(explanation_parts)
    
    def _generate_recommendations(self, result: Dict[str, Any], caption: str):
        """Generate recommendations for improving consistency"""
        recommendations = []
        
        final_score = result['final_score']
        
        if final_score < 0.20:  # Low consistency
            if result.get('detected_objects'):
                detected = result['detected_objects']
                recommendations.append(f"Try mentioning detected objects: {', '.join(detected[:3])}")
            
            if 'person' in result.get('detected_objects', []) and 'person' not in caption.lower() and 'man' not in caption.lower() and 'woman' not in caption.lower():
                recommendations.append("Consider mentioning the person in the image")
            
            recommendations.append("Try being more specific about what's visible in the image")
            recommendations.append("Include key visual elements like objects, actions, or settings")
        
        elif final_score < 0.25:  # Moderate consistency
            recommendations.append("Good match! Try adding more specific details to improve accuracy")
            if result.get('detected_objects'):
                recommendations.append("Consider mentioning additional visible objects for better consistency")
        
        else:  # High consistency
            recommendations.append("Excellent consistency! Caption accurately describes the image")
        
        result['recommendations'] = recommendations


def test_enhanced_checker():
    """Test function for enhanced consistency checker"""
    checker = EnhancedConsistencyChecker()
    
    # Test with sample images if available
    import os
    sample_dir = "data/images"
    if os.path.exists(sample_dir):
        for filename in os.listdir(sample_dir):
            if filename.endswith(('.jpg', '.jpeg', '.png')):
                image_path = os.path.join(sample_dir, filename)
                print(f"\n=== Testing {filename} ===")
                
                test_captions = [
                    "a person standing",
                    "a man in the park", 
                    "children playing outside",
                    "a dog on the beach"
                ]
                
                for caption in test_captions:
                    result = checker.check_consistency(image_path, caption)
                    print(f"\nCaption: '{caption}'")
                    print(f"Score: {result['final_score']:.3f} ({result['consistency']})")
                    print(f"Mode: {result['mode']}")
                    print(f"Explanation: {result['explanation']}")
                    if result['recommendations']:
                        print(f"Recommendations: {result['recommendations'][0]}")


if __name__ == "__main__":
    test_enhanced_checker()