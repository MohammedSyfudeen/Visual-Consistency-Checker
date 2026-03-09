#!/usr/bin/env python3
"""
Multi-Modal Image-Text Consistency Analyzer

A comprehensive system that combines CLIP, YOLO, and Enhanced Mock checking
to provide accurate and robust image-text consistency analysis.
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import logging
import time

# Add inference modules to path
sys.path.append(str(Path(__file__).resolve().parent / 'inference'))

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MultiModalAnalyzer:
    """
    Multi-modal analyzer combining CLIP, YOLO, and Mock checking for robust
    image-text consistency analysis.
    """
    
    def __init__(self, prefer_clip: bool = True, use_yolo: bool = True):
        """
        Initialize the multi-modal analyzer.
        
        Args:
            prefer_clip: Whether to prefer CLIP over mock checker when available
            use_yolo: Whether to include YOLO object detection in analysis
        """
        self.prefer_clip = prefer_clip
        self.use_yolo = use_yolo
        
        # Initialize checkers
        self.clip_checker = None
        self.mock_checker = None
        self.yolo_detector = None
        
        self._initialize_checkers()
        
    def _initialize_checkers(self):
        """Initialize available checkers based on dependencies."""
        logger.info("🚀 Initializing Multi-Modal Analyzer...")
        
        # Initialize CLIP checker
        try:
            from clip_checker import ConsistencyChecker
            self.clip_checker = ConsistencyChecker()
            logger.info("✅ CLIP checker initialized successfully")
        except Exception as e:
            logger.warning(f"⚠️  CLIP checker not available: {e}")
            self.clip_checker = None
        
        # Initialize Mock checker (always available)
        try:
            from mock_checker import MockConsistencyChecker
            self.mock_checker = MockConsistencyChecker()
            logger.info("✅ Mock checker initialized successfully")
        except Exception as e:
            logger.error(f"❌ Mock checker failed to initialize: {e}")
            self.mock_checker = None
        
        # Initialize YOLO detector if requested
        if self.use_yolo:
            try:
                from yolo_detector import YOLODetector
                self.yolo_detector = YOLODetector()
                if self.yolo_detector.is_available():
                    logger.info("✅ YOLO detector initialized successfully")
                else:
                    logger.warning("⚠️  YOLO detector not available")
                    self.yolo_detector = None
            except Exception as e:
                logger.warning(f"⚠️  YOLO detector failed to initialize: {e}")
                self.yolo_detector = None
        
        # Report initialization status
        available_checkers = []
        if self.clip_checker:
            available_checkers.append("CLIP")
        if self.mock_checker:
            available_checkers.append("Mock")
        if self.yolo_detector:
            available_checkers.append("YOLO")
            
        logger.info(f"📊 Available checkers: {', '.join(available_checkers)}")
    
    def analyze_image_text_consistency(
        self, 
        image_path: str, 
        text_description: str,
        detailed_analysis: bool = True
    ) -> Dict[str, Any]:
        """
        Perform comprehensive image-text consistency analysis.
        
        Args:
            image_path: Path to the image file
            text_description: Text description to compare with image
            detailed_analysis: Whether to include detailed analysis results
            
        Returns:
            Comprehensive analysis result dictionary
        """
        start_time = time.time()
        
        logger.info(f"🔍 Analyzing consistency for: {Path(image_path).name}")
        logger.info(f"📝 Text: '{text_description}'")
        
        # Initialize result structure
        result = {
            'image_path': image_path,
            'text_description': text_description,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'processing_time': 0.0,
            'primary_result': {},
            'detailed_analysis': {},
            'recommendations': [],
            'confidence_level': 'Unknown'
        }
        
        try:
            # Perform primary consistency check
            primary_result = self._get_primary_consistency_result(image_path, text_description)
            result['primary_result'] = primary_result
            
            # Perform detailed analysis if requested
            if detailed_analysis:
                detailed = self._perform_detailed_analysis(image_path, text_description)
                result['detailed_analysis'] = detailed
                
                # Generate enhanced recommendations
                result['recommendations'] = self._generate_recommendations(
                    primary_result, detailed, text_description
                )
                
                # Determine overall confidence
                result['confidence_level'] = self._determine_confidence_level(primary_result, detailed)
            
            # Calculate processing time
            result['processing_time'] = round(time.time() - start_time, 2)
            
            logger.info(f"✅ Analysis completed in {result['processing_time']}s")
            return result
            
        except Exception as e:
            logger.error(f"❌ Analysis failed: {e}")
            result['error'] = str(e)
            result['processing_time'] = round(time.time() - start_time, 2)
            return result
    
    def _get_primary_consistency_result(self, image_path: str, text_description: str) -> Dict[str, Any]:
        """Get primary consistency result using the best available checker."""
        
        # Prefer CLIP if available and preferred
        if self.clip_checker and self.prefer_clip:
            try:
                logger.info("🧠 Using CLIP for primary analysis")
                result = self.clip_checker.check_consistency(image_path, text_description)
                result['method'] = 'CLIP'
                return result
            except Exception as e:
                logger.warning(f"⚠️  CLIP analysis failed, falling back to mock: {e}")
        
        # Use mock checker as fallback
        if self.mock_checker:
            logger.info("🎭 Using Mock checker for primary analysis")
            result = self.mock_checker.check_consistency(image_path, text_description)
            result['method'] = 'Mock'
            return result
        
        # No checker available
        return {
            'consistent': False,
            'similarity_score': 0.0,
            'confidence': 'Error',
            'explanation': 'No consistency checker available',
            'method': 'None'
        }
    
    def _perform_detailed_analysis(self, image_path: str, text_description: str) -> Dict[str, Any]:
        """Perform detailed multi-modal analysis."""
        detailed = {
            'clip_analysis': None,
            'mock_analysis': None,
            'yolo_detection': None,
            'object_text_alignment': None,
            'multi_modal_score': None
        }
        
        # CLIP Analysis
        if self.clip_checker:
            try:
                clip_result = self.clip_checker.check_consistency(image_path, text_description)
                detailed['clip_analysis'] = clip_result
                logger.info(f"🧠 CLIP Score: {clip_result.get('similarity_score', 0):.3f}")
            except Exception as e:
                logger.warning(f"⚠️  CLIP detailed analysis failed: {e}")
        
        # Mock Analysis (for comparison)
        if self.mock_checker and not (self.clip_checker and self.prefer_clip):
            try:
                mock_result = self.mock_checker.check_consistency(image_path, text_description)
                detailed['mock_analysis'] = mock_result
                logger.info(f"🎭 Mock Score: {mock_result.get('similarity_score', 0):.3f}")
            except Exception as e:
                logger.warning(f"⚠️  Mock detailed analysis failed: {e}")
        
        # YOLO Object Detection
        if self.yolo_detector:
            try:
                detections = self.yolo_detector.detect_objects(image_path)
                detailed['yolo_detection'] = {
                    'objects_detected': self.yolo_detector.get_object_list(detections),
                    'detection_count': len(detections),
                    'detection_summary': self.yolo_detector.format_detection_summary(detections),
                    'raw_detections': detections
                }
                logger.info(f"🔍 YOLO detected: {len(detections)} objects")
                
                # Analyze object-text alignment
                detailed['object_text_alignment'] = self._analyze_object_text_alignment(
                    detections, text_description
                )
                
            except Exception as e:
                logger.warning(f"⚠️  YOLO analysis failed: {e}")
        
        # Calculate multi-modal score if multiple methods available
        detailed['multi_modal_score'] = self._calculate_multi_modal_score(detailed)
        
        return detailed
    
    def _analyze_object_text_alignment(self, detections: List[Dict], text_description: str) -> Dict[str, Any]:
        """Analyze alignment between detected objects and text description."""
        if not detections:
            return {'alignment_score': 0.0, 'matched_objects': [], 'explanation': 'No objects detected'}
        
        detected_objects = [det['class'] for det in detections]
        text_lower = text_description.lower()
        
        # Find matches between detected objects and text
        matched_objects = []
        for obj in detected_objects:
            if obj.lower() in text_lower or any(synonym in text_lower for synonym in self._get_synonyms(obj)):
                matched_objects.append(obj)
        
        # Calculate alignment score
        alignment_score = len(matched_objects) / len(detected_objects) if detected_objects else 0.0
        
        return {
            'alignment_score': round(alignment_score, 3),
            'matched_objects': matched_objects,
            'unmatched_objects': [obj for obj in detected_objects if obj not in matched_objects],
            'total_detected': len(detected_objects),
            'explanation': f"Found {len(matched_objects)}/{len(detected_objects)} objects mentioned in text"
        }
    
    def _get_synonyms(self, object_name: str) -> List[str]:
        """Get common synonyms for object names."""
        synonyms = {
            'person': ['human', 'man', 'woman', 'people', 'individual', 'guy', 'girl'],
            'car': ['vehicle', 'automobile', 'auto'],
            'dog': ['puppy', 'canine', 'pet'],
            'cat': ['kitten', 'feline', 'pet'],
            'chair': ['seat'],
            'bottle': ['container'],
            'cup': ['mug', 'glass'],
            'book': ['novel', 'magazine', 'publication']
        }
        return synonyms.get(object_name.lower(), [])
    
    def _calculate_multi_modal_score(self, detailed: Dict[str, Any]) -> Optional[float]:
        """Calculate combined multi-modal consistency score."""
        scores = []
        weights = []
        
        # CLIP score (highest weight)
        if detailed.get('clip_analysis') and detailed['clip_analysis'].get('similarity_score') is not None:
            scores.append(detailed['clip_analysis']['similarity_score'])
            weights.append(0.7)  # High weight for CLIP
        
        # Mock score (medium weight)
        if detailed.get('mock_analysis') and detailed['mock_analysis'].get('similarity_score') is not None:
            scores.append(detailed['mock_analysis']['similarity_score'])
            weights.append(0.3)  # Lower weight for mock
        
        # Object alignment score (bonus)
        if detailed.get('object_text_alignment') and detailed['object_text_alignment'].get('alignment_score') is not None:
            alignment_score = detailed['object_text_alignment']['alignment_score']
            if alignment_score > 0.5:  # Only add as bonus if good alignment
                scores.append(alignment_score * 0.5)  # Scale down object alignment
                weights.append(0.2)  # Small bonus weight
        
        if not scores:
            return None
        
        # Calculate weighted average
        total_weight = sum(weights)
        if total_weight > 0:
            weighted_score = sum(s * w for s, w in zip(scores, weights)) / total_weight
            return round(weighted_score, 3)
        
        return None
    
    def _generate_recommendations(
        self, 
        primary_result: Dict[str, Any], 
        detailed: Dict[str, Any], 
        text_description: str
    ) -> List[str]:
        """Generate intelligent recommendations based on analysis results."""
        recommendations = []
        
        score = primary_result.get('similarity_score', 0.0)
        
        # Basic score-based recommendations
        if score < 0.2:
            recommendations.extend([
                "Consider describing the main subject or focal point of the image",
                "Include specific actions, poses, or activities visible in the image",
                "Mention the setting, background, or environment"
            ])
        elif score < 0.4:
            recommendations.extend([
                "Good foundation! Try adding more specific details",
                "Consider mentioning colors, positions, or spatial relationships",
                "Include emotional expressions or contextual details if visible"
            ])
        else:
            recommendations.append("Excellent consistency! Your description accurately captures the image content.")
        
        # YOLO-based recommendations
        if detailed.get('yolo_detection'):
            detected_objects = detailed['yolo_detection'].get('objects_detected', [])
            alignment = detailed.get('object_text_alignment', {})
            unmatched_objects = alignment.get('unmatched_objects', [])
            
            if unmatched_objects:
                recommendations.append(
                    f"Consider mentioning these detected objects: {', '.join(unmatched_objects[:3])}"
                )
            
            if len(detected_objects) > 3:
                recommendations.append("The image contains multiple objects - describe the most prominent ones")
        
        # Multi-modal score recommendations
        multi_modal_score = detailed.get('multi_modal_score')
        if multi_modal_score and multi_modal_score > score + 0.1:
            recommendations.append("Multiple analysis methods suggest higher consistency than individual scores")
        
        return recommendations[:5]  # Limit to top 5 recommendations
    
    def _determine_confidence_level(
        self, 
        primary_result: Dict[str, Any], 
        detailed: Dict[str, Any]
    ) -> str:
        """Determine overall confidence level based on available analyses."""
        
        # Get primary confidence
        primary_confidence = primary_result.get('confidence', 'Unknown')
        
        # Check if multiple methods agree
        clip_score = detailed.get('clip_analysis', {}).get('similarity_score')
        mock_score = detailed.get('mock_analysis', {}).get('similarity_score')
        
        if clip_score is not None and mock_score is not None:
            score_diff = abs(clip_score - mock_score)
            if score_diff < 0.1:
                return f"High ({primary_confidence} - Multiple methods agree)"
            else:
                return f"Medium ({primary_confidence} - Methods show variation)"
        
        # Single method confidence
        method = primary_result.get('method', 'Unknown')
        if method == 'CLIP':
            return f"High ({primary_confidence} - CLIP analysis)"
        elif method == 'Mock':
            return f"Medium ({primary_confidence} - Mock analysis)"
        else:
            return f"Low ({primary_confidence})"
    
    def batch_analyze(
        self, 
        image_text_pairs: List[Tuple[str, str]],
        detailed_analysis: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Perform batch analysis on multiple image-text pairs.
        
        Args:
            image_text_pairs: List of (image_path, text_description) tuples
            detailed_analysis: Whether to perform detailed analysis for each pair
            
        Returns:
            List of analysis results
        """
        logger.info(f"🔄 Starting batch analysis of {len(image_text_pairs)} pairs...")
        
        results = []
        for i, (image_path, text_description) in enumerate(image_text_pairs, 1):
            logger.info(f"📊 Processing pair {i}/{len(image_text_pairs)}")
            
            try:
                result = self.analyze_image_text_consistency(
                    image_path, text_description, detailed_analysis
                )
                results.append(result)
                
            except Exception as e:
                logger.error(f"❌ Failed to process pair {i}: {e}")
                results.append({
                    'image_path': image_path,
                    'text_description': text_description,
                    'error': str(e),
                    'processing_time': 0.0
                })
        
        logger.info(f"✅ Batch analysis completed. Processed {len(results)} pairs.")
        return results
    
    def cleanup(self):
        """Clean up resources from all checkers."""
        if self.clip_checker and hasattr(self.clip_checker, 'cleanup_resources'):
            self.clip_checker.cleanup_resources()
        logger.info("🧹 Multi-modal analyzer cleaned up")


def main():
    """Main function for testing the multi-modal analyzer."""
    print("🚀 Multi-Modal Image-Text Consistency Analyzer")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = MultiModalAnalyzer(prefer_clip=True, use_yolo=True)
    
    # Test cases
    test_cases = [
        ("data/images/sample_child_park.jpg", "A child playing with a red ball in a park"),
        ("data/images/sample_dog_beach.jpg", "A golden retriever running on the beach"),
        ("data/images/sample_city_night.jpg", "A busy city street at night"),
        ("data/images/sample_child_park.jpg", "A dog running on the beach"),  # Inconsistent test
    ]
    
    print(f"\n🧪 Testing with {len(test_cases)} sample cases...")
    
    for i, (image_path, text) in enumerate(test_cases, 1):
        print(f"\n📊 Test Case {i}")
        print("-" * 40)
        print(f"🖼️  Image: {Path(image_path).name}")
        print(f"📝 Text: {text}")
        
        # Perform analysis
        result = analyzer.analyze_image_text_consistency(image_path, text, detailed_analysis=True)
        
        # Display results
        primary = result.get('primary_result', {})
        print(f"✅ Consistent: {primary.get('consistent', False)}")
        print(f"📊 Score: {primary.get('similarity_score', 0.0):.3f}")
        print(f"🎯 Confidence: {result.get('confidence_level', 'Unknown')}")
        print(f"⏱️  Time: {result.get('processing_time', 0)}s")
        
        # Show recommendations
        recommendations = result.get('recommendations', [])
        if recommendations:
            print("💡 Recommendations:")
            for rec in recommendations[:3]:
                print(f"   • {rec}")
    
    # Cleanup
    analyzer.cleanup()
    print(f"\n✅ Analysis complete!")


if __name__ == "__main__":
    main()