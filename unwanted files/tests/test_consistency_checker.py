#!/usr/bin/env python3
"""
Unit tests for the Visual Story Consistency Checker
"""

import unittest
from pathlib import Path
import sys
import tempfile
from PIL import Image
import numpy as np

# Add inference module to path
import os
inference_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'inference')
sys.path.insert(0, inference_path)

# Try to import CLIP checker
try:
    print(f"Trying to import CLIP checker from: {inference_path}")
    from clip_checker import ConsistencyChecker, check_image_caption_consistency
    print("CLIP checker import successful!")
    CLIP_AVAILABLE = True
except ImportError as e:
    CLIP_AVAILABLE = False
    print(f"CLIP not available: {e}")

# Try to import Mock checker
try:
    from mock_checker import MockConsistencyChecker
    print("Mock checker import successful!")
    MOCK_AVAILABLE = True
except ImportError as e:
    MOCK_AVAILABLE = False
    print(f"Mock checker not available: {e}")

print(f"CLIP Available: {CLIP_AVAILABLE}, Mock Available: {MOCK_AVAILABLE}")

class TestConsistencyChecker(unittest.TestCase):
    """Test cases for the CLIP consistency checker"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures"""
        if not CLIP_AVAILABLE:
            raise unittest.SkipTest("CLIP not available")
        
        cls.checker = ConsistencyChecker()
        
        # Create a temporary test image
        cls.temp_dir = tempfile.mkdtemp()
        cls.test_image_path = Path(cls.temp_dir) / "test_image.jpg"
        
        # Create a simple test image (solid color)
        img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        img.save(cls.test_image_path)
    
    def test_checker_initialization(self):
        """Test that the checker initializes properly"""
        self.assertIsNotNone(self.checker)
        self.assertIsNotNone(self.checker.model)
        self.assertIsNotNone(self.checker.processor)
    
    def test_compute_similarity(self):
        """Test similarity computation"""
        similarity = self.checker.compute_similarity(
            str(self.test_image_path), 
            "A test image"
        )
        
        self.assertIsInstance(similarity, float)
        self.assertGreaterEqual(similarity, -1.0)
        self.assertLessEqual(similarity, 1.0)
    
    def test_check_consistency(self):
        """Test consistency checking"""
        result = self.checker.check_consistency(
            str(self.test_image_path), 
            "A colorful test image"
        )
        
        self.assertIn('consistent', result)
        self.assertIn('similarity_score', result)
        self.assertIn('confidence', result)
        self.assertIn('explanation', result)
        self.assertIn('threshold_used', result)
        
        self.assertIsInstance(result['consistent'], bool)
        self.assertIsInstance(result['similarity_score'], float)
        self.assertIsInstance(result['confidence'], str)
        self.assertIsInstance(result['explanation'], str)
    
    def test_batch_check(self):
        """Test batch processing"""
        pairs = [
            (str(self.test_image_path), "A test image"),
            (str(self.test_image_path), "Another description")
        ]
        
        results = self.checker.batch_check(pairs)
        
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertIn('consistent', result)
            self.assertIn('image_path', result)
            self.assertIn('caption', result)
    
    def test_convenience_function(self):
        """Test the convenience function"""
        result = check_image_caption_consistency(
            str(self.test_image_path), 
            "A test image"
        )
        
        self.assertIn('consistent', result)
        self.assertIn('similarity_score', result)

class TestMockConsistencyChecker(unittest.TestCase):
    """Test cases for the Mock consistency checker"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures"""
        if not MOCK_AVAILABLE:
            raise unittest.SkipTest("Mock checker not available")
        
        cls.checker = MockConsistencyChecker()
        
        # Create a temporary test image
        cls.temp_dir = tempfile.mkdtemp()
        cls.test_image_path = Path(cls.temp_dir) / "test_image.jpg"
        
        # Create a simple test image (solid color)
        img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        img.save(cls.test_image_path)
    
    def test_mock_checker_initialization(self):
        """Test that the mock checker initializes properly"""
        self.assertIsNotNone(self.checker)
        self.assertIsNotNone(self.checker.sample_responses)
    
    def test_mock_compute_similarity(self):
        """Test mock similarity computation"""
        similarity = self.checker.compute_similarity(
            str(self.test_image_path), 
            "A test image"
        )
        
        self.assertIsInstance(similarity, float)
        self.assertGreaterEqual(similarity, -1.0)
        self.assertLessEqual(similarity, 1.0)
    
    def test_mock_check_consistency(self):
        """Test mock consistency checking"""
        result = self.checker.check_consistency(
            str(self.test_image_path), 
            "A colorful test image"
        )
        
        self.assertIn('consistent', result)
        self.assertIn('similarity_score', result)
        self.assertIn('confidence', result)
        self.assertIn('explanation', result)
        self.assertIn('threshold_used', result)
        
        self.assertIsInstance(result['consistent'], bool)
        self.assertIsInstance(result['similarity_score'], float)
        self.assertIsInstance(result['confidence'], str)
        self.assertIsInstance(result['explanation'], str)
        self.assertTrue(result['explanation'].endswith('(Enhanced Mock Mode)'))
    
    def test_mock_batch_check(self):
        """Test mock batch processing"""
        pairs = [
            (str(self.test_image_path), "A test image"),
            (str(self.test_image_path), "Another description")
        ]
        
        results = self.checker.batch_check(pairs)
        
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertIn('consistent', result)
            self.assertIn('image_path', result)
            self.assertIn('caption', result)
    
    def test_mock_sample_responses(self):
        """Test mock responses for sample images"""
        # Test with sample image name
        sample_path = "data/images/sample_child_park.jpg"
        result = self.checker.check_consistency(
            sample_path, 
            "A child playing with a red ball in a park"
        )
        
        # Should get high consistency for matching description
        self.assertTrue(result['similarity_score'] > 0.5)

class TestWebApp(unittest.TestCase):
    """Test cases for the Flask web application"""
    
    def setUp(self):
        """Set up test client"""
        app_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app')
        sys.path.insert(0, app_path)
        
        try:
            from app_robust import app
            self.app = app.test_client()
            self.app.testing = True
        except ImportError:
            self.skipTest("Flask app not available")
    
    def test_home_page(self):
        """Test that the home page loads"""
        response = self.app.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Visual Story Consistency Checker', response.data)
    
    def test_post_without_data(self):
        """Test POST request without required data"""
        response = self.app.post('/', data={})
        self.assertEqual(response.status_code, 200)
        # Should contain error message or handle gracefully

if __name__ == '__main__':
    print("\n=== Visual Story Consistency Checker Tests ===")
    print(f"CLIP Available: {CLIP_AVAILABLE}")
    print(f"Mock Available: {MOCK_AVAILABLE}")
    
    if not CLIP_AVAILABLE and not MOCK_AVAILABLE:
        print("Neither CLIP nor Mock checker available - exiting")
        sys.exit(1)
    
    # Run tests
    unittest.main(verbosity=2)