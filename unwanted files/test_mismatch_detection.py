#!/usr/bin/env python3
"""
Test the improved mock checker for realistic mismatch detection
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'inference'))

from mock_checker import MockConsistencyChecker

print('🧪 Testing Improved Mock Checker - Mismatch Detection')
print('=' * 60)

checker = MockConsistencyChecker()

# Test with different scenarios
test_cases = [
    ('sample_dog_beach.jpg', 'The man is standing', 'Dog image + Human caption (SHOULD BE LOW)'),
    ('sample_dog_beach.jpg', 'A dog running on the beach', 'Dog image + Dog caption (SHOULD BE HIGH)'),
    ('sample_child_park.jpg', 'The man is standing', 'Child image + Human caption (SHOULD BE MEDIUM)'),
    ('dog.jpg', 'The man is standing', 'Dog filename + Human caption (SHOULD BE LOW)'),
    ('man.jpg', 'The man is standing', 'Man filename + Human caption (SHOULD BE HIGH)'),
    ('unknown_image.jpg', 'cat playing', 'Unknown image + animal caption'),
    ('pet_photo.jpg', 'person walking', 'Pet filename + person caption (SHOULD BE LOW)')
]

print(f"{'Test Case':<45} {'Score':<8} {'Status':<12} {'Expected'}")
print('-' * 80)

for image_path, caption, description in test_cases:
    result = checker.check_consistency(image_path, caption)
    score = result['similarity_score']
    consistent = result['consistent']
    
    status = '✅ Consistent' if consistent else '❌ Inconsistent'
    
    print(f"{description:<45} {score:<8.3f} {status:<12}")
    if 'SHOULD BE LOW' in description and score > 0.3:
        print(f"    ⚠️  WARNING: Score too high for obvious mismatch!")
    elif 'SHOULD BE HIGH' in description and score < 0.7:
        print(f"    ⚠️  WARNING: Score too low for good match!")

print('\n' + '=' * 60)
print('🎯 Detailed Analysis:')
print('=' * 60)

# Detailed test for the problematic case
print('\n📍 MAIN ISSUE TEST: Dog image + "The man is standing"')
result = checker.check_consistency('sample_dog_beach.jpg', 'The man is standing')
print(f"Score: {result['similarity_score']:.3f}")
print(f"Consistent: {result['consistent']}")
print(f"Confidence: {result['confidence']}")
print(f"Explanation: {result['explanation']}")

if result['similarity_score'] > 0.3:
    print("❌ PROBLEM: Mock checker still gives high score for obvious mismatch!")
else:
    print("✅ FIXED: Mock checker now correctly identifies mismatch!")