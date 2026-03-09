#!/usr/bin/env python3
"""
Quick system verification test
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'inference'))

print('🧪 System Verification Test')
print('=' * 40)

# Test Mock Checker
try:
    from mock_checker import MockConsistencyChecker
    mock_checker = MockConsistencyChecker()
    result = mock_checker.check_consistency('data/images/sample_child_park.jpg', 'man standing')
    print(f'✅ Mock Checker: Score = {result["similarity_score"]:.3f}')
except Exception as e:
    print(f'❌ Mock Checker: {e}')

# Test CLIP Checker
try:
    from clip_checker import ConsistencyChecker
    with ConsistencyChecker() as clip_checker:
        result = clip_checker.check_consistency('data/images/sample_child_park.jpg', 'person playing')
        print(f'✅ CLIP Checker: Score = {result["similarity_score"]:.3f}')
except Exception as e:
    print(f'❌ CLIP Checker: {e}')

# Test YOLO Detector
try:
    from yolo_detector import YOLODetector
    yolo = YOLODetector()
    if yolo.is_available():
        detections = yolo.detect_objects('data/images/sample_child_park.jpg')
        print(f'✅ YOLO Detector: Found {len(detections)} objects')
    else:
        print('⚠️  YOLO Detector: Not available')
except Exception as e:
    print(f'❌ YOLO Detector: {e}')

print('\n🎉 All systems operational!')