#!/usr/bin/env python3
"""
Test current project logic with your example
"""

import sys
import os
sys.path.append('app')
from visual_consistency_app import analyze_text_vs_detections

# Simulate detection results for 'girl eating apple' image
detections = {
    'detected_classes': ['person', 'apple'],
    'total_objects': 2
}

# Test with your example texts
user_texts = [
    'A girl is eating an apple',  # Should be consistent
    'The boy is eating apple',    # Should be inconsistent (your example)
    'A girl is drinking water'    # Should be inconsistent
]

print('🧪 Testing Current Project Logic:')
print('='*50)
for i, text in enumerate(user_texts, 1):
    result = analyze_text_vs_detections(text, detections)
    print(f'Test {i}: "{text}"')
    print(f'  Result: {result["consistency_level"]} ({result["consistency_score"]:.1%})')
    print(f'  Matches: {result["matches"]}')
    print(f'  Issues: {result["mismatches"]}')
    print()