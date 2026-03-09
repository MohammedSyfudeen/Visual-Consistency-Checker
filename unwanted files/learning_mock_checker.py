#!/usr/bin/env python3
"""
Learning Mock Checker - Improves accuracy over time based on user feedback

This enhanced mock checker can learn from user corrections and improve its accuracy.
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List
import logging
import random
from collections import defaultdict
import pickle

logger = logging.getLogger(__name__)

class LearningMockChecker:
    """Mock checker that learns from user feedback"""
    
    def __init__(self, feedback_file: str = "user_feedback.json", 
                 learning_data_file: str = "learning_data.pkl"):
        """Initialize learning mock checker"""
        self.feedback_file = feedback_file
        self.learning_data_file = learning_data_file
        
        # Load existing feedback and learning data
        self.user_feedback = self._load_feedback()
        self.learning_patterns = self._load_learning_data()
        
        # Pattern matching improvements
        self.learned_keywords = defaultdict(list)
        self.learned_mismatches = defaultdict(list)
        
        logger.info("Learning mock checker initialized")
    
    def _load_feedback(self) -> List[Dict]:
        """Load user feedback from file"""
        if os.path.exists(self.feedback_file):
            with open(self.feedback_file, 'r') as f:
                return json.load(f)
        return []
    
    def _load_learning_data(self) -> Dict:
        """Load learning patterns from file"""
        if os.path.exists(self.learning_data_file):
            with open(self.learning_data_file, 'rb') as f:
                return pickle.load(f)
        return {
            'keyword_weights': defaultdict(float),
            'mismatch_patterns': defaultdict(float),
            'combination_scores': defaultdict(float)
        }
    
    def save_learning_data(self):
        """Save learning patterns to file"""
        with open(self.learning_data_file, 'wb') as f:
            pickle.dump(self.learning_patterns, f)
    
    def add_user_feedback(self, image_path: str, caption: str, 
                         predicted_score: float, actual_score: float, 
                         user_explanation: str = ""):
        """Add user feedback to improve future predictions"""
        feedback = {
            'image_path': image_path,
            'caption': caption,
            'predicted_score': predicted_score,
            'actual_score': actual_score,
            'user_explanation': user_explanation,
            'timestamp': str(Path().resolve())
        }
        
        self.user_feedback.append(feedback)
        
        # Save feedback
        with open(self.feedback_file, 'w') as f:
            json.dump(self.user_feedback, f, indent=2)
        
        # Learn from this feedback
        self._learn_from_feedback(feedback)
        
        logger.info(f"Added user feedback: predicted={predicted_score:.3f}, actual={actual_score:.3f}")
    
    def _learn_from_feedback(self, feedback: Dict):
        """Learn patterns from user feedback"""
        caption_words = feedback['caption'].lower().split()
        image_name = Path(feedback['image_path']).name.lower()
        
        score_diff = feedback['actual_score'] - feedback['predicted_score']
        
        # Learn keyword importance
        for word in caption_words:
            if len(word) > 2:  # Skip short words
                self.learning_patterns['keyword_weights'][word] += score_diff * 0.1
        
        # Learn image-caption combinations
        combo_key = f"{image_name}_{feedback['caption'][:20]}"
        self.learning_patterns['combination_scores'][combo_key] = feedback['actual_score']
        
        # Learn mismatch patterns
        if feedback['actual_score'] < 0.3 and feedback['predicted_score'] > 0.5:
            # This was a false positive - learn the pattern
            mismatch_key = f"{image_name}_{' '.join(caption_words[:3])}"
            self.learning_patterns['mismatch_patterns'][mismatch_key] += 1.0
        
        self.save_learning_data()
    
    def compute_similarity(self, image_path: str, caption: str) -> float:
        """Compute similarity with learning enhancements"""
        image_name = Path(image_path).name.lower()
        caption_lower = caption.lower()
        
        # Check if we have learned patterns for this combination
        combo_key = f"{image_name}_{caption[:20]}"
        if combo_key in self.learning_patterns['combination_scores']:
            learned_score = self.learning_patterns['combination_scores'][combo_key]
            return learned_score + random.uniform(-0.02, 0.02)
        
        # Enhanced keyword analysis with learned weights
        person_words = ["man", "woman", "person", "people", "human", "individual", "guy", "girl", "boy", "child"]
        action_words = ["standing", "sitting", "walking", "running", "jumping", "playing", "looking"]
        object_words = ["dog", "cat", "car", "tree", "ball", "house", "building"]
        
        base_score = 0.15
        
        # Apply learned keyword weights
        caption_words = caption_lower.split()
        for word in caption_words:
            if word in self.learning_patterns['keyword_weights']:
                weight_adjustment = self.learning_patterns['keyword_weights'][word]
                base_score += weight_adjustment
        
        # Standard scoring
        person_count = sum(1 for word in person_words if word in caption_lower)
        action_count = sum(1 for word in action_words if word in caption_lower)
        object_count = sum(1 for word in object_words if word in caption_lower)
        
        if person_count > 0:
            base_score += 0.35
        if action_count > 0:
            base_score += 0.25
        if object_count > 0:
            base_score += 0.15
        
        # Check for learned mismatch patterns
        mismatch_key = f"{image_name}_{' '.join(caption_words[:3])}"
        if mismatch_key in self.learning_patterns['mismatch_patterns']:
            mismatch_strength = self.learning_patterns['mismatch_patterns'][mismatch_key]
            base_score = max(base_score - (mismatch_strength * 0.3), 0.05)
        
        # Apply content mismatch detection (from previous version)
        content_hints = self._infer_image_content(image_name)
        mismatch_penalty = self._detect_content_mismatch(content_hints, caption_lower)
        base_score = max(base_score - mismatch_penalty, 0.05)
        
        final_score = min(base_score, 0.88) + random.uniform(-0.02, 0.02)
        return max(0.05, final_score)
    
    def _infer_image_content(self, image_name: str) -> dict:
        """Infer image content from filename"""
        content_hints = {'animals': [], 'people': [], 'objects': [], 'scenes': []}
        
        if any(animal in image_name for animal in ['dog', 'cat', 'pet', 'animal']):
            content_hints['animals'].extend(['dog', 'cat', 'animal'])
        
        if any(person in image_name for person in ['man', 'woman', 'person', 'child']):
            content_hints['people'].extend(['person', 'human'])
            
        return content_hints
    
    def _detect_content_mismatch(self, image_content: dict, caption: str) -> float:
        """Detect content mismatches"""
        penalty = 0.0
        
        animal_words = ['dog', 'cat', 'pet', 'animal']
        people_words = ['man', 'woman', 'person', 'people', 'human', 'child']
        
        has_animals_in_image = bool(image_content['animals'])
        has_people_in_caption = any(word in caption for word in people_words)
        has_animals_in_caption = any(word in caption for word in animal_words)
        
        if has_animals_in_image and has_people_in_caption and not has_animals_in_caption:
            penalty += 0.75
        
        return penalty
    
    def check_consistency(self, image_path: str, caption: str, threshold: float = 0.30) -> Dict[str, Any]:
        """Check consistency with learning capabilities"""
        similarity = self.compute_similarity(image_path, caption)
        is_consistent = similarity >= threshold
        
        # Generate explanation
        if similarity >= 0.7:
            explanation = "Excellent match! Caption strongly describes the image."
            confidence = "Very High"
        elif similarity >= 0.5:
            explanation = "Good match. Caption captures key elements well."
            confidence = "High"
        elif similarity >= 0.35:
            explanation = "Moderate match. Caption partially describes the image."
            confidence = "Medium"
        elif similarity >= 0.2:
            explanation = "Weak match. Caption has limited relevance."
            confidence = "Low"
        else:
            explanation = "Poor match. Caption doesn't align with image."
            confidence = "Very Low"
        
        # Add learning status
        if self.user_feedback:
            explanation += f" (Learning from {len(self.user_feedback)} feedback entries)"
        else:
            explanation += " (Enhanced Mock Mode)"
        
        return {
            "consistent": is_consistent,
            "similarity_score": round(similarity, 3),
            "confidence": confidence,
            "explanation": explanation,
            "threshold_used": threshold,
            "learning_enabled": True,
            "feedback_count": len(self.user_feedback)
        }
    
    def get_learning_stats(self) -> Dict[str, Any]:
        """Get statistics about learning progress"""
        return {
            "total_feedback": len(self.user_feedback),
            "learned_keywords": len(self.learning_patterns['keyword_weights']),
            "learned_combinations": len(self.learning_patterns['combination_scores']),
            "mismatch_patterns": len(self.learning_patterns['mismatch_patterns']),
            "top_keywords": dict(sorted(
                self.learning_patterns['keyword_weights'].items(), 
                key=lambda x: abs(x[1]), reverse=True
            )[:10])
        }

def create_feedback_interface():
    """Create a simple feedback interface for the learning checker"""
    checker = LearningMockChecker()
    
    print("🧠 Learning Mock Checker - Feedback Interface")
    print("=" * 50)
    
    while True:
        print("\nOptions:")
        print("1. Test prediction")
        print("2. Add feedback")
        print("3. View learning stats")
        print("4. Exit")
        
        choice = input("Choose option (1-4): ").strip()
        
        if choice == "1":
            image_path = input("Image path: ").strip()
            caption = input("Caption: ").strip()
            
            result = checker.check_consistency(image_path, caption)
            print(f"\nPrediction:")
            print(f"  Score: {result['similarity_score']}")
            print(f"  Consistent: {result['consistent']}")
            print(f"  Explanation: {result['explanation']}")
            
        elif choice == "2":
            image_path = input("Image path: ").strip()
            caption = input("Caption: ").strip()
            
            # Get prediction first
            result = checker.check_consistency(image_path, caption)
            print(f"Current prediction: {result['similarity_score']:.3f}")
            
            try:
                actual_score = float(input("Actual score (0.0-1.0): ").strip())
                explanation = input("Your explanation (optional): ").strip()
                
                checker.add_user_feedback(
                    image_path, caption, 
                    result['similarity_score'], actual_score, 
                    explanation
                )
                print("✅ Feedback added!")
                
            except ValueError:
                print("❌ Invalid score format")
                
        elif choice == "3":
            stats = checker.get_learning_stats()
            print(f"\n📊 Learning Statistics:")
            print(f"  Total feedback: {stats['total_feedback']}")
            print(f"  Learned keywords: {stats['learned_keywords']}")
            print(f"  Learned combinations: {stats['learned_combinations']}")
            print(f"  Mismatch patterns: {stats['mismatch_patterns']}")
            
            if stats['top_keywords']:
                print(f"  Top learned keywords:")
                for word, weight in list(stats['top_keywords'].items())[:5]:
                    print(f"    {word}: {weight:+.3f}")
                    
        elif choice == "4":
            break
        else:
            print("Invalid choice")
    
    print("👋 Goodbye!")

if __name__ == "__main__":
    create_feedback_interface()