"""
Lightweight mock consistency checker for testing without downloading CLIP model
"""

import random
from pathlib import Path
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

class MockConsistencyChecker:
    """Mock consistency checker for testing without CLIP model"""
    
    def __init__(self):
        """Initialize mock checker"""
        logger.info("Initializing mock consistency checker")
        # Predefined responses for sample images
        self.sample_responses = {
            "sample_child_park.jpg": {
                "A child playing with a red ball in a park": 0.85,
                "A dog running on the beach": 0.15,
                "A busy city street at night": 0.12
            },
            "sample_dog_beach.jpg": {
                "A golden retriever running on the beach": 0.78,
                "A child playing with a red ball in a park": 0.18,
                "A busy city street at night": 0.10
            },
            "sample_city_night.jpg": {
                "A busy city street at night with neon lights": 0.82,
                "A child playing with a red ball in a park": 0.11,
                "A golden retriever running on the beach": 0.13
            },
            # Common test scenarios for "man standing" type images
            "man.jpg": {
                "man standing": 0.89,
                "a man standing": 0.87,
                "person standing": 0.84,
                "standing person": 0.83,
                "man": 0.78,
                "person": 0.75
            },
            "person.jpg": {
                "person standing": 0.86,
                "man standing": 0.85,
                "standing individual": 0.82,
                "a person standing": 0.84
            },
            "test.jpg": {
                "man standing": 0.88,
                "person standing": 0.85,
                "a man standing": 0.86,
                "standing man": 0.87
            },
            # Dog images should have low scores for human descriptions
            "dog.jpg": {
                "dog": 0.85,
                "a dog": 0.83,
                "pet": 0.80,
                "animal": 0.78,
                "man standing": 0.15,  # Low score for wrong description
                "person": 0.12,
                "human": 0.10
            }
        }
    
    def compute_similarity(self, image_path: str, caption: str) -> float:
        """Improved mock similarity computation with realistic accuracy and image-text mismatch detection"""
        image_name = Path(image_path).name.lower()
        caption_lower = caption.lower().strip()
        
        # Basic image content inference from filename or path
        inferred_image_content = self._infer_image_content(image_name, image_path)
        
        # Use predefined responses for sample images first
        if image_name in self.sample_responses:
            for known_caption, score in self.sample_responses[image_name].items():
                if caption_lower in known_caption.lower() or known_caption.lower() in caption_lower:
                    return score + random.uniform(-0.03, 0.03)
        
        # Check for obvious mismatches between inferred image content and caption
        mismatch_penalty = self._detect_content_mismatch(inferred_image_content, caption_lower)
        
        # Advanced keyword analysis for realistic scoring
        person_words = ["man", "woman", "person", "people", "human", "individual", "guy", "girl", "boy", "child", "male", "female"]
        action_words = ["standing", "sitting", "walking", "running", "jumping", "playing", "looking", "smiling", "holding", "wearing"]
        object_words = ["dog", "cat", "car", "tree", "ball", "house", "building", "phone", "book", "chair", "table"]
        location_words = ["park", "beach", "city", "street", "room", "outside", "indoor", "outdoor", "home", "office"]
        clothing_words = ["shirt", "dress", "hat", "jacket", "pants", "shoes", "glasses"]
        
        # Count meaningful matches
        person_count = sum(1 for word in person_words if word in caption_lower)
        action_count = sum(1 for word in action_words if word in caption_lower)
        object_count = sum(1 for word in object_words if word in caption_lower)
        location_count = sum(1 for word in location_words if word in caption_lower)
        clothing_count = sum(1 for word in clothing_words if word in caption_lower)
        
        # Start with base score
        score = 0.15
        
        # Add points for different categories
        if person_count > 0:
            score += 0.35  # Strong bonus for person detection
        if action_count > 0:
            score += 0.25  # Good bonus for actions
        if object_count > 0:
            score += 0.15  # Moderate bonus for objects
        if location_count > 0:
            score += 0.10  # Small bonus for location
        if clothing_count > 0:
            score += 0.08  # Small bonus for clothing details
        
        # Special combinations that should score high
        if "man" in caption_lower and "standing" in caption_lower:
            score += 0.20  # Excellent match for "man standing"
        elif "person" in caption_lower and "standing" in caption_lower:
            score += 0.18  # Good match for "person standing"
        
        # Bonus for descriptive captions (more words usually = better description)
        word_count = len(caption_lower.split())
        if word_count >= 4:
            score += 0.05  # Bonus for detailed descriptions
        
        # Apply mismatch penalty - be more aggressive
        if mismatch_penalty > 0.5:  # Major mismatch detected
            score = max(score - mismatch_penalty, 0.05)
            # For major mismatches, cap the score even lower
            final_score = min(score, 0.25) + random.uniform(-0.02, 0.02)
        else:
            score = max(score - mismatch_penalty, 0.05)
            final_score = min(score, 0.88) + random.uniform(-0.02, 0.02)
        
        return max(0.05, final_score)
    
    def _infer_image_content(self, image_name: str, image_path: str) -> dict:
        """Infer likely image content from filename and path clues"""
        content_hints = {
            'animals': [],
            'people': [],
            'objects': [],
            'scenes': []
        }
        
        # Analyze filename for content clues
        if any(animal in image_name for animal in ['dog', 'cat', 'pet', 'animal', 'puppy', 'kitten']):
            content_hints['animals'].extend(['dog', 'cat', 'animal', 'pet'])
        
        if any(person in image_name for person in ['man', 'woman', 'person', 'people', 'human', 'child', 'boy', 'girl']):
            content_hints['people'].extend(['person', 'human', 'people'])
        
        if any(vehicle in image_name for vehicle in ['car', 'bike', 'vehicle', 'truck', 'bus']):
            content_hints['objects'].extend(['vehicle', 'car'])
        
        if any(scene in image_name for scene in ['park', 'beach', 'city', 'street', 'home', 'office', 'nature']):
            content_hints['scenes'].extend(['outdoor', 'scene'])
        
        # Also check if it's a sample image with known content
        sample_content = {
            'sample_dog_beach.jpg': {'animals': ['dog'], 'scenes': ['beach']},
            'sample_child_park.jpg': {'people': ['child'], 'scenes': ['park'], 'objects': ['ball']},
            'sample_city_night.jpg': {'scenes': ['city', 'night', 'urban']},
        }
        
        if image_name in sample_content:
            for category, items in sample_content[image_name].items():
                content_hints[category].extend(items)
        
        return content_hints
    
    def _detect_content_mismatch(self, image_content: dict, caption: str) -> float:
        """Detect obvious mismatches between inferred image content and caption"""
        penalty = 0.0
        
        # Define conflicting concepts
        animal_words = ['dog', 'cat', 'pet', 'animal', 'puppy', 'kitten', 'bird', 'horse']
        people_words = ['man', 'woman', 'person', 'people', 'human', 'child', 'boy', 'girl', 'guy']
        
        # Check for animal vs people mismatch
        has_animals_in_image = bool(image_content['animals'])
        has_people_in_caption = any(word in caption for word in people_words)
        has_animals_in_caption = any(word in caption for word in animal_words)
        
        # Major penalty for describing people when image likely contains animals
        if has_animals_in_image and has_people_in_caption and not has_animals_in_caption:
            penalty += 0.75  # Very heavy penalty for animal/person confusion
            logger.debug(f"Major mismatch detected: Image likely contains animals but caption describes people")
        
        # Check for people vs animal mismatch (reverse)
        has_people_in_image = bool(image_content['people'])
        if has_people_in_image and has_animals_in_caption and not has_people_in_caption:
            penalty += 0.7  # Very heavy penalty for person/animal confusion
            logger.debug(f"Major mismatch detected: Image likely contains people but caption describes animals")
        
        # Medium penalty for scene mismatches
        if image_content['scenes']:
            scene_words = ['indoor', 'outdoor', 'park', 'beach', 'city', 'home', 'office', 'street', 'night', 'day']
            caption_scenes = [word for word in scene_words if word in caption]
            if caption_scenes and not any(scene in image_content['scenes'] for scene in caption_scenes):
                penalty += 0.3  # Medium penalty for scene mismatch
        
        return penalty
    
    def check_consistency(self, image_path: str, caption: str, threshold: float = 0.30) -> Dict[str, Any]:
        """Enhanced mock consistency checking with detailed feedback"""
        similarity = self.compute_similarity(image_path, caption)
        
        # Determine consistency
        is_consistent = similarity >= threshold
        
        # Generate detailed explanation based on score
        image_name = Path(image_path).name
        caption_lower = caption.lower()
        
        if similarity >= 0.7:
            explanation = f"Excellent match! The caption '{caption}' strongly describes the image content."
            confidence = "Very High"
        elif similarity >= 0.5:
            explanation = f"Good match. The caption captures key elements of the image well."
            confidence = "High"
        elif similarity >= 0.35:
            explanation = f"Moderate match. The caption partially describes the image content."
            confidence = "Medium"
        elif similarity >= 0.2:
            explanation = f"Weak match. The caption has limited relevance to the image."
            confidence = "Low"
        else:
            explanation = f"Poor match. The caption doesn't align well with the image content."
            confidence = "Very Low"
        
        # Add specific feedback for "man standing" scenarios
        if "man" in caption_lower and "standing" in caption_lower:
            if similarity >= 0.7:
                explanation += " Perfect identification of person and pose!"
            elif similarity >= 0.4:
                explanation += " Good detection of person standing."
        
        return {
            "consistent": is_consistent,
            "similarity_score": round(similarity, 3),
            "confidence": confidence,
            "explanation": explanation + " (Enhanced Mock Mode)",
            "threshold_used": threshold,
            "image_name": image_name
        }
    
    def batch_check(self, image_caption_pairs: list, threshold: float = 0.25) -> list:
        """Mock batch checking"""
        results = []
        for i, (image_path, caption) in enumerate(image_caption_pairs):
            logger.info(f"Processing pair {i+1}/{len(image_caption_pairs)}")
            result = self.check_consistency(image_path, caption, threshold)
            result['image_path'] = image_path
            result['caption'] = caption
            results.append(result)
        
        return results

# Quick test function
def test_mock_checker():
    """Test the mock checker"""
    checker = MockConsistencyChecker()
    
    test_cases = [
        ("data/images/sample_child_park.jpg", "A child playing with a red ball in a park"),
        ("data/images/sample_dog_beach.jpg", "A golden retriever running on the beach"),
        ("data/images/sample_city_night.jpg", "A busy city street at night with neon lights"),
        ("data/images/sample_child_park.jpg", "A dog running on the beach"),  # Inconsistent
    ]
    
    for image_path, caption in test_cases:
        result = checker.check_consistency(image_path, caption)
        print(f"\nImage: {Path(image_path).name}")
        print(f"Caption: {caption}")
        print(f"Consistent: {result['consistent']}")
        print(f"Score: {result['similarity_score']}")
        print(f"Explanation: {result['explanation']}")

if __name__ == "__main__":
    test_mock_checker()