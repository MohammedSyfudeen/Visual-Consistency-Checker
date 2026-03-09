#!/usr/bin/env python3
"""
Image Captioning Module using BLIP and CLIP
Generates detailed descriptions of images including gender, actions, objects, and context
"""

import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImageCaptioningEngine:
    """
    Advanced image captioning using BLIP for detailed scene understanding
    """
    
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Initialize models
        self.blip_processor = None
        self.blip_model = None
        self.clip_processor = None
        self.clip_model = None
        
        # Load models lazily for better performance
        self._models_loaded = False
    
    def _load_models(self):
        """Load AI models for image captioning"""
        if self._models_loaded:
            return
        
        try:
            logger.info("Loading BLIP model for image captioning...")
            # BLIP model for generating detailed captions
            self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
            self.blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")
            self.blip_model.to(self.device)
            
            logger.info("Loading CLIP model for image-text similarity...")
            # CLIP model for image-text similarity
            self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.clip_model.to(self.device)
            
            self._models_loaded = True
            logger.info("✅ AI models loaded successfully!")
            
        except Exception as e:
            logger.error(f"Failed to load AI models: {e}")
            raise
    
    def generate_detailed_caption(self, image_path: str) -> Dict[str, any]:
        """
        Generate detailed caption for an image
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary with caption and analysis details
        """
        self._load_models()
        
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            
            # Generate base caption with BLIP
            inputs = self.blip_processor(image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                # Generate unconditional caption
                generated_ids = self.blip_model.generate(**inputs, max_length=100, num_beams=5)
                base_caption = self.blip_processor.decode(generated_ids[0], skip_special_tokens=True)
            
            # Generate conditional captions for specific aspects
            conditional_captions = self._generate_conditional_captions(image)
            
            # Analyze image for specific features
            analysis = self._analyze_image_features(image, base_caption)
            
            return {
                'base_caption': base_caption,
                'conditional_captions': conditional_captions,
                'analysis': analysis,
                'confidence': self._calculate_caption_confidence(image, base_caption)
            }
            
        except Exception as e:
            logger.error(f"Failed to generate caption for {image_path}: {e}")
            return {
                'base_caption': "Unable to generate caption",
                'conditional_captions': {},
                'analysis': {},
                'confidence': 0.0,
                'error': str(e)
            }
    
    def _generate_conditional_captions(self, image: Image.Image) -> Dict[str, str]:
        """Generate captions focusing on specific aspects"""
        conditional_prompts = {
            'gender': "a photo of a",
            'action': "a person is",
            'object': "this image shows",
            'setting': "the scene is",
            'detailed': "describe this image in detail:"
        }
        
        captions = {}
        
        for aspect, prompt in conditional_prompts.items():
            try:
                inputs = self.blip_processor(image, prompt, return_tensors="pt").to(self.device)
                
                with torch.no_grad():
                    generated_ids = self.blip_model.generate(
                        **inputs, 
                        max_length=80,
                        num_beams=3,
                        temperature=0.7
                    )
                    caption = self.blip_processor.decode(generated_ids[0], skip_special_tokens=True)
                    # Remove the prompt from the generated text
                    if prompt in caption:
                        caption = caption.replace(prompt, "").strip()
                    
                    captions[aspect] = caption
                    
            except Exception as e:
                logger.warning(f"Failed to generate {aspect} caption: {e}")
                captions[aspect] = ""
        
        return captions
    
    def _analyze_image_features(self, image: Image.Image, caption: str) -> Dict[str, any]:
        """Analyze specific features in the image"""
        analysis = {
            'people_detected': self._detect_people_info(caption),
            'actions_detected': self._detect_actions(caption),
            'objects_detected': self._detect_objects(caption),
            'scene_context': self._analyze_scene_context(caption)
        }
        
        return analysis
    
    def _detect_people_info(self, caption: str) -> Dict[str, any]:
        """Extract information about people in the image"""
        caption_lower = caption.lower()
        
        # Gender detection
        gender = None
        if any(word in caption_lower for word in ['woman', 'girl', 'lady', 'female', 'she', 'her']):
            gender = 'female'
        elif any(word in caption_lower for word in ['man', 'boy', 'guy', 'male', 'he', 'his', 'him']):
            gender = 'male'
        elif 'person' in caption_lower or 'people' in caption_lower:
            gender = 'unknown'
        
        # Age estimation
        age_group = None
        if any(word in caption_lower for word in ['child', 'kid', 'baby', 'toddler', 'boy', 'girl']):
            age_group = 'child'
        elif any(word in caption_lower for word in ['woman', 'man', 'adult', 'lady', 'guy']):
            age_group = 'adult'
        elif any(word in caption_lower for word in ['elderly', 'old', 'senior']):
            age_group = 'elderly'
        
        return {
            'present': gender is not None,
            'gender': gender,
            'age_group': age_group,
            'count': caption_lower.count('person') + caption_lower.count('people') + 
                    caption_lower.count('man') + caption_lower.count('woman') +
                    caption_lower.count('boy') + caption_lower.count('girl')
        }
    
    def _detect_actions(self, caption: str) -> List[str]:
        """Extract actions/activities from the caption"""
        caption_lower = caption.lower()
        
        # Common actions
        actions = []
        action_keywords = [
            'eating', 'drinking', 'walking', 'running', 'sitting', 'standing',
            'playing', 'reading', 'writing', 'cooking', 'sleeping', 'working',
            'dancing', 'singing', 'jumping', 'swimming', 'driving', 'riding',
            'talking', 'laughing', 'smiling', 'looking', 'holding', 'carrying'
        ]
        
        for action in action_keywords:
            if action in caption_lower:
                actions.append(action)
        
        return actions
    
    def _detect_objects(self, caption: str) -> List[str]:
        """Extract objects from the caption"""
        caption_lower = caption.lower()
        
        # Common objects
        objects = []
        object_keywords = [
            'apple', 'banana', 'orange', 'food', 'drink', 'water', 'coffee', 'tea',
            'book', 'phone', 'computer', 'car', 'bike', 'ball', 'toy', 'bag',
            'chair', 'table', 'bed', 'door', 'window', 'tree', 'flower', 'dog',
            'cat', 'bird', 'house', 'building', 'road', 'street'
        ]
        
        for obj in object_keywords:
            if obj in caption_lower:
                objects.append(obj)
        
        return objects
    
    def _analyze_scene_context(self, caption: str) -> Dict[str, str]:
        """Analyze the scene context and setting"""
        caption_lower = caption.lower()
        
        # Location/Setting
        location = 'unknown'
        if any(word in caption_lower for word in ['kitchen', 'bedroom', 'living room', 'bathroom', 'office']):
            location = 'indoor'
        elif any(word in caption_lower for word in ['park', 'street', 'beach', 'forest', 'garden', 'outdoor']):
            location = 'outdoor'
        elif any(word in caption_lower for word in ['restaurant', 'store', 'school', 'hospital']):
            location = 'public indoor'
        
        # Time of day
        time_of_day = 'unknown'
        if any(word in caption_lower for word in ['morning', 'dawn', 'sunrise']):
            time_of_day = 'morning'
        elif any(word in caption_lower for word in ['afternoon', 'noon', 'day', 'daylight']):
            time_of_day = 'day'
        elif any(word in caption_lower for word in ['evening', 'sunset', 'dusk']):
            time_of_day = 'evening'
        elif any(word in caption_lower for word in ['night', 'dark', 'nighttime']):
            time_of_day = 'night'
        
        return {
            'location': location,
            'time_of_day': time_of_day
        }
    
    def _calculate_caption_confidence(self, image: Image.Image, caption: str) -> float:
        """Calculate confidence score for the generated caption"""
        try:
            # Use CLIP to calculate image-text similarity
            inputs = self.clip_processor(text=[caption], images=image, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.clip_model(**inputs)
                logits_per_image = outputs.logits_per_image
                confidence = torch.softmax(logits_per_image, dim=1)[0][0].item()
            
            return min(confidence, 1.0)  # Ensure confidence is <= 1.0
            
        except Exception as e:
            logger.warning(f"Failed to calculate confidence: {e}")
            return 0.5  # Default confidence
    
    def test_captioning(self, image_path: str) -> None:
        """Test the captioning system with an image"""
        print(f"\n🧪 Testing Image Captioning with: {image_path}")
        print("=" * 60)
        
        if not os.path.exists(image_path):
            print(f"❌ Image not found: {image_path}")
            return
        
        result = self.generate_detailed_caption(image_path)
        
        if 'error' in result:
            print(f"❌ Error: {result['error']}")
            return
        
        print(f"📝 Base Caption: {result['base_caption']}")
        print(f"🎯 Confidence: {result['confidence']:.2%}")
        
        print(f"\n🔍 Conditional Captions:")
        for aspect, caption in result['conditional_captions'].items():
            print(f"  {aspect.capitalize()}: {caption}")
        
        print(f"\n👥 People Analysis:")
        people = result['analysis']['people_detected']
        print(f"  Present: {people['present']}")
        print(f"  Gender: {people['gender']}")
        print(f"  Age Group: {people['age_group']}")
        print(f"  Count: {people['count']}")
        
        print(f"\n🏃 Actions: {result['analysis']['actions_detected']}")
        print(f"📦 Objects: {result['analysis']['objects_detected']}")
        
        print(f"\n🌍 Scene Context:")
        context = result['analysis']['scene_context']
        print(f"  Location: {context['location']}")
        print(f"  Time: {context['time_of_day']}")

# Example usage and testing
if __name__ == "__main__":
    engine = ImageCaptioningEngine()
    
    # Test with available images
    test_images = [
        "../test_images/cat.jpeg",
        "../test_images/dog.jpeg", 
        "../test_images/thomas.jpg"
    ]
    
    for image_path in test_images:
        if os.path.exists(image_path):
            engine.test_captioning(image_path)
        else:
            print(f"⚠️ Test image not found: {image_path}")