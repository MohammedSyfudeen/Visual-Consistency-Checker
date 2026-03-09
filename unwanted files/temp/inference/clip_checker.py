"""
Visual Story Consistency Checker - CLIP-based Inference Module

This module implements a CLIP-based similarity checker that computes embeddings
for images and text captions, then determines consistency based on cosine similarity.
"""

import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConsistencyChecker:
    """CLIP-based visual-story consistency checker with proper resource management"""
    
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        """
        Initialize the consistency checker with CLIP model
        
        Args:
            model_name: HuggingFace model identifier for CLIP
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.processor = None
        self._prediction_count = 0
        
        logger.info(f"Loading CLIP model: {model_name} on {self.device}")
        
        try:
            self.model = CLIPModel.from_pretrained(model_name)
            self.processor = CLIPProcessor.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            
            logger.info("CLIP model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load CLIP model: {e}")
            raise
    
    def __enter__(self):
        """Context manager entry"""
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup"""
        self.cleanup_resources()
        
    def __del__(self):
        """Destructor with cleanup"""
        try:
            self.cleanup_resources()
        except:
            pass  # Ignore errors during destruction
    
    def compute_similarity(self, image_path: str, caption: str) -> float:
        """
        Compute cosine similarity between image and caption embeddings with proper resource cleanup
        
        Args:
            image_path: Path to image file
            caption: Text caption to compare
            
        Returns:
            Similarity score between 0 and 1
        """
        image = None
        inputs = None
        
        try:
            # Load and preprocess image with proper context management
            image = Image.open(image_path).convert('RGB')
            
            # Process inputs
            inputs = self.processor(
                text=[caption], 
                images=[image], 
                return_tensors="pt", 
                padding=True
            )
            
            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get embeddings with proper memory management
            with torch.no_grad():
                outputs = self.model(**inputs)
                image_embeds = outputs.image_embeds
                text_embeds = outputs.text_embeds
                
                # Normalize embeddings
                image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
                text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
                
                # Compute cosine similarity and immediately extract value
                similarity = torch.cosine_similarity(image_embeds, text_embeds).item()
                
                # Clear intermediate tensors from memory
                del image_embeds, text_embeds, outputs
                
            # Clear GPU cache if using CUDA
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error computing similarity: {e}")
            return 0.0
            
        finally:
            # Ensure proper cleanup regardless of success/failure
            try:
                if image is not None:
                    image.close()
                    
                if inputs is not None:
                    # Clear input tensors from memory
                    for key in inputs:
                        if hasattr(inputs[key], 'cpu'):
                            inputs[key] = inputs[key].cpu()
                    del inputs
                    
                # Force garbage collection
                import gc
                gc.collect()
                
                # Additional GPU memory cleanup
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    
            except Exception as cleanup_error:
                logger.warning(f"Error during cleanup: {cleanup_error}")
    
    def check_consistency(self, image_path: str, caption: str, threshold: float = 0.22) -> Dict[str, Any]:
        """
        Check visual-story consistency between image and caption with automatic cleanup
        
        Args:
            image_path: Path to image file
            caption: Text caption to check
            threshold: Similarity threshold for consistency (default: 0.22)
            
        Returns:
            Dictionary with consistency result, score, and explanation
        """
        try:
            # Increment prediction counter
            self._prediction_count += 1
            
            # Reset model state periodically to prevent accumulation
            if self._prediction_count % 10 == 0:
                self.reset_model_state()
                logger.debug(f"Auto-reset after {self._prediction_count} predictions")
            
            similarity = self.compute_similarity(image_path, caption)
            
            # Determine consistency with improved CLIP-specific thresholds
            is_consistent = similarity >= threshold
            
            # Generate explanation with better CLIP score ranges
            if similarity >= 0.30:
                explanation = "High consistency - image and caption align very well"
                confidence = "High"
            elif similarity >= 0.22:
                explanation = "Good consistency - image and caption have strong alignment"
                confidence = "Medium-High"
            elif similarity >= 0.18:
                explanation = "Moderate consistency - image and caption have some alignment"
                confidence = "Medium"
            elif similarity >= 0.12:
                explanation = "Low consistency - image and caption have minimal alignment"
                confidence = "Low"
            else:
                explanation = "Very low consistency - image and caption appear unrelated"
                confidence = "Very Low"
            
            result = {
                "consistent": is_consistent,
                "similarity_score": round(similarity, 3),
                "confidence": confidence,
                "explanation": explanation,
                "threshold_used": threshold,
                "prediction_count": self._prediction_count
            }
            
            # Cleanup after each prediction if using GPU to prevent memory buildup
            if torch.cuda.is_available():
                self.cleanup_resources()
                
            return result
            
        except Exception as e:
            logger.error(f"Error in consistency check: {e}")
            # Ensure cleanup even on error
            self.cleanup_resources()
            
            return {
                "consistent": False,
                "similarity_score": 0.0,
                "confidence": "Error",
                "explanation": f"Error during processing: {str(e)}",
                "threshold_used": threshold,
                "prediction_count": self._prediction_count
            }
    
    def batch_check(self, image_caption_pairs: list, threshold: float = 0.25) -> list:
        """
        Check consistency for multiple image-caption pairs with proper resource management
        
        Args:
            image_caption_pairs: List of (image_path, caption) tuples
            threshold: Similarity threshold for consistency
            
        Returns:
            List of consistency results
        """
        results = []
        
        try:
            for i, (image_path, caption) in enumerate(image_caption_pairs):
                logger.info(f"Processing pair {i+1}/{len(image_caption_pairs)}")
                
                # Process single pair
                result = self.check_consistency(image_path, caption, threshold)
                result['image_path'] = image_path
                result['caption'] = caption
                results.append(result)
                
                # Clean up resources after each prediction to prevent accumulation
                if i % 5 == 0 or i == len(image_caption_pairs) - 1:  # Cleanup every 5 predictions or at the end
                    self.cleanup_resources()
                    logger.debug(f"Cleaned up resources after processing {i+1} pairs")
        
        except Exception as e:
            logger.error(f"Error in batch processing: {e}")
            # Ensure cleanup even if there's an error
            self.cleanup_resources()
            
        finally:
            # Final cleanup
            self.cleanup_resources()
            
        return results
    
    def cleanup_resources(self):
        """
        Clean up model resources and free memory
        Call this method between prediction sessions to prevent memory leaks
        """
        try:
            # Clear any cached gradients
            if hasattr(self.model, 'zero_grad'):
                self.model.zero_grad()
            
            # Clear GPU cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                
            # Force garbage collection
            import gc
            gc.collect()
            
            logger.info("Resources cleaned up successfully")
            
        except Exception as e:
            logger.warning(f"Error during resource cleanup: {e}")
    
    def reset_model_state(self):
        """
        Reset model to clean state between predictions
        """
        try:
            # Ensure model is in eval mode
            self.model.eval()
            
            # Clear any potential state
            with torch.no_grad():
                if hasattr(self.model, 'reset_parameters'):
                    # Some models have reset methods, but CLIP typically doesn't need this
                    pass
                    
            self.cleanup_resources()
            logger.info("Model state reset successfully")
            
        except Exception as e:
            logger.warning(f"Error resetting model state: {e}")

# Convenience function for simple usage with proper resource management
def check_image_caption_consistency(image_path: str, caption: str, threshold: float = 0.25) -> Dict[str, Any]:
    """
    Simple function to check consistency between an image and caption with automatic cleanup
    
    Args:
        image_path: Path to image file
        caption: Text caption to check
        threshold: Similarity threshold for consistency
        
    Returns:
        Dictionary with consistency result
    """
    with ConsistencyChecker() as checker:
        return checker.check_consistency(image_path, caption, threshold)

if __name__ == "__main__":
    # Example usage
    checker = ConsistencyChecker()
    
    # Test with a sample (you'll need to have an actual image file)
    result = checker.check_consistency(
        "data/images/sample_child_park.jpg", 
        "A child playing with a red ball in a park"
    )
    
    print("Consistency Check Result:")
    print(f"Consistent: {result['consistent']}")
    print(f"Similarity Score: {result['similarity_score']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Explanation: {result['explanation']}")