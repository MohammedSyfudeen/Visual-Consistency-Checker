#!/usr/bin/env python3
"""
Semantic Similarity Analyzer
Compares user text descriptions with AI-generated image captions to determine relevance
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re
import logging
from typing import Dict, List, Tuple, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SemanticSimilarityAnalyzer:
    """
    Advanced semantic similarity analysis for text-to-image relevance checking
    """
    
    def __init__(self):
        self.sentence_model = None
        self.lemmatizer = WordNetLemmatizer()
        self._model_loaded = False
        
        # Download required NLTK data
        self._download_nltk_data()
    
    def _download_nltk_data(self):
        """Download required NLTK data"""
        try:
            import nltk.data
            # Check if punkt is already available
            try:
                nltk.data.find('tokenizers/punkt')
                logger.info("NLTK punkt tokenizer already available")
            except LookupError:
                logger.info("Downloading NLTK punkt tokenizer...")
                nltk.download('punkt', quiet=True)
            
            # Try to download other data quietly
            for dataset in ['stopwords', 'wordnet', 'averaged_perceptron_tagger']:
                try:
                    nltk.download(dataset, quiet=True)
                except:
                    logger.warning(f"Could not download {dataset}, continuing without it")
                    
        except Exception as e:
            logger.warning(f"Failed to download NLTK data: {e}")
            logger.info("NLTK functionality may be limited, but core analysis will still work")
    
    def _load_model(self):
        """Load the sentence transformer model"""
        if self._model_loaded:
            return
        
        try:
            logger.info("Loading sentence transformer model...")
            # Use a model trained on diverse text for better semantic understanding
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            self._model_loaded = True
            logger.info("✅ Semantic similarity model loaded successfully!")
        except Exception as e:
            logger.error(f"Failed to load sentence transformer: {e}")
            raise
    
    def analyze_relevance(self, user_text: str, image_caption_data: Dict) -> Dict[str, any]:
        """
        Analyze relevance between user text and image caption data
        
        Args:
            user_text: User's text description
            image_caption_data: Dictionary from image captioning engine
            
        Returns:
            Comprehensive relevance analysis
        """
        self._load_model()
        
        try:
            # Extract captions and analysis data
            base_caption = image_caption_data.get('base_caption', '')
            conditional_captions = image_caption_data.get('conditional_captions', {})
            analysis = image_caption_data.get('analysis', {})
            
            # Perform multi-level analysis
            semantic_scores = self._calculate_semantic_similarity(user_text, base_caption, conditional_captions)
            keyword_analysis = self._analyze_keywords(user_text, base_caption, analysis)
            context_analysis = self._analyze_context_consistency(user_text, analysis)
            contradiction_check = self._check_contradictions(user_text, analysis)
            
            # Calculate overall relevance score
            overall_score = self._calculate_overall_relevance(
                semantic_scores, keyword_analysis, context_analysis, contradiction_check
            )
            
            # Generate detailed explanation
            explanation = self._generate_explanation(
                user_text, base_caption, semantic_scores, keyword_analysis, 
                context_analysis, contradiction_check, overall_score
            )
            
            return {
                'overall_relevance_score': overall_score,
                'relevance_level': self._get_relevance_level(overall_score),
                'semantic_similarity': semantic_scores,
                'keyword_analysis': keyword_analysis,
                'context_analysis': context_analysis,
                'contradictions': contradiction_check,
                'explanation': explanation,
                'user_text': user_text,
                'image_caption': base_caption
            }
            
        except Exception as e:
            logger.error(f"Failed to analyze relevance: {e}")
            return {
                'overall_relevance_score': 0.0,
                'relevance_level': 'Error',
                'explanation': f"Analysis failed: {str(e)}",
                'error': str(e)
            }
    
    def _calculate_semantic_similarity(self, user_text: str, base_caption: str, conditional_captions: Dict) -> Dict[str, float]:
        """Calculate semantic similarity scores"""
        similarities = {}
        
        # Base caption similarity
        if base_caption:
            similarities['base_caption'] = self._compute_similarity(user_text, base_caption)
        
        # Conditional caption similarities
        for aspect, caption in conditional_captions.items():
            if caption:
                similarities[f'conditional_{aspect}'] = self._compute_similarity(user_text, caption)
        
        # Combined caption similarity
        all_captions = [base_caption] + list(conditional_captions.values())
        combined_caption = ' '.join(filter(None, all_captions))
        if combined_caption:
            similarities['combined'] = self._compute_similarity(user_text, combined_caption)
        
        return similarities
    
    def _compute_similarity(self, text1: str, text2: str) -> float:
        """Compute cosine similarity between two texts"""
        if not text1 or not text2:
            return 0.0
        
        try:
            embeddings = self.sentence_model.encode([text1, text2])
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            return float(similarity)
        except Exception as e:
            logger.warning(f"Failed to compute similarity: {e}")
            return 0.0
    
    def _analyze_keywords(self, user_text: str, caption: str, analysis: Dict) -> Dict[str, any]:
        """Analyze keyword matches and mismatches"""
        user_keywords = self._extract_keywords(user_text)
        caption_keywords = self._extract_keywords(caption)
        
        # People-related keywords
        people_analysis = analysis.get('people_detected', {})
        user_people_info = self._extract_people_info(user_text)
        
        # Action keywords
        detected_actions = analysis.get('actions_detected', [])
        user_actions = self._extract_actions(user_text)
        
        # Object keywords
        detected_objects = analysis.get('objects_detected', [])
        user_objects = self._extract_objects(user_text)
        
        return {
            'keyword_overlap': len(set(user_keywords) & set(caption_keywords)) / max(len(user_keywords), 1),
            'people_match': self._compare_people_info(user_people_info, people_analysis),
            'action_match': self._compare_lists(user_actions, detected_actions),
            'object_match': self._compare_lists(user_objects, detected_objects),
            'user_keywords': user_keywords,
            'caption_keywords': caption_keywords
        }
    
    def _analyze_context_consistency(self, user_text: str, analysis: Dict) -> Dict[str, any]:
        """Analyze contextual consistency"""
        scene_context = analysis.get('scene_context', {})
        user_context = self._extract_context_info(user_text)
        
        return {
            'location_consistency': self._compare_context(user_context.get('location'), scene_context.get('location')),
            'time_consistency': self._compare_context(user_context.get('time'), scene_context.get('time_of_day')),
            'user_context': user_context,
            'detected_context': scene_context
        }
    
    def _check_contradictions(self, user_text: str, analysis: Dict) -> Dict[str, any]:
        """Check for direct contradictions"""
        contradictions = []
        
        # Gender contradictions
        people_info = analysis.get('people_detected', {})
        user_people = self._extract_people_info(user_text)
        
        if people_info.get('gender') and user_people.get('gender'):
            if people_info['gender'] != user_people['gender']:
                contradictions.append({
                    'type': 'gender',
                    'user_claim': user_people['gender'],
                    'image_shows': people_info['gender'],
                    'severity': 'high'
                })
        
        # Action contradictions
        detected_actions = analysis.get('actions_detected', [])
        user_actions = self._extract_actions(user_text)
        
        conflicting_actions = set(user_actions) - set(detected_actions)
        if conflicting_actions and detected_actions:
            contradictions.append({
                'type': 'action',
                'user_claim': list(conflicting_actions),
                'image_shows': detected_actions,
                'severity': 'medium'
            })
        
        # Object contradictions
        detected_objects = analysis.get('objects_detected', [])
        user_objects = self._extract_objects(user_text)
        
        missing_objects = set(user_objects) - set(detected_objects)
        if missing_objects and len(missing_objects) > len(user_objects) * 0.5:  # More than 50% missing
            contradictions.append({
                'type': 'objects',
                'user_claim': list(missing_objects),
                'image_shows': detected_objects,
                'severity': 'medium'
            })
        
        return {
            'has_contradictions': len(contradictions) > 0,
            'contradiction_count': len(contradictions),
            'contradictions': contradictions
        }
    
    def _calculate_overall_relevance(self, semantic_scores: Dict, keyword_analysis: Dict, 
                                   context_analysis: Dict, contradiction_check: Dict) -> float:
        """Calculate overall relevance score"""
        # Weighted scoring system - more weight on semantic similarity for better matches
        weights = {
            'semantic': 0.5,  # Increased from 0.4
            'keywords': 0.3,
            'context': 0.1,   # Reduced from 0.2
            'contradictions': 0.1
        }
        
        # Semantic score (average of all similarities)
        semantic_score = np.mean(list(semantic_scores.values())) if semantic_scores else 0.0
        
        # Keyword score (weighted average)
        keyword_score = (
            keyword_analysis.get('keyword_overlap', 0) * 0.2 +
            keyword_analysis.get('people_match', 0) * 0.3 +
            keyword_analysis.get('action_match', 0) * 0.3 +
            keyword_analysis.get('object_match', 0) * 0.2
        )
        
        # Context score
        context_score = (
            context_analysis.get('location_consistency', 0.5) * 0.5 +
            context_analysis.get('time_consistency', 0.5) * 0.5
        )
        
        # Contradiction penalty - reduced to be less harsh
        contradiction_penalty = 0.0
        if contradiction_check.get('has_contradictions', False):
            for contradiction in contradiction_check.get('contradictions', []):
                if contradiction['severity'] == 'high':
                    contradiction_penalty += 0.2  # Reduced from 0.3
                elif contradiction['severity'] == 'medium':
                    contradiction_penalty += 0.1  # Reduced from 0.2
                else:
                    contradiction_penalty += 0.05  # Reduced from 0.1
        
        # Calculate weighted score
        overall_score = (
            semantic_score * weights['semantic'] +
            keyword_score * weights['keywords'] +
            context_score * weights['context']
        ) - (contradiction_penalty * weights['contradictions'])
        
        # Bonus for good core matches (when semantic similarity is high)
        if semantic_score > 0.6:
            core_bonus = (semantic_score - 0.6) * 0.2  # Up to 0.08 bonus
            overall_score += core_bonus
        
        return max(0.0, min(1.0, overall_score))  # Clamp between 0 and 1
    
    def _get_relevance_level(self, score: float) -> str:
        """Convert score to relevance level with more user-friendly thresholds"""
        if score >= 0.75:
            return "Highly Relevant"
        elif score >= 0.55:
            return "Relevant" 
        elif score >= 0.35:
            return "Partially Relevant"
        elif score >= 0.15:
            return "Slightly Relevant"
        else:
            return "Not Relevant"
    
    def _generate_explanation(self, user_text: str, caption: str, semantic_scores: Dict,
                            keyword_analysis: Dict, context_analysis: Dict, 
                            contradiction_check: Dict, overall_score: float) -> str:
        """Generate human-readable explanation"""
        explanation = []
        
        explanation.append(f"Overall Relevance: {self._get_relevance_level(overall_score)} ({overall_score:.1%})")
        explanation.append("")
        
        # Semantic similarity
        if semantic_scores:
            max_sim = max(semantic_scores.values())
            explanation.append(f"📝 Semantic Similarity: {max_sim:.1%}")
        
        # Contradictions
        if contradiction_check.get('has_contradictions', False):
            explanation.append("⚠️ Contradictions Found:")
            for contradiction in contradiction_check['contradictions']:
                explanation.append(f"  • {contradiction['type'].capitalize()}: You mentioned '{contradiction['user_claim']}' but image shows '{contradiction['image_shows']}'")
        
        # Matches
        people_match = keyword_analysis.get('people_match', 0)
        if people_match > 0.8:
            explanation.append("✅ People description matches well")
        elif people_match < 0.3:
            explanation.append("❌ People description doesn't match")
        
        action_match = keyword_analysis.get('action_match', 0)
        if action_match > 0.5:
            explanation.append("✅ Actions described are consistent")
        elif action_match == 0:
            explanation.append("❌ Actions mentioned are not visible in the image")
        
        return "\n".join(explanation)
    
    # Helper methods for text analysis
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract meaningful keywords from text"""
        try:
            stop_words = set(stopwords.words('english'))
            words = word_tokenize(text.lower())
            keywords = [self.lemmatizer.lemmatize(word) for word in words 
                       if word.isalpha() and word not in stop_words and len(word) > 2]
            return keywords
        except:
            return text.lower().split()
    
    def _extract_people_info(self, text: str) -> Dict[str, str]:
        """Extract people-related information from text"""
        text_lower = text.lower()
        
        gender = None
        if any(word in text_lower for word in ['woman', 'girl', 'lady', 'female', 'she', 'her']):
            gender = 'female'
        elif any(word in text_lower for word in ['man', 'boy', 'guy', 'male', 'he', 'his', 'him']):
            gender = 'male'
        
        age_group = None
        if any(word in text_lower for word in ['child', 'kid', 'baby', 'boy', 'girl']):
            age_group = 'child'
        elif any(word in text_lower for word in ['woman', 'man', 'adult']):
            age_group = 'adult'
        
        return {'gender': gender, 'age_group': age_group}
    
    def _extract_actions(self, text: str) -> List[str]:
        """Extract actions from text"""
        text_lower = text.lower()
        actions = []
        
        action_keywords = [
            'eating', 'drinking', 'walking', 'running', 'sitting', 'standing',
            'playing', 'reading', 'writing', 'cooking', 'sleeping', 'working',
            'dancing', 'singing', 'jumping', 'swimming', 'driving', 'riding'
        ]
        
        for action in action_keywords:
            if action in text_lower:
                actions.append(action)
        
        return actions
    
    def _extract_objects(self, text: str) -> List[str]:
        """Extract objects from text"""
        text_lower = text.lower()
        objects = []
        
        object_keywords = [
            'apple', 'banana', 'orange', 'food', 'drink', 'water', 'coffee',
            'book', 'phone', 'computer', 'car', 'bike', 'ball', 'chair', 'table'
        ]
        
        for obj in object_keywords:
            if obj in text_lower:
                objects.append(obj)
        
        return objects
    
    def _extract_context_info(self, text: str) -> Dict[str, str]:
        """Extract context information from text"""
        text_lower = text.lower()
        
        location = None
        if any(word in text_lower for word in ['kitchen', 'bedroom', 'office', 'indoor']):
            location = 'indoor'
        elif any(word in text_lower for word in ['park', 'street', 'outdoor', 'garden']):
            location = 'outdoor'
        
        return {'location': location}
    
    def _compare_people_info(self, user_info: Dict, detected_info: Dict) -> float:
        """Compare people information"""
        score = 0.0
        total_aspects = 0
        
        if user_info.get('gender') and detected_info.get('gender'):
            total_aspects += 1
            if user_info['gender'] == detected_info['gender']:
                score += 1.0
        
        if user_info.get('age_group') and detected_info.get('age_group'):
            total_aspects += 1
            if user_info['age_group'] == detected_info['age_group']:
                score += 1.0
        
        return score / max(total_aspects, 1)
    
    def _compare_lists(self, list1: List, list2: List) -> float:
        """Compare two lists and return overlap ratio"""
        if not list1 and not list2:
            return 1.0
        if not list1 or not list2:
            return 0.0
        
        overlap = len(set(list1) & set(list2))
        total = len(set(list1) | set(list2))
        return overlap / total if total > 0 else 0.0
    
    def _compare_context(self, user_context: str, detected_context: str) -> float:
        """Compare context information"""
        if not user_context or not detected_context:
            return 0.5  # Neutral when no context available
        
        return 1.0 if user_context == detected_context else 0.0

# Testing function
if __name__ == "__main__":
    analyzer = SemanticSimilarityAnalyzer()
    
    # Test with sample data
    sample_caption_data = {
        'base_caption': 'a young woman eating a red apple in a kitchen',
        'conditional_captions': {
            'gender': 'woman eating',
            'action': 'eating an apple',
            'object': 'apple'
        },
        'analysis': {
            'people_detected': {'present': True, 'gender': 'female', 'age_group': 'adult'},
            'actions_detected': ['eating'],
            'objects_detected': ['apple'],
            'scene_context': {'location': 'indoor'}
        }
    }
    
    test_cases = [
        "A girl is eating an apple",  # Should be relevant
        "The boy is eating apple",    # Should detect gender contradiction  
        "A girl is drinking water"    # Should detect action contradiction
    ]
    
    print("🧪 Testing Semantic Similarity Analyzer")
    print("=" * 60)
    
    for i, user_text in enumerate(test_cases, 1):
        print(f"\nTest {i}: '{user_text}'")
        result = analyzer.analyze_relevance(user_text, sample_caption_data)
        print(f"Score: {result['overall_relevance_score']:.1%} - {result['relevance_level']}")
        print(f"Explanation: {result['explanation']}")