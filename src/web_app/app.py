#!/usr/bin/env python3
"""
Text-to-Image Relevance Checker - Flask Web Application
A sophisticated system that analyzes if text descriptions match image content
"""

import os
import sys
import json
import uuid
from datetime import datetime
from pathlib import Path
import logging

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from flask import Flask, render_template, request, jsonify, redirect, url_for
from werkzeug.utils import secure_filename
from PIL import Image

# Import our AI modules
from ai_models.image_captioning import ImageCaptioningEngine
from ai_models.semantic_analyzer import SemanticSimilarityAnalyzer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'text_image_relevance_checker_2025'

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff', 'webp'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Global AI engines
captioning_engine = None
similarity_analyzer = None

def initialize_ai_engines():
    """Initialize AI engines for image captioning and similarity analysis"""
    global captioning_engine, similarity_analyzer
    
    try:
        logger.info("🤖 Initializing AI engines...")
        
        # Initialize image captioning engine
        captioning_engine = ImageCaptioningEngine()
        logger.info("✅ Image captioning engine initialized")
        
        # Initialize semantic similarity analyzer
        similarity_analyzer = SemanticSimilarityAnalyzer()
        logger.info("✅ Semantic similarity analyzer initialized")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize AI engines: {e}")
        return False

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_relevance():
    """Analyze text-to-image relevance"""
    try:
        logger.info("🔍 Starting relevance analysis...")
        
        # Validate input
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        user_text = request.form.get('text', '').strip()
        
        if file.filename == '':
            return jsonify({'error': 'No image file selected'}), 400
        
        if not user_text:
            return jsonify({'error': 'Please provide a text description'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Please upload an image.'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4()}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Ensure upload directory exists
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(filepath)
        
        logger.info(f"📁 Image saved: {filepath}")
        logger.info(f"📝 User text: '{user_text}'")
        
        # Generate image caption using AI
        logger.info("🎨 Generating image caption...")
        caption_data = captioning_engine.generate_detailed_caption(filepath)
        
        if 'error' in caption_data:
            logger.error(f"Caption generation failed: {caption_data['error']}")
            return jsonify({'error': f"Failed to analyze image: {caption_data['error']}"}), 500
        
        logger.info(f"✅ Generated caption: {caption_data['base_caption']}")
        
        # Analyze semantic similarity
        logger.info("🧠 Analyzing semantic relevance...")
        relevance_analysis = similarity_analyzer.analyze_relevance(user_text, caption_data)
        
        if 'error' in relevance_analysis:
            logger.error(f"Relevance analysis failed: {relevance_analysis['error']}")
            return jsonify({'error': f"Failed to analyze relevance: {relevance_analysis['error']}"}), 500
        
        logger.info(f"✅ Relevance score: {relevance_analysis['overall_relevance_score']:.1%}")
        
        # Prepare response in the format expected by the JavaScript frontend
        # Extract the actual field names from the returned data
        overall_score = relevance_analysis.get('overall_relevance_score', 0) * 100
        relevance_level = relevance_analysis.get('relevance_level', 'Not Relevant')
        
        # Extract contradictions - they may be nested in the contradictions dict
        contradictions_data = relevance_analysis.get('contradictions', {})
        if isinstance(contradictions_data, dict):
            contradictions = contradictions_data.get('contradictions', [])
        else:
            contradictions = contradictions_data if isinstance(contradictions_data, list) else []
        
        # Get semantic similarity score
        semantic_data = relevance_analysis.get('semantic_similarity', {})
        similarity_score = semantic_data.get('base_caption', 0) * 100 if isinstance(semantic_data, dict) else 0
        
        response = {
            'success': True,
            'overall_score': overall_score,
            'relevance_level': relevance_level,
            'generated_caption': caption_data.get('base_caption', 'No caption available'),
            'detected_objects': caption_data.get('analysis', {}).get('detected_objects', []),
            'people_count': caption_data.get('analysis', {}).get('people_count', 0),
            'detected_actions': caption_data.get('analysis', {}).get('detected_actions', []),
            'contradictions': contradictions,
            'similarity_score': similarity_score,
            'explanation': relevance_analysis.get('explanation', 'No explanation available'),
            'user_text': user_text,
            'timestamp': datetime.now().isoformat()
        }
        
        # Clean up uploaded file
        try:
            os.remove(filepath)
            logger.info("🗑️ Temporary file cleaned up")
        except Exception as cleanup_error:
            logger.warning(f"Failed to cleanup temp file: {cleanup_error}")
        
        logger.info("🎉 Analysis completed successfully")
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    global captioning_engine, similarity_analyzer
    
    return jsonify({
        'status': 'healthy',
        'captioning_engine_loaded': captioning_engine is not None,
        'similarity_analyzer_loaded': similarity_analyzer is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/test')
def test_page():
    """Test page with example scenarios"""
    return render_template('test.html')

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({'error': 'File too large. Maximum size is 16MB.'}), 413

@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return render_template('404.html'), 404

@app.errorhandler(500)
def server_error(e):
    """Handle 500 errors"""
    return jsonify({'error': 'Internal server error. Please try again.'}), 500

# Initialize AI engines when module is imported
logger.info("🚀 Starting Text-to-Image Relevance Checker...")
if not initialize_ai_engines():
    logger.error("❌ Failed to initialize AI engines. Application may not work properly.")

if __name__ == '__main__':
    print("🌐 Text-to-Image Relevance Checker")
    print("=" * 50)
    print("📋 Features:")
    print("  • Advanced image captioning with BLIP AI")
    print("  • Semantic similarity analysis") 
    print("  • Gender, action, and context detection")
    print("  • Twitter-like responsive UI")
    print("  • Real-time relevance scoring")
    print()
    print("🎯 Example Use Cases:")
    print("  ✅ 'Girl eating apple' + girl eating apple image → Highly Relevant")
    print("  ❌ 'Boy eating apple' + girl eating apple image → Not Relevant (gender mismatch)")
    print("  ❌ 'Girl drinking water' + girl eating apple image → Not Relevant (action mismatch)")
    print()
    print("🌐 Access the app at: http://127.0.0.1:5000")
    print("⚡ Press Ctrl+C to stop the server")
    print("=" * 50)
    
    if captioning_engine and similarity_analyzer:
        print("✅ AI engines ready!")
        app.run(debug=True, host='127.0.0.1', port=5000)
    else:
        print("❌ AI engines failed to initialize. Please check the logs.")