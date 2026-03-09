#!/usr/bin/env python3
"""
Visual Story Consistency Checker - Flask Web Application

A web-based tool for checking consistency between images and text descriptions
using various AI models including CLIP, YOLO, and Mock checkers.
"""

# =============================================================================
# IMPORTS
# =============================================================================
from pathlib import Path
from flask import Flask, request, render_template_string
import sys
import time

# =============================================================================
# CONFIGURATION
# =============================================================================

# Add inference module to path
sys.path.append(str(Path(__file__).resolve().parents[1] / 'inference'))

# Application paths
BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / 'data'

# =============================================================================
# MODEL INITIALIZATION
# =============================================================================

# Try to load available consistency checker
try:
    from mock_checker import MockConsistencyChecker as ConsistencyChecker
    CHECKER_TYPE = "Mock Mode"
    print("✅ Using mock consistency checker for demonstration")
except ImportError:
    print("❌ No consistency checker available")
    ConsistencyChecker = None
    CHECKER_TYPE = "None"

# =============================================================================
# FLASK APP SETUP
# =============================================================================

app = Flask(__name__)

# Global checker variables
checker = None
checker_initialization_error = None

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def initialize_checker():
    """Initialize consistency checker with proper error handling and cleanup."""
    global checker, checker_initialization_error
    
    if ConsistencyChecker and checker is None:
        try:
            checker = ConsistencyChecker()
            print(f"✅ {CHECKER_TYPE} consistency checker initialized successfully")
            checker_initialization_error = None
        except Exception as e:
            print(f"❌ Failed to initialize {CHECKER_TYPE} checker: {e}")
            checker_initialization_error = str(e)
            checker = None
    
    return checker


def cleanup_checker():
    """Cleanup checker resources to prevent memory leaks."""
    global checker
    if checker and hasattr(checker, 'cleanup_resources'):
        try:
            checker.cleanup_resources()
            print("🧹 Checker resources cleaned up")
        except Exception as e:
            print(f"⚠️ Warning: Error during checker cleanup: {e}")


def generate_recommendations(score, detected_objects=None):
    """Generate helpful recommendations based on consistency score and detected objects."""
    recommendations = []
    
    if score < 0.15:
        recommendations.extend([
            "Try describing the main subject or object in the image",
            "Include visible actions, poses, or activities",
            "Mention the setting or background if relevant"
        ])
        
        # Add object-specific recommendations
        if detected_objects:
            recommendations.append(f"Consider mentioning these detected objects: {', '.join(detected_objects[:3])}")
            
    elif score < 0.25:
        recommendations.extend([
            "Good match! Try adding more specific details",
            "Consider mentioning colors, positions, or expressions"
        ])
        
        # Add specific object recommendations for medium scores
        if detected_objects:
            recommendations.append(f"Detected objects include: {', '.join(detected_objects[:3])}")
            
    else:
        recommendations.append("Great consistency! Your caption accurately describes the image.")
        
        # Show what was detected for high-scoring matches
        if detected_objects:
            recommendations.append(f"Successfully matched with detected objects: {', '.join(detected_objects[:3])}")
    
    return recommendations


def save_uploaded_image(image_file):
    """Save uploaded image with unique filename and return path."""
    # Ensure images directory exists
    (DATA_DIR / 'images').mkdir(parents=True, exist_ok=True)
    
    # Create unique filename to prevent conflicts
    timestamp = int(time.time() * 1000)
    file_ext = Path(image_file.filename).suffix.lower()
    unique_filename = f"upload_{timestamp}{file_ext}"
    save_path = DATA_DIR / 'images' / unique_filename
    
    image_file.save(save_path)
    return save_path


def cleanup_temp_file(file_path):
    """Clean up temporary uploaded file."""
    try:
        if file_path.exists():
            file_path.unlink()
            print(f"🗑️ Cleaned up temporary file: {file_path.name}")
    except Exception as cleanup_error:
        print(f"⚠️ Warning: Could not cleanup temporary file {file_path}: {cleanup_error}")


# Initialize checker on startup
initialize_checker()

# =============================================================================
# HTML TEMPLATE
# =============================================================================

TEMPLATE = '''
<!doctype html>
<html>
<head>
    <title>Visual Story Consistency Checker</title>
    <style>
        body { 
            font-family: Arial, sans-serif; 
            max-width: 800px; 
            margin: 0 auto; 
            padding: 20px; 
            background-color: #f8f9fa;
        }
        .container {
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .form-group { margin-bottom: 15px; }
        .form-group label { 
            display: block; 
            margin-bottom: 5px; 
            font-weight: bold; 
            color: #333;
        }
        .form-group input[type="file"], .form-group input[type="text"] { 
            width: 100%; 
            padding: 12px; 
            border: 2px solid #ddd; 
            border-radius: 6px; 
            font-size: 14px;
            transition: border-color 0.3s;
        }
        .form-group input[type="file"]:focus, .form-group input[type="text"]:focus {
            border-color: #007bff;
            outline: none;
        }
        .form-group input[type="submit"] { 
            background: #007bff; 
            color: white; 
            padding: 12px 24px; 
            border: none; 
            border-radius: 6px; 
            cursor: pointer; 
            font-size: 16px;
            font-weight: bold;
            transition: background-color 0.3s;
        }
        .form-group input[type="submit"]:hover { background: #0056b3; }
        .result { 
            margin-top: 20px; 
            padding: 20px; 
            border-radius: 8px; 
            border-left: 5px solid;
        }
        .result.consistent { 
            background: #d4edda; 
            border-left-color: #28a745; 
            color: #155724; 
        }
        .result.inconsistent { 
            background: #f8d7da; 
            border-left-color: #dc3545; 
            color: #721c24; 
        }
        .result.error { 
            background: #fff3cd; 
            border-left-color: #ffc107; 
            color: #856404; 
        }
        .result.initial { display: none; }
        .score { 
            font-size: 1.3em; 
            font-weight: bold; 
            margin-bottom: 15px; 
        }
        .mode-indicator { 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px; 
            border-radius: 8px; 
            margin-bottom: 25px; 
            text-align: center;
        }
        .demo-section { 
            background: #f8f9fa; 
            padding: 20px; 
            border-radius: 8px; 
            margin-top: 40px; 
            border: 1px solid #e9ecef;
        }
        .demo-examples { 
            display: grid; 
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); 
            gap: 20px; 
            margin-top: 20px; 
        }
        .demo-item { 
            background: white; 
            padding: 15px; 
            border-radius: 6px; 
            border: 1px solid #dee2e6; 
            transition: box-shadow 0.3s;
        }
        .demo-item:hover {
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }
        .recommendations {
            margin-top: 15px;
            padding: 15px;
            background: linear-gradient(135deg, #f0f8ff 0%, #e6f3ff 100%);
            border-left: 4px solid #0066cc;
            border-radius: 4px;
        }
        .analysis-details {
            line-height: 1.6;
        }
        h1 {
            color: #333;
            text-align: center;
            margin-bottom: 10px;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
            font-style: italic;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="mode-indicator">
            <strong>🔍 {{ checker_type }} Consistency Checker</strong>
            {% if checker_type == "Mock" %}
            <br><small>📝 Using demonstration mode - install transformers for full CLIP functionality</small>
            {% endif %}
        </div>
        
        <h1>🖼️ Visual Story Consistency Checker</h1>
        <p class="subtitle">Upload an image and provide a caption to check if they are consistent</p>
        
        <form method=post enctype=multipart/form-data>
            <div class="form-group">
                <label for="image">📷 Select Image:</label>
                <input type=file name=image id="image" accept="image/*" required>
            </div>
            <div class="form-group">
                <label for="caption">📝 Caption:</label>
                <input type=text name=caption id="caption" placeholder="Enter a description of what should be in the image" required>
            </div>
            <div class="form-group">
                <input type=submit value="🔍 Check Consistency">
            </div>
        </form>
        
        {% if result is defined and result.css_class != 'initial' %}
            <div class="result {{ result.css_class }}">
                <div class="score">
                    {% if result.consistent %}
                        ✅ Consistent (Score: {{ "%.3f"|format(result.similarity_score) }})
                    {% else %}
                        ❌ Inconsistent (Score: {{ "%.3f"|format(result.similarity_score) }})
                    {% endif %}
                </div>
                <div class="analysis-details">
                    <strong>🔧 Analysis Mode:</strong> {{ result.mode }}<br>
                    <strong>📊 Confidence:</strong> {{ result.confidence }}<br>
                    <strong>💭 Explanation:</strong> {{ result.explanation }}
                    
                    {% if result.detected_objects %}
                    <br><strong>🔍 Detected Objects:</strong> {{ result.detected_objects|join(', ') }}
                    {% endif %}
                    
                    {% if result.recommendations %}
                    <div class="recommendations">
                        <strong>💡 Suggestions for Better Accuracy:</strong>
                        <ul style="margin: 8px 0; padding-left: 20px;">
                        {% for rec in result.recommendations %}
                            <li>{{ rec }}</li>
                        {% endfor %}
                        </ul>
                    </div>
                    {% endif %}
                </div>
                {% if result.error %}
                    <div style="margin-top: 15px; padding: 10px; background: #f8d7da; border-radius: 4px;">
                        <strong>⚠️ Error:</strong> {{ result.error }}
                    </div>
                {% endif %}
            </div>
        {% endif %}
        
        <div class="demo-section">
            <h3>🎯 Demo Examples</h3>
            <p>Try these combinations with sample images:</p>
            <div class="demo-examples">
                <div class="demo-item">
                    <strong>✅ High Consistency:</strong><br>
                    Upload: Child playing image<br>
                    Caption: "A child playing with a red ball in a park"
                </div>
                <div class="demo-item">
                    <strong>❌ Low Consistency:</strong><br>
                    Upload: Dog on beach image<br>
                    Caption: "A child playing with a red ball in a park"
                </div>
                <div class="demo-item">
                    <strong>⚡ Medium Consistency:</strong><br>
                    Upload: City night scene<br>
                    Caption: "Urban scene with buildings"
                </div>
            </div>
        </div>
        
        <hr style="margin: 40px 0; border: 1px solid #e9ecef;">
        <div style="background: #f8f9fa; padding: 20px; border-radius: 8px;">
            <h3>📖 About This Tool</h3>
            <p>This tool analyzes semantic similarity between images and text descriptions. 
            {% if checker_type == "CLIP" %}
            It uses CLIP (Contrastive Language-Image Pre-training) to compute embeddings for both the image and caption, then measures their cosine similarity.
            {% else %}
            Currently running in demonstration mode with a mock checker. Install the full requirements for CLIP-based analysis.
            {% endif %}
            </p>
            
            <p><strong>📊 Similarity Thresholds:</strong></p>
            <ul style="line-height: 1.6;">
                <li><strong>🟢 High (≥0.4):</strong> Very strong alignment between image and caption</li>
                <li><strong>🟡 Medium (0.25-0.4):</strong> Moderate alignment, generally consistent</li>
                <li><strong>🟠 Low (0.1-0.25):</strong> Weak alignment, likely inconsistent</li>
                <li><strong>🔴 Very Low (&lt;0.1):</strong> Very weak alignment, clearly inconsistent</li>
            </ul>
        </div>
    </div>
</body>
</html>
'''

# =============================================================================
# ROUTE HANDLERS
# =============================================================================

@app.route('/', methods=['GET', 'POST'])
def index():
    """Main route handler for the consistency checker interface."""
    
    # Initialize default result structure
    result = get_default_result()
    
    if request.method == 'POST':
        result = process_consistency_check()
    
    return render_template_string(TEMPLATE, result=result, checker_type=CHECKER_TYPE)


# =============================================================================
# REQUEST PROCESSING FUNCTIONS
# =============================================================================

def get_default_result():
    """Return default result structure for template."""
    return {
        'consistent': False,
        'similarity_score': 0.0,
        'confidence': 'Unknown',
        'explanation': 'Upload an image and enter a caption to begin analysis',
        'css_class': 'initial',
        'mode': CHECKER_TYPE,
        'detected_objects': [],
        'recommendations': []
    }


def process_consistency_check():
    """Process the consistency check request and return formatted result."""
    image = request.files.get('image')
    caption = request.form.get('caption')
    
    # Validate input
    if not image or not caption:
        return create_error_result('Please provide both an image and a caption', 'Missing required data')
    
    # Check if checker is available
    if not checker:
        initialize_checker()
        if not checker:
            error_msg = 'No consistency checker is available.'
            if checker_initialization_error:
                error_msg += f' Error: {checker_initialization_error}'
            else:
                error_msg += ' Please check your installation.'
            return create_error_result(error_msg, 'Checker unavailable')
    
    # Process the consistency check
    try:
        return perform_consistency_analysis(image, caption)
    except Exception as e:
        return create_error_result(
            f'An error occurred while processing: {str(e)}',
            'Processing failed',
            ['Please try again with a different image or caption']
        )


def perform_consistency_analysis(image, caption):
    """Perform the actual consistency analysis with enhanced capabilities."""
    save_path = None
    
    try:
        # Save uploaded image
        save_path = save_uploaded_image(image)
        
        # Try to get additional analysis from YOLO if available
        yolo_objects = []
        try:
            import sys
            from pathlib import Path
            sys.path.append(str(Path(__file__).resolve().parents[1] / 'inference'))
            
            from yolo_detector import YOLODetector
            yolo_detector = YOLODetector()
            if yolo_detector.is_available():
                detections = yolo_detector.detect_objects(str(save_path))
                yolo_objects = yolo_detector.get_object_list(detections)
                print(f"🔍 YOLO detected objects: {yolo_objects}")
        except Exception as yolo_error:
            print(f"⚠️  YOLO detection failed: {yolo_error}")
        
        # Check consistency with primary checker
        consistency_result = checker.check_consistency(str(save_path), caption)
        
        if consistency_result is None:
            raise Exception("Consistency check returned no result")
        
        # Add YOLO detection results to the response
        if yolo_objects:
            consistency_result['detected_objects'] = yolo_objects
        
        # Format and return result
        return format_consistency_result(consistency_result)
        
    finally:
        # Always clean up temporary file
        if save_path:
            cleanup_temp_file(save_path)


def format_consistency_result(consistency_result):
    """Format consistency result for template display."""
    score = consistency_result.get('score', consistency_result.get('similarity_score', 0.0))
    is_consistent = consistency_result.get('consistent', score >= 0.22)
    detected_objects = consistency_result.get('detected_objects', [])
    
    return {
        'consistent': is_consistent,
        'similarity_score': float(score) if score is not None else 0.0,
        'confidence': consistency_result.get('confidence', 'Unknown'),
        'explanation': consistency_result.get('explanation', 'Analysis completed'),
        'css_class': 'consistent' if is_consistent else 'inconsistent',
        'mode': CHECKER_TYPE,
        'detected_objects': detected_objects,
        'recommendations': generate_recommendations(score, detected_objects)
    }


def create_error_result(error_message, explanation, recommendations=None):
    """Create standardized error result structure."""
    return {
        'error': error_message,
        'css_class': 'error',
        'consistent': False,
        'similarity_score': 0.0,
        'confidence': 'Error',
        'explanation': explanation,
        'mode': CHECKER_TYPE,
        'detected_objects': [],
        'recommendations': recommendations or ['Please try again']
    }

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def print_startup_banner():
    """Print application startup information."""
    print("\n" + "="*60)
    print("🚀 VISUAL STORY CONSISTENCY CHECKER")
    print("="*60)
    print(f"📊 Mode: {CHECKER_TYPE}")
    print(f"🌐 URL: http://localhost:5000")
    print(f"📁 Data Directory: {DATA_DIR}")
    
    if CHECKER_TYPE == "Mock Mode":
        print("💡 Tip: Install transformers for full CLIP functionality")
    elif CHECKER_TYPE == "None":
        print("⚠️  Warning: No consistency checker available")
    
    print("="*60)
    print("🎯 Ready to analyze image-text consistency!")
    print("   Press Ctrl+C to stop the server")
    print("="*60)


def main():
    """Main application entry point."""
    print_startup_banner()
    
    try:
        # Run Flask application
        app.run(
            debug=False,           # Disable debug mode for stability
            host='0.0.0.0',       # Allow external connections
            port=5000,            # Standard port
            use_reloader=False,   # Prevent restart issues
            threaded=True         # Handle multiple requests
        )
    
    except KeyboardInterrupt:
        print("\n" + "="*60)
        print("👋 Shutting down gracefully...")
        cleanup_checker()
        print("🧹 Cleanup completed")
        print("="*60)
    
    except Exception as e:
        print(f"\n❌ Server error: {e}")
        print("💡 Try restarting the application")
        cleanup_checker()
    
    finally:
        print("🔚 Application terminated")


if __name__ == '__main__':
    main()