#!/usr/bin/env python3
"""
Visual Consistency Checker Flask App
A Twitter-like UI/UX for checking if text descriptions match YOLO image detections
"""

import os
import json
import uuid
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from werkzeug.utils import secure_filename
import re

# Import YOLO functionality
try:
    from ultralytics import YOLO
except ImportError:
    print("Installing ultralytics...")
    os.system("pip install ultralytics")
    from ultralytics import YOLO

app = Flask(__name__)
app.secret_key = 'visual_consistency_checker_2025'

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Global YOLO model
yolo_model = None

def load_yolo_model():
    """Load YOLO model"""
    global yolo_model
    try:
        # Try multiple possible paths for the YOLO model
        possible_paths = [
            'yolo11n.pt',  # Current directory
            '../yolo11n.pt',  # Parent directory
            os.path.join(os.path.dirname(os.path.dirname(__file__)), 'yolo11n.pt'),  # Original logic
            os.path.join(os.getcwd(), 'yolo11n.pt'),  # Working directory
            os.path.join(os.path.dirname(__file__), '..', 'yolo11n.pt')  # Relative to app directory
        ]
        
        model_path = None
        for path in possible_paths:
            abs_path = os.path.abspath(path)
            print(f"Trying YOLO model path: {abs_path}")
            if os.path.exists(abs_path):
                model_path = abs_path
                break
        
        if model_path is None:
            print("✗ YOLO model file 'yolo11n.pt' not found in any expected location")
            print("Expected locations:")
            for path in possible_paths:
                print(f"  - {os.path.abspath(path)}")
            return False
        
        print(f"Loading YOLO model from: {model_path}")
        yolo_model = YOLO(model_path)
        print(f"✓ YOLO model loaded successfully from {model_path}")
        
        # Test the model with a simple prediction
        print("Testing YOLO model...")
        return True
        
    except Exception as e:
        print(f"✗ Error loading YOLO model: {e}")
        import traceback
        traceback.print_exc()
        return False

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def detect_objects_in_image(image_path, confidence_threshold=0.5):
    """
    Detect objects in image using YOLO
    Returns: dict with detections info
    """
    global yolo_model
    
    if yolo_model is None:
        print("✗ YOLO model not loaded")
        return {"error": "YOLO model not loaded"}
    
    try:
        print(f"🔍 Detecting objects in: {image_path}")
        print(f"📊 Confidence threshold: {confidence_threshold}")
        
        # Check if image file exists
        if not os.path.exists(image_path):
            print(f"✗ Image file not found: {image_path}")
            return {"error": f"Image file not found: {image_path}"}
        
        # Run YOLO detection
        results = yolo_model(image_path, conf=confidence_threshold, verbose=True)
        result = results[0]
        
        print(f"📋 YOLO raw results: {len(results)} result(s)")
        print(f"📦 Boxes found: {result.boxes is not None}")
        
        detections = []
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            class_names = result.names
            
            print(f"🎯 Processing {len(boxes)} detections")
            
            for i, (box, conf, class_id) in enumerate(zip(boxes, confidences, class_ids)):
                x1, y1, x2, y2 = box
                class_name = class_names[class_id]
                print(f"  {i+1}. {class_name}: {conf:.3f} confidence at [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
                
                detections.append({
                    'class_name': class_name,
                    'confidence': float(conf),
                    'bbox': [float(x1), float(y1), float(x2), float(y2)]
                })
        else:
            print("❌ No objects detected (boxes is None or empty)")
        
        detected_classes = list(set([d['class_name'] for d in detections]))
        print(f"✅ Final results: {len(detections)} objects, {len(detected_classes)} unique classes")
        print(f"🏷️  Detected classes: {detected_classes}")
        
        return {
            'detections': detections,
            'total_objects': len(detections),
            'detected_classes': detected_classes
        }
    
    except Exception as e:
        print(f"✗ Detection failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return {"error": f"Detection failed: {str(e)}"}

def analyze_text_vs_detections(user_text, detections_data):
    """
    Analyze if user text matches detected objects
    Returns consistency analysis
    """
    if 'error' in detections_data:
        return {"error": detections_data['error']}
    
    detected_classes = detections_data.get('detected_classes', [])
    user_text_lower = user_text.lower()
    
    # Extract potential object words from user text
    # Common object words that YOLO can detect
    yolo_classes = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
        'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
        'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
        'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
        'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
        'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
        'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
        'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
    ]
    
    # Find mentioned objects in user text
    mentioned_objects = []
    for obj_class in yolo_classes:
        if obj_class in user_text_lower:
            mentioned_objects.append(obj_class)
    
    # Analyze matches
    matches = []
    mismatches = []
    
    for mentioned in mentioned_objects:
        if mentioned in detected_classes:
            matches.append(mentioned)
        else:
            mismatches.append(mentioned)
    
    # Objects detected but not mentioned
    not_mentioned = [obj for obj in detected_classes if obj not in mentioned_objects]
    
    # Calculate consistency score
    total_mentioned = len(mentioned_objects)
    total_detected = len(detected_classes)
    correct_matches = len(matches)
    
    if total_mentioned == 0 and total_detected == 0:
        consistency_score = 1.0
        consistency_level = "Perfect"
    elif total_mentioned == 0:
        consistency_score = 0.5
        consistency_level = "Partial"
    else:
        consistency_score = correct_matches / max(total_mentioned, total_detected)
        if consistency_score >= 0.8:
            consistency_level = "High"
        elif consistency_score >= 0.5:
            consistency_level = "Moderate"
        else:
            consistency_level = "Low"
    
    return {
        'consistency_score': consistency_score,
        'consistency_level': consistency_level,
        'matches': matches,
        'mismatches': mismatches,
        'not_mentioned': not_mentioned,
        'mentioned_objects': mentioned_objects,
        'detected_objects': detected_classes,
        'total_detections': total_detected,
        'analysis_summary': generate_analysis_summary(
            consistency_level, matches, mismatches, not_mentioned, consistency_score
        )
    }

def generate_analysis_summary(level, matches, mismatches, not_mentioned, score):
    """Generate human-readable analysis summary"""
    summary = f"Consistency Level: {level} ({score:.1%})\n\n"
    
    if matches:
        summary += f"✅ Correct matches: {', '.join(matches)}\n"
    
    if mismatches:
        summary += f"❌ Mentioned but not detected: {', '.join(mismatches)}\n"
    
    if not_mentioned:
        summary += f"🔍 Detected but not mentioned: {', '.join(not_mentioned)}\n"
    
    if score >= 0.8:
        summary += "\n🎉 Great! Your description closely matches what's in the image."
    elif score >= 0.5:
        summary += "\n👍 Pretty good! Some objects match your description."
    else:
        summary += "\n🤔 Your description doesn't quite match what's detected in the image."
    
    return summary

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze image and text for consistency"""
    try:
        print("🔍 Starting analysis request...")
        
        # Check if file was uploaded
        if 'image' not in request.files:
            print("✗ No image file in request")
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        user_text = request.form.get('text', '').strip()
        
        print(f"📝 User text: '{user_text}'")
        print(f"📁 File: {file.filename}")
        
        if file.filename == '':
            print("✗ Empty filename")
            return jsonify({'error': 'No image file selected'}), 400
        
        if not user_text:
            print("✗ No text provided")
            return jsonify({'error': 'Please provide a text description'}), 400
        
        if file and allowed_file(file.filename):
            # Save uploaded file
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4()}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            
            print(f"💾 Saving image to: {filepath}")
            
            # Ensure upload directory exists
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            file.save(filepath)
            
            # Verify file was saved and get its size
            if os.path.exists(filepath):
                file_size = os.path.getsize(filepath)
                print(f"✅ Image saved successfully ({file_size} bytes)")
            else:
                print("✗ Failed to save image file")
                return jsonify({'error': 'Failed to save uploaded image'}), 500
            
            # Detect objects in image
            print("🤖 Running YOLO detection...")
            # Use lower confidence threshold for better detection
            confidence_threshold = float(request.form.get('confidence', 0.3))
            print(f"🎯 Using confidence threshold: {confidence_threshold}")
            detections = detect_objects_in_image(filepath, confidence_threshold)
            
            if 'error' in detections:
                print(f"✗ Detection error: {detections['error']}")
                # Don't return immediately, continue with error analysis
            else:
                print(f"✅ Detection completed: {detections['total_objects']} objects found")
            
            # Analyze text vs detections
            print("📊 Analyzing consistency...")
            analysis = analyze_text_vs_detections(user_text, detections)
            
            # Prepare response
            response = {
                'success': True,
                'image_filename': unique_filename,
                'user_text': user_text,
                'detections': detections,
                'analysis': analysis,
                'timestamp': datetime.now().isoformat()
            }
            
            print("📋 Analysis completed successfully")
            
            # Clean up uploaded file
            try:
                os.remove(filepath)
                print("🗑️ Temporary file cleaned up")
            except Exception as cleanup_error:
                print(f"⚠️ Failed to cleanup temp file: {cleanup_error}")
            
            return jsonify(response)
        
        else:
            print(f"✗ Invalid file type: {file.filename}")
            return jsonify({'error': 'Invalid file type. Please upload an image.'}), 400
    
    except Exception as e:
        print(f"✗ Analysis failed with exception: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    global yolo_model
    return jsonify({
        'status': 'healthy',
        'yolo_loaded': yolo_model is not None,
        'timestamp': datetime.now().isoformat()
    })

# Initialize YOLO model when module is imported
print("🤖 Initializing YOLO model...")
if not load_yolo_model():
    print("⚠️ Warning: YOLO model failed to load. Detection will not work.")

if __name__ == '__main__':
    print("🚀 Starting Visual Consistency Checker App...")
    
    if yolo_model is not None:
        print("✅ App ready!")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("❌ Failed to load YOLO model. Please check if yolo11n.pt exists.")