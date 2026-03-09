#!/usr/bin/env python3
"""
Simple YOLO Object Detection Test Script
Detects objects in images using YOLOv11 model and displays results with bounding boxes and labels.
"""

import os
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

def install_ultralytics():
    """Install ultralytics if not available"""
    try:
        import ultralytics
        print("✓ ultralytics is already installed")
        return True
    except ImportError:
        print("Installing ultralytics...")
        os.system("pip install ultralytics")
        try:
            import ultralytics
            print("✓ ultralytics installed successfully")
            return True
        except ImportError:
            print("✗ Failed to install ultralytics")
            return False

def load_yolo_model(model_path):
    """Load YOLO model from the specified path"""
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        print(f"✓ Successfully loaded YOLO model from {model_path}")
        return model
    except Exception as e:
        print(f"✗ Error loading YOLO model: {e}")
        return None

def detect_objects(model, image_path, confidence_threshold=0.5):
    """
    Detect objects in an image using YOLO model
    
    Args:
        model: YOLO model instance
        image_path: Path to the image file
        confidence_threshold: Minimum confidence score for detections
    
    Returns:
        results: YOLO detection results
    """
    try:
        results = model(image_path, conf=confidence_threshold)
        return results[0]  # Return first result
    except Exception as e:
        print(f"✗ Error detecting objects in {image_path}: {e}")
        return None

def visualize_detections(image_path, results, save_path=None):
    """
    Visualize detection results with bounding boxes and labels
    
    Args:
        image_path: Path to the original image
        results: YOLO detection results
        save_path: Optional path to save the visualization
    """
    # Load the image
    image = cv2.imread(str(image_path))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create matplotlib figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(image_rgb)
    
    # Get detections
    if results.boxes is not None:
        boxes = results.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
        confidences = results.boxes.conf.cpu().numpy()
        class_ids = results.boxes.cls.cpu().numpy().astype(int)
        
        # Get class names
        class_names = results.names
        
        print(f"\nDetections for {Path(image_path).name}:")
        print("-" * 50)
        
        # Draw bounding boxes and labels
        for i, (box, conf, class_id) in enumerate(zip(boxes, confidences, class_ids)):
            x1, y1, x2, y2 = box
            width = x2 - x1
            height = y2 - y1
            
            # Get class name
            class_name = class_names[class_id]
            
            print(f"  {i+1}. {class_name}: {conf:.3f} confidence")
            print(f"     Box: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
            
            # Create rectangle patch
            rect = patches.Rectangle(
                (x1, y1), width, height,
                linewidth=2, edgecolor='red', facecolor='none'
            )
            ax.add_patch(rect)
            
            # Add label with background
            label = f"{class_name} {conf:.2f}"
            ax.text(
                x1, y1 - 5, label,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='red', alpha=0.7),
                fontsize=10, color='white', weight='bold'
            )
    else:
        print(f"\nNo objects detected in {Path(image_path).name}")
    
    ax.set_title(f"YOLO Object Detection - {Path(image_path).name}", fontsize=14, weight='bold')
    ax.axis('off')
    
    # Save or show the result
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Visualization saved to {save_path}")
    
    plt.tight_layout()
    plt.show()

def test_single_image(model, image_path, output_dir=None):
    """Test YOLO detection on a single image"""
    print(f"\n{'='*60}")
    print(f"Testing image: {Path(image_path).name}")
    print(f"{'='*60}")
    
    # Detect objects
    results = detect_objects(model, image_path)
    
    if results is not None:
        # Prepare output path
        save_path = None
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            image_name = Path(image_path).stem
            save_path = os.path.join(output_dir, f"{image_name}_detected.png")
        
        # Visualize results
        visualize_detections(image_path, results, save_path)
        
        return results
    else:
        print("✗ Failed to process image")
        return None

def test_all_images_in_folder(model, folder_path, output_dir="detection_results"):
    """Test YOLO detection on all images in a folder"""
    folder_path = Path(folder_path)
    
    if not folder_path.exists():
        print(f"✗ Folder {folder_path} does not exist")
        return
    
    # Supported image extensions
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # Find all image files
    image_files = [
        f for f in folder_path.iterdir() 
        if f.is_file() and f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"✗ No image files found in {folder_path}")
        return
    
    print(f"Found {len(image_files)} image(s) to test:")
    for img_file in image_files:
        print(f"  - {img_file.name}")
    
    # Test each image
    all_results = {}
    for image_file in image_files:
        try:
            results = test_single_image(model, str(image_file), output_dir)
            all_results[image_file.name] = results
        except Exception as e:
            print(f"✗ Error processing {image_file.name}: {e}")
            all_results[image_file.name] = None
    
    # Summary
    print(f"\n{'='*60}")
    print("DETECTION SUMMARY")
    print(f"{'='*60}")
    
    successful_detections = sum(1 for r in all_results.values() if r is not None)
    total_objects = 0
    
    for img_name, results in all_results.items():
        if results is not None and results.boxes is not None:
            num_objects = len(results.boxes)
            total_objects += num_objects
            print(f"✓ {img_name}: {num_objects} objects detected")
        else:
            print(f"✗ {img_name}: Failed or no objects detected")
    
    print(f"\nOverall Results:")
    print(f"  - Images processed successfully: {successful_detections}/{len(image_files)}")
    print(f"  - Total objects detected: {total_objects}")
    
    return all_results

def main():
    """Main function to run YOLO object detection tests"""
    print("YOLO Object Detection Test Script")
    print("=" * 50)
    
    # Install ultralytics if needed
    if not install_ultralytics():
        return
    
    # Paths
    model_path = "yolo11n.pt"
    test_images_folder = "test_images"
    
    # Check if model file exists
    if not os.path.exists(model_path):
        print(f"✗ Model file {model_path} not found!")
        return
    
    # Check if test images folder exists
    if not os.path.exists(test_images_folder):
        print(f"✗ Test images folder {test_images_folder} not found!")
        return
    
    # Load YOLO model
    print(f"\nLoading YOLO model from {model_path}...")
    model = load_yolo_model(model_path)
    
    if model is None:
        print("✗ Failed to load YOLO model. Exiting.")
        return
    
    # Display model info
    print(f"✓ Model loaded successfully!")
    print(f"  - Model type: {model.model_name if hasattr(model, 'model_name') else 'YOLOv11'}")
    print(f"  - Classes: {len(model.names)} ({', '.join(list(model.names.values())[:10])}{'...' if len(model.names) > 10 else ''})")
    
    # Test all images in the folder
    print(f"\nTesting images in {test_images_folder} folder...")
    results = test_all_images_in_folder(model, test_images_folder)
    
    print(f"\n✓ Testing completed! Check the detection_results folder for saved visualizations.")

if __name__ == "__main__":
    main()
