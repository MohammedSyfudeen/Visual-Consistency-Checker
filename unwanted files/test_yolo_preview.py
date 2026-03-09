#!/usr/bin/env python3
"""
YOLO11n Model Test Script with Image Preview and Labels

This script tests the YOLO11n model by:
1. Loading images from a directory
2. Running object detection
3. Drawing bounding boxes and labels on images
4. Displaying results with confidence scores
5. Saving annotated images
"""

import sys
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Dict, Tuple

# Add inference module to path
sys.path.append(str(Path(__file__).parent / 'inference'))

try:
    from yolo_detector import YOLODetector
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("❌ YOLO detector not available")

def draw_bounding_boxes_pil(image_path: str, detections: List[Dict], 
                           save_path: str = None) -> Image.Image:
    """Draw bounding boxes and labels on image using PIL"""
    
    # Load image
    image = Image.open(image_path).convert('RGB')
    draw = ImageDraw.Draw(image)
    
    # Try to load a font
    try:
        font = ImageFont.truetype("arial.ttf", 20)
        small_font = ImageFont.truetype("arial.ttf", 16)
    except:
        try:
            font = ImageFont.load_default()
            small_font = ImageFont.load_default()
        except:
            font = None
            small_font = None
    
    # Color palette for different classes
    colors = [
        '#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', 
        '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9'
    ]
    
    for i, detection in enumerate(detections):
        bbox = detection['bbox']  # [x1, y1, x2, y2]
        class_name = detection['class']
        confidence = detection['confidence']
        
        # Get color for this class
        color = colors[i % len(colors)]
        
        # Draw bounding box
        draw.rectangle(bbox, outline=color, width=3)
        
        # Prepare label text
        label = f"{class_name}: {confidence:.2f}"
        
        # Get text bounding box
        if font:
            text_bbox = draw.textbbox((0, 0), label, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
        else:
            text_width, text_height = 100, 20  # Fallback
        
        # Draw label background
        label_x = bbox[0]
        label_y = bbox[1] - text_height - 5
        if label_y < 0:
            label_y = bbox[1] + 5
        
        draw.rectangle(
            [label_x, label_y, label_x + text_width + 10, label_y + text_height + 5],
            fill=color
        )
        
        # Draw label text
        draw.text(
            (label_x + 5, label_y + 2), 
            label, 
            fill='white', 
            font=font
        )
    
    # Save annotated image if path provided
    if save_path:
        image.save(save_path)
        print(f"📁 Saved annotated image: {save_path}")
    
    return image

def draw_bounding_boxes_matplotlib(image_path: str, detections: List[Dict],
                                 save_path: str = None, show: bool = True):
    """Draw bounding boxes using matplotlib for better visualization"""
    
    # Load image
    image = Image.open(image_path).convert('RGB')
    image_array = np.array(image)
    
    # Create figure and axis
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(image_array)
    
    # Color palette
    colors = plt.cm.Set3(np.linspace(0, 1, len(detections)))
    
    for i, detection in enumerate(detections):
        bbox = detection['bbox']  # [x1, y1, x2, y2]
        class_name = detection['class']
        confidence = detection['confidence']
        
        # Calculate width and height
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        
        # Create rectangle patch
        rect = patches.Rectangle(
            (x1, y1), width, height,
            linewidth=2, edgecolor=colors[i], facecolor='none'
        )
        ax.add_patch(rect)
        
        # Add label
        label = f"{class_name}: {confidence:.2f}"
        ax.text(
            x1, y1 - 5, label,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=colors[i], alpha=0.8),
            fontsize=10, color='black', weight='bold'
        )
    
    # Set title and remove axes
    ax.set_title(f"YOLO Detection Results - {Path(image_path).name}", fontsize=14, weight='bold')
    ax.axis('off')
    
    # Save if path provided
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"📁 Saved matplotlib visualization: {save_path}")
    
    # Show plot
    if show:
        plt.show()
    else:
        plt.close()
    
    return fig

def test_single_image(detector: YOLODetector, image_path: str, 
                     confidence_threshold: float = 0.3, save_results: bool = True):
    """Test YOLO detection on a single image"""
    
    print(f"\n📸 Testing: {Path(image_path).name}")
    print("-" * 50)
    
    if not Path(image_path).exists():
        print(f"❌ Image not found: {image_path}")
        return
    
    # Run detection
    detections = detector.detect_objects(image_path, confidence_threshold)
    
    if not detections:
        print("❌ No objects detected")
        return
    
    # Print detection results
    print(f"✅ Found {len(detections)} objects:")
    for i, detection in enumerate(detections, 1):
        bbox = detection['bbox']
        print(f"  {i}. {detection['class']}: {detection['confidence']:.3f} confidence")
        print(f"     Bounding box: [{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]")
    
    if save_results:
        # Create output directory
        output_dir = Path("yolo_test_results")
        output_dir.mkdir(exist_ok=True)
        
        # Save annotated images
        image_name = Path(image_path).stem
        
        # PIL version
        pil_output = output_dir / f"{image_name}_annotated_pil.jpg"
        annotated_image = draw_bounding_boxes_pil(image_path, detections, str(pil_output))
        
        # Matplotlib version
        matplotlib_output = output_dir / f"{image_name}_annotated_plot.png"
        draw_bounding_boxes_matplotlib(image_path, detections, str(matplotlib_output), show=False)
        
        print(f"💾 Results saved to: {output_dir}")

def test_multiple_images(detector: YOLODetector, images_dir: str, 
                        confidence_threshold: float = 0.3, max_images: int = 5):
    """Test YOLO detection on multiple images"""
    
    images_path = Path(images_dir)
    if not images_path.exists():
        print(f"❌ Directory not found: {images_dir}")
        return
    
    # Find image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(images_path.glob(f"*{ext}"))
        image_files.extend(images_path.glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"❌ No image files found in {images_dir}")
        return
    
    print(f"🔍 Found {len(image_files)} images, testing first {min(max_images, len(image_files))}")
    
    # Test images
    total_detections = 0
    for i, image_path in enumerate(image_files[:max_images]):
        detections = detector.detect_objects(str(image_path), confidence_threshold)
        total_detections += len(detections)
        
        print(f"\n📸 {i+1}. {image_path.name}: {len(detections)} objects")
        
        if detections:
            for detection in detections:
                print(f"   • {detection['class']}: {detection['confidence']:.3f}")
    
    print(f"\n📊 Summary: {total_detections} total objects detected across {min(max_images, len(image_files))} images")

def create_detection_report(detector: YOLODetector, images_dir: str):
    """Create a comprehensive detection report"""
    
    print("\n📋 Creating Detection Report")
    print("=" * 50)
    
    images_path = Path(images_dir)
    image_files = list(images_path.glob("*.jpg")) + list(images_path.glob("*.png"))
    
    if not image_files:
        print(f"❌ No image files found in {images_dir}")
        return
    
    report_data = []
    class_counts = {}
    
    for image_path in image_files:
        detections = detector.detect_objects(str(image_path), confidence_threshold=0.3)
        
        image_report = {
            'image': image_path.name,
            'total_objects': len(detections),
            'detections': detections
        }
        report_data.append(image_report)
        
        # Count classes
        for detection in detections:
            class_name = detection['class']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    # Print report
    print(f"\n📊 Detection Report for {len(image_files)} images:")
    print("-" * 30)
    
    for report in report_data:
        print(f"📸 {report['image']}: {report['total_objects']} objects")
        if report['detections']:
            classes = [det['class'] for det in report['detections']]
            unique_classes = list(set(classes))
            print(f"   Classes: {', '.join(unique_classes)}")
    
    print(f"\n🏷️  Overall Class Distribution:")
    print("-" * 30)
    for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"   {class_name}: {count} instances")
    
    # Save report to file
    report_file = Path("yolo_detection_report.txt")
    with open(report_file, 'w') as f:
        f.write("YOLO11n Detection Report\n")
        f.write("=" * 30 + "\n\n")
        
        for report in report_data:
            f.write(f"Image: {report['image']}\n")
            f.write(f"Objects: {report['total_objects']}\n")
            
            for detection in report['detections']:
                f.write(f"  - {detection['class']}: {detection['confidence']:.3f}\n")
            f.write("\n")
        
        f.write("\nClass Distribution:\n")
        for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
            f.write(f"  {class_name}: {count}\n")
    
    print(f"📄 Report saved to: {report_file}")

def interactive_test():
    """Interactive testing interface"""
    
    if not YOLO_AVAILABLE:
        print("❌ YOLO not available. Please install ultralytics: pip install ultralytics")
        return
    
    print("🎯 YOLO11n Interactive Test Script")
    print("=" * 40)
    
    # Initialize detector
    detector = YOLODetector()
    
    if not detector.is_available():
        print("❌ YOLO model not loaded properly")
        return
    
    print("✅ YOLO11n model loaded successfully!")
    print(f"📍 Model location: models/yolo11n.pt")
    
    while True:
        print("\n🔧 Choose test option:")
        print("1. Test single image")
        print("2. Test multiple images from directory")
        print("3. Create detection report")
        print("4. Test sample images")
        print("5. Exit")
        
        choice = input("\nEnter choice (1-5): ").strip()
        
        if choice == "1":
            image_path = input("Enter image path: ").strip()
            confidence = float(input("Confidence threshold (0.1-1.0, default 0.3): ").strip() or "0.3")
            test_single_image(detector, image_path, confidence)
            
        elif choice == "2":
            images_dir = input("Enter images directory: ").strip()
            confidence = float(input("Confidence threshold (default 0.3): ").strip() or "0.3")
            max_images = int(input("Max images to test (default 5): ").strip() or "5")
            test_multiple_images(detector, images_dir, confidence, max_images)
            
        elif choice == "3":
            images_dir = input("Enter images directory: ").strip()
            create_detection_report(detector, images_dir)
            
        elif choice == "4":
            # Test with sample images
            sample_dir = "data/images"
            if Path(sample_dir).exists():
                print(f"🔍 Testing sample images from {sample_dir}")
                test_multiple_images(detector, sample_dir, 0.3, 10)
            else:
                print(f"❌ Sample directory not found: {sample_dir}")
                
        elif choice == "5":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1-5.")

def quick_test():
    """Quick test with available sample images"""
    
    print("⚡ YOLO11n Quick Test")
    print("=" * 25)
    
    if not YOLO_AVAILABLE:
        print("❌ YOLO not available")
        return
    
    detector = YOLODetector()
    
    if not detector.is_available():
        print("❌ YOLO model not available")
        return
    
    # Test with sample images
    sample_images = [
        "data/images/sample_child_park.jpg",
        "data/images/sample_dog_beach.jpg", 
        "data/images/sample_city_night.jpg"
    ]
    
    for image_path in sample_images:
        if Path(image_path).exists():
            test_single_image(detector, image_path, 0.3, save_results=False)
        else:
            print(f"⚠️  Sample image not found: {image_path}")

if __name__ == "__main__":
    print("🎯 YOLO11n Model Test Script")
    print("=" * 35)
    
    # Check if matplotlib is available for visualization
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        MATPLOTLIB_AVAILABLE = True
    except ImportError:
        print("⚠️  Matplotlib not available. Install with: pip install matplotlib")
        MATPLOTLIB_AVAILABLE = False
    
    print(f"📊 YOLO Available: {'✅' if YOLO_AVAILABLE else '❌'}")
    print(f"📈 Matplotlib Available: {'✅' if MATPLOTLIB_AVAILABLE else '❌'}")
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "--quick":
            quick_test()
        elif sys.argv[1] == "--interactive":
            interactive_test()
        else:
            print("Usage: python test_yolo_preview.py [--quick|--interactive]")
    else:
        print("\n🚀 Choose mode:")
        print("1. Quick test with sample images")
        print("2. Interactive testing")
        
        mode = input("Enter choice (1 or 2): ").strip()
        
        if mode == "1":
            quick_test()
        elif mode == "2":
            interactive_test()
        else:
            print("Invalid choice. Running quick test...")
            quick_test()