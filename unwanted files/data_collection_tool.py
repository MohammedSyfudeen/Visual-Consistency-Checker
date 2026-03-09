#!/usr/bin/env python3
"""
Data Collection Tool for Training Visual Consistency Checker

This tool helps you create training data by:
1. Loading images and generating captions
2. Allowing manual labeling of consistency
3. Creating balanced datasets
"""

import json
import os
from pathlib import Path
from PIL import Image
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from typing import List, Dict
import random

class DataCollectionTool:
    """GUI tool for collecting training data"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Visual Consistency Training Data Collector")
        self.root.geometry("800x600")
        
        self.training_data = []
        self.current_image = None
        self.images_dir = None
        
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the user interface"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Directory selection
        ttk.Label(main_frame, text="Images Directory:").grid(row=0, column=0, sticky=tk.W)
        self.dir_var = tk.StringVar()
        ttk.Entry(main_frame, textvariable=self.dir_var, width=50).grid(row=0, column=1, sticky=(tk.W, tk.E))
        ttk.Button(main_frame, text="Browse", command=self.select_directory).grid(row=0, column=2)
        
        # Current image display
        self.image_label = ttk.Label(main_frame, text="No image selected")
        self.image_label.grid(row=1, column=0, columnspan=3, pady=10)
        
        # Caption input
        ttk.Label(main_frame, text="Caption:").grid(row=2, column=0, sticky=tk.W)
        self.caption_var = tk.StringVar()
        caption_entry = ttk.Entry(main_frame, textvariable=self.caption_var, width=70)
        caption_entry.grid(row=2, column=1, columnspan=2, sticky=(tk.W, tk.E))
        
        # Generate sample captions button
        ttk.Button(main_frame, text="Generate Sample Captions", 
                  command=self.generate_sample_captions).grid(row=3, column=1, pady=5)
        
        # Consistency rating
        ttk.Label(main_frame, text="Consistency:").grid(row=4, column=0, sticky=tk.W)
        self.consistency_var = tk.StringVar(value="consistent")
        consistency_frame = ttk.Frame(main_frame)
        consistency_frame.grid(row=4, column=1, sticky=tk.W)
        ttk.Radiobutton(consistency_frame, text="Consistent", variable=self.consistency_var, 
                       value="consistent").pack(side=tk.LEFT)
        ttk.Radiobutton(consistency_frame, text="Inconsistent", variable=self.consistency_var, 
                       value="inconsistent").pack(side=tk.LEFT)
        
        # Control buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=5, column=0, columnspan=3, pady=20)
        
        ttk.Button(button_frame, text="Load Next Image", command=self.load_next_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Save Entry", command=self.save_entry).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Export Data", command=self.export_data).pack(side=tk.LEFT, padx=5)
        
        # Statistics
        self.stats_label = ttk.Label(main_frame, text="Training entries: 0")
        self.stats_label.grid(row=6, column=0, columnspan=3, pady=10)
    
    def select_directory(self):
        """Select images directory"""
        directory = filedialog.askdirectory()
        if directory:
            self.images_dir = Path(directory)
            self.dir_var.set(str(directory))
            self.load_next_image()
    
    def load_next_image(self):
        """Load next image from directory"""
        if not self.images_dir:
            messagebox.showwarning("Warning", "Please select an images directory first")
            return
        
        # Get all image files
        image_files = list(self.images_dir.glob("*.jpg")) + list(self.images_dir.glob("*.png"))
        
        if not image_files:
            messagebox.showwarning("Warning", "No image files found in directory")
            return
        
        # Pick random image
        self.current_image = random.choice(image_files)
        
        # Update display
        self.image_label.config(text=f"Current: {self.current_image.name}")
        
        # Clear previous caption
        self.caption_var.set("")
    
    def generate_sample_captions(self):
        """Generate sample captions for the current image"""
        if not self.current_image:
            messagebox.showwarning("Warning", "No image selected")
            return
        
        # Simple caption generation based on filename
        filename = self.current_image.stem.lower()
        
        sample_captions = []
        
        # Filename-based captions
        if 'dog' in filename:
            sample_captions.extend([
                "A dog in the image",
                "A pet animal",
                "A man standing (INCONSISTENT)"
            ])
        elif 'child' in filename or 'kid' in filename:
            sample_captions.extend([
                "A child playing",
                "A young person",
                "A dog running (INCONSISTENT)"
            ])
        elif 'city' in filename:
            sample_captions.extend([
                "An urban scene",
                "City buildings",
                "A forest landscape (INCONSISTENT)"
            ])
        else:
            sample_captions.extend([
                "A person in the image",
                "An outdoor scene",
                "An indoor setting",
                "A completely wrong description (INCONSISTENT)"
            ])
        
        # Show suggestions
        caption_text = " | ".join(sample_captions)
        messagebox.showinfo("Sample Captions", f"Suggestions:\n{caption_text}")
    
    def save_entry(self):
        """Save current entry to training data"""
        if not self.current_image or not self.caption_var.get().strip():
            messagebox.showwarning("Warning", "Please select an image and enter a caption")
            return
        
        # Create training entry
        entry = {
            "image": self.current_image.name,
            "caption": self.caption_var.get().strip(),
            "consistent": 1.0 if self.consistency_var.get() == "consistent" else 0.0,
            "filename": str(self.current_image)
        }
        
        self.training_data.append(entry)
        
        # Update stats
        consistent_count = sum(1 for item in self.training_data if item['consistent'] == 1.0)
        inconsistent_count = len(self.training_data) - consistent_count
        self.stats_label.config(
            text=f"Training entries: {len(self.training_data)} "
                 f"(Consistent: {consistent_count}, Inconsistent: {inconsistent_count})"
        )
        
        # Load next image
        self.load_next_image()
        
        messagebox.showinfo("Success", "Entry saved!")
    
    def export_data(self):
        """Export training data to JSON file"""
        if not self.training_data:
            messagebox.showwarning("Warning", "No training data to export")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")],
            title="Save training data"
        )
        
        if filename:
            with open(filename, 'w') as f:
                json.dump(self.training_data, f, indent=2)
            messagebox.showinfo("Success", f"Training data exported to {filename}")
    
    def run(self):
        """Start the application"""
        self.root.mainloop()

def create_automated_training_data():
    """Create training data automatically from existing samples"""
    print("🤖 Creating Automated Training Data")
    print("=" * 40)
    
    # Define training scenarios
    training_scenarios = [
        # Consistent pairs
        {
            "image": "sample_child_park.jpg",
            "captions": [
                "A child playing with a red ball in a park",
                "A young person playing outdoors", 
                "A kid with a ball in a park setting",
                "Child playing with a toy in an outdoor area"
            ],
            "consistent": True
        },
        {
            "image": "sample_dog_beach.jpg", 
            "captions": [
                "A golden retriever running on the beach",
                "A dog playing on the sand",
                "A pet animal at the beach",
                "A canine running near water"
            ],
            "consistent": True
        },
        {
            "image": "sample_city_night.jpg",
            "captions": [
                "A busy city street at night with neon lights",
                "Urban nighttime scene with buildings",
                "City lights illuminating the street",
                "Metropolitan area at night"
            ],
            "consistent": True
        },
        
        # Inconsistent pairs (cross-matching)
        {
            "image": "sample_child_park.jpg",
            "captions": [
                "A dog running on the beach",
                "A busy city street at night",
                "A cat sleeping indoors",
                "An adult man in business attire"
            ],
            "consistent": False
        },
        {
            "image": "sample_dog_beach.jpg",
            "captions": [
                "A child playing with a red ball in a park", 
                "A city street with neon lights",
                "A person sitting at a desk",
                "A car parked in a garage"
            ],
            "consistent": False
        }
    ]
    
    # Generate training data
    training_data = []
    
    for scenario in training_scenarios:
        for caption in scenario['captions']:
            training_data.append({
                "image": scenario['image'],
                "caption": caption,
                "consistent": 1.0 if scenario['consistent'] else 0.0,
                "explanation": f"{'Good match' if scenario['consistent'] else 'Mismatch'} - automated generation"
            })
    
    # Add some edge cases
    edge_cases = [
        {"image": "sample_child_park.jpg", "caption": "A person playing", "consistent": 0.7, "explanation": "Partial match - person is correct but vague"},
        {"image": "sample_dog_beach.jpg", "caption": "An animal outdoors", "consistent": 0.8, "explanation": "Good match but very generic"},
        {"image": "sample_city_night.jpg", "caption": "Buildings and lights", "consistent": 0.6, "explanation": "Partial match - missing context"}
    ]
    
    training_data.extend(edge_cases)
    
    # Save to file
    with open('automated_training_data.json', 'w') as f:
        json.dump(training_data, f, indent=2)
    
    print(f"✅ Created {len(training_data)} training examples")
    print("📁 Saved to: automated_training_data.json")
    
    # Show statistics
    consistent_count = sum(1 for item in training_data if item['consistent'] >= 0.8)
    inconsistent_count = sum(1 for item in training_data if item['consistent'] <= 0.3)
    partial_count = len(training_data) - consistent_count - inconsistent_count
    
    print(f"📊 Statistics:")
    print(f"   Consistent: {consistent_count}")
    print(f"   Inconsistent: {inconsistent_count}")
    print(f"   Partial: {partial_count}")
    
    return training_data

if __name__ == "__main__":
    print("🎯 Training Data Collection Tool")
    print("=" * 40)
    print("Choose an option:")
    print("1. GUI Data Collection Tool")
    print("2. Create Automated Training Data")
    
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == "1":
        print("\n🖥️  Starting GUI tool...")
        app = DataCollectionTool()
        app.run()
    elif choice == "2":
        print("\n🤖 Creating automated training data...")
        create_automated_training_data()
    else:
        print("Invalid choice. Run again and select 1 or 2.")