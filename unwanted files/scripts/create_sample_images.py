#!/usr/bin/env python3
"""
Create sample test images for the Visual Story Consistency Checker
"""

from PIL import Image, ImageDraw, ImageFont
import numpy as np
from pathlib import Path

def create_sample_images():
    """Create sample images for testing"""
    
    # Ensure data/images directory exists
    images_dir = Path("data/images")
    images_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample 1: Child with ball in park (matches caption)
    img1 = Image.new('RGB', (400, 300), color='lightgreen')
    draw1 = ImageDraw.Draw(img1)
    
    # Draw simple park scene
    # Grass
    draw1.rectangle([0, 200, 400, 300], fill='green')
    # Sky
    draw1.rectangle([0, 0, 400, 200], fill='lightblue')
    # Sun
    draw1.ellipse([320, 20, 380, 80], fill='yellow')
    # Tree
    draw1.rectangle([50, 120, 70, 200], fill='brown')
    draw1.ellipse([30, 100, 90, 140], fill='darkgreen')
    # Child (simple stick figure)
    draw1.ellipse([150, 150, 170, 170], fill='peachpuff')  # head
    draw1.rectangle([158, 170, 162, 190], fill='blue')     # body
    draw1.line([160, 175, 145, 185], fill='blue', width=2) # arm
    draw1.line([160, 175, 175, 185], fill='blue', width=2) # arm
    draw1.line([160, 190, 150, 210], fill='blue', width=2) # leg
    draw1.line([160, 190, 170, 210], fill='blue', width=2) # leg
    # Ball
    draw1.ellipse([180, 180, 200, 200], fill='red')
    
    img1.save(images_dir / "sample_child_park.jpg", "JPEG")
    
    # Sample 2: Beach scene (for dog on beach caption)
    img2 = Image.new('RGB', (400, 300), color='lightblue')
    draw2 = ImageDraw.Draw(img2)
    
    # Beach scene
    draw2.rectangle([0, 0, 400, 150], fill='lightblue')    # sky
    draw2.rectangle([0, 150, 400, 200], fill='yellow')     # sand
    draw2.rectangle([0, 200, 400, 300], fill='blue')       # water
    # Waves
    for i in range(0, 400, 40):
        draw2.arc([i, 190, i+30, 210], 0, 180, fill='white', width=2)
    # Dog (simple shape)
    draw2.ellipse([180, 140, 220, 160], fill='goldenrod')  # body
    draw2.ellipse([170, 135, 185, 150], fill='goldenrod')  # head
    draw2.rectangle([175, 160, 180, 170], fill='goldenrod') # legs
    draw2.rectangle([195, 160, 200, 170], fill='goldenrod')
    draw2.rectangle([205, 160, 210, 170], fill='goldenrod')
    draw2.rectangle([215, 160, 220, 170], fill='goldenrod')
    
    img2.save(images_dir / "sample_dog_beach.jpg", "JPEG")
    
    # Sample 3: City night scene
    img3 = Image.new('RGB', (400, 300), color='darkblue')
    draw3 = ImageDraw.Draw(img3)
    
    # Night city
    draw3.rectangle([0, 0, 400, 100], fill='darkblue')     # night sky
    # Buildings
    for i in range(0, 400, 80):
        height = np.random.randint(120, 200)
        draw3.rectangle([i, 300-height, i+60, 300], fill='black')
        # Windows (neon lights)
        for y in range(300-height+20, 300, 30):
            for x in range(i+10, i+50, 15):
                color = np.random.choice(['yellow', 'red', 'blue', 'green'])
                draw3.rectangle([x, y, x+8, y+15], fill=color)
    
    img3.save(images_dir / "sample_city_night.jpg", "JPEG")
    
    print("Sample images created successfully:")
    print("- sample_child_park.jpg (matches: 'A child playing with a red ball in a park')")
    print("- sample_dog_beach.jpg (matches: 'A golden retriever running on the beach')")
    print("- sample_city_night.jpg (matches: 'A busy city street at night with neon lights')")

if __name__ == "__main__":
    create_sample_images()