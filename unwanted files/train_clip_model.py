#!/usr/bin/env python3
"""
CLIP Model Fine-tuning Script for Visual Story Consistency Checker

This script shows how to fine-tune a pre-trained CLIP model on your specific dataset
to improve accuracy for visual-story consistency checking.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
import json
import os
from pathlib import Path
from typing import List, Tuple, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConsistencyDataset(Dataset):
    """Dataset for training visual-story consistency"""
    
    def __init__(self, data_file: str, images_dir: str, processor):
        """
        Initialize dataset
        
        Args:
            data_file: JSON file with image-caption pairs and consistency labels
            images_dir: Directory containing images
            processor: CLIP processor for preprocessing
        """
        self.processor = processor
        self.images_dir = Path(images_dir)
        
        # Load training data
        with open(data_file, 'r') as f:
            self.data = json.load(f)
        
        logger.info(f"Loaded {len(self.data)} training examples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load image
        image_path = self.images_dir / item['image']
        image = Image.open(image_path).convert('RGB')
        
        # Process image and text
        inputs = self.processor(
            text=[item['caption']], 
            images=[image], 
            return_tensors="pt", 
            padding=True,
            truncation=True
        )
        
        # Consistency label (1.0 for consistent, 0.0 for inconsistent)
        label = torch.tensor(item['consistent'], dtype=torch.float32)
        
        return {
            'input_ids': inputs['input_ids'].squeeze(0),
            'attention_mask': inputs['attention_mask'].squeeze(0),
            'pixel_values': inputs['pixel_values'].squeeze(0),
            'label': label
        }

class FineTunedCLIP(nn.Module):
    """Fine-tuned CLIP model for consistency checking"""
    
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(model_name)
        
        # Add a classification head for consistency prediction
        self.consistency_head = nn.Sequential(
            nn.Linear(512, 256),  # CLIP embedding size is 512
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
    def forward(self, input_ids, attention_mask, pixel_values):
        # Get CLIP outputs
        outputs = self.clip(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values
        )
        
        # Compute similarity between image and text embeddings
        image_embeds = outputs.image_embeds
        text_embeds = outputs.text_embeds
        
        # Normalize embeddings
        image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
        
        # Compute cosine similarity
        similarity = torch.cosine_similarity(image_embeds, text_embeds, dim=-1)
        
        # Pass through consistency head
        consistency_score = self.consistency_head(
            torch.cat([image_embeds, text_embeds], dim=1)
        )
        
        return {
            'similarity': similarity,
            'consistency_score': consistency_score.squeeze(-1)
        }

def create_training_data_template():
    """Create a template for training data format"""
    template_data = [
        {
            "image": "sample_child_park.jpg",
            "caption": "A child playing with a red ball in a park",
            "consistent": 1.0,
            "explanation": "Perfect match - caption accurately describes the image"
        },
        {
            "image": "sample_child_park.jpg", 
            "caption": "A dog running on the beach",
            "consistent": 0.0,
            "explanation": "Major mismatch - image shows child in park, caption describes dog on beach"
        },
        {
            "image": "sample_dog_beach.jpg",
            "caption": "A golden retriever running on the beach", 
            "consistent": 1.0,
            "explanation": "Good match - caption correctly describes the dog and setting"
        },
        {
            "image": "sample_dog_beach.jpg",
            "caption": "A person standing in an office",
            "consistent": 0.0,
            "explanation": "Complete mismatch - wrong subject and setting"
        }
    ]
    
    with open('training_data_template.json', 'w') as f:
        json.dump(template_data, f, indent=2)
    
    print("Created training_data_template.json")
    print("Add more examples following this format for better training!")

def train_model(
    data_file: str,
    images_dir: str,
    model_name: str = "openai/clip-vit-base-patch32",
    batch_size: int = 8,
    epochs: int = 10,
    learning_rate: float = 5e-5,
    output_dir: str = "models/fine_tuned_clip"
):
    """Train the fine-tuned CLIP model"""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")
    
    # Initialize processor and model
    processor = CLIPProcessor.from_pretrained(model_name)
    model = FineTunedCLIP(model_name).to(device)
    
    # Create dataset and dataloader
    dataset = ConsistencyDataset(data_file, images_dir, processor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Optimizer and loss function
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()  # Regression loss for consistency scores
    
    # Training loop
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        num_batches = 0
        
        for batch in dataloader:
            # Move to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['label'].to(device)
            
            # Forward pass
            outputs = model(input_ids, attention_mask, pixel_values)
            
            # Compute loss (using consistency score)
            loss = criterion(outputs['consistency_score'], labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        logger.info(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}")
    
    # Save the fine-tuned model
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), f"{output_dir}/model.pth")
    processor.save_pretrained(output_dir)
    
    logger.info(f"Model saved to {output_dir}")
    return model

def evaluate_model(model, data_file: str, images_dir: str):
    """Evaluate the trained model"""
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    dataset = ConsistencyDataset(data_file, images_dir, processor)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    correct_predictions = 0
    total_predictions = 0
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(input_ids, attention_mask, pixel_values)
            
            # Convert to binary prediction (threshold at 0.5)
            predictions = (outputs['consistency_score'] > 0.5).float()
            correct_predictions += (predictions == labels).sum().item()
            total_predictions += len(labels)
    
    accuracy = correct_predictions / total_predictions
    logger.info(f"Model Accuracy: {accuracy:.4f} ({correct_predictions}/{total_predictions})")
    return accuracy

if __name__ == "__main__":
    print("🧠 CLIP Fine-tuning for Visual Consistency Checker")
    print("=" * 60)
    
    # Create training data template
    create_training_data_template()
    
    print("\n📋 Training Steps:")
    print("1. Create training data following the template format")
    print("2. Collect image-caption pairs with consistency labels")
    print("3. Run training with your dataset")
    print("4. Evaluate and iterate")
    
    print("\n💡 To train with your data:")
    print("python train_clip_model.py --data training_data.json --images data/images")
    
    # Example training (uncomment when you have data)
    # if os.path.exists('training_data.json'):
    #     print("\n🚀 Starting training...")
    #     model = train_model('training_data.json', 'data/images')
    #     evaluate_model(model, 'training_data.json', 'data/images')
    # else:
    #     print("\n⚠️  No training data found. Create training_data.json first!")