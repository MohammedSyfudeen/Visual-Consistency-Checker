# Visual Story Consistency Checker

A machine learning system that analyzes visual-story consistency between images and text captions using CLIP (Contrastive Language-Image Pre-training).

## 🎯 Project Overview

Given a sequence of images and story text, this system checks if the images and text are consistent—whether the visuals match the events, characters, and objects described in the story.

## 📁 Project Structure

```
Visual consistency checker/
├── .venv/                     # Python virtual environment
├── app/                       # Flask web application
│   └── app.py                # Main web interface with CLIP integration
├── data/                     # Dataset storage
│   ├── images/               # Image files
│   └── captions.csv         # Image-caption pairs
├── inference/                # Core ML inference module
│   └── clip_checker.py      # CLIP-based consistency checker
├── notebooks/                # Jupyter analysis notebooks
│   ├── 01_data_preparation.ipynb
│   ├── 02_feature_extraction.ipynb
│   └── 03_model_training.ipynb
├── scripts/                  # Utility scripts
│   ├── create_sample_images.py      # Generate test images
│   ├── coco_to_captions.py         # Convert COCO JSON to CSV
│   ├── import_texts_and_images.py  # Dataset import utility
│   └── validate_dataset.py         # Dataset validation
├── tests/                    # Unit tests
│   └── test_consistency_checker.py
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## 🚀 Quick Start

### 1. Environment Setup

Create and activate a virtual environment (PowerShell):

```powershell
# Clone or navigate to the project directory
cd "c:\Visual consistency checker"

# Create virtual environment
python -m venv .venv

# Activate environment (PowerShell)
.\.venv\Scripts\Activate.ps1

# Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Test with Sample Data

The project includes sample images and captions for testing:

```powershell
# Create sample test images
python .\scripts\create_sample_images.py

# Run the web application
python .\app\app.py
```

Navigate to `http://localhost:5000` to access the web interface.

### 3. Using Your Own Dataset

#### Option A: COCO Dataset
If you have COCO-format annotation files:

```powershell
# Convert COCO captions to project format
python .\visual_story_checker\scripts\coco_to_captions.py --coco .\path\to\captions.json --out .\data\captions.csv --first
```

#### Option B: Custom Dataset
For image files with separate text files:

```powershell
# Import images and text files
python .\visual_story_checker\scripts\import_texts_and_images.py --images "C:\path\to\images" --texts "C:\path\to\texts"
```

#### Validate Dataset
```powershell
# Check for missing files, duplicates, etc.
python .\visual_story_checker\scripts\validate_dataset.py
```

## 🔧 Technical Details

### Core Technology
- **CLIP Model**: Uses OpenAI's CLIP (openai/clip-vit-base-patch32) for vision-language understanding
- **Similarity Metric**: Cosine similarity between image and text embeddings
- **Framework**: PyTorch with Hugging Face Transformers

### Consistency Scoring
- **High (≥0.4)**: Very strong alignment between image and caption
- **Medium (0.25-0.4)**: Moderate alignment, generally consistent
- **Low (0.1-0.25)**: Weak alignment, likely inconsistent
- **Very Low (<0.1)**: Very weak alignment, clearly inconsistent

### Web Interface Features
- Upload images and enter captions for real-time consistency checking
- Visual feedback with confidence scores and explanations
- Responsive design with clear result indicators

## 📊 Usage Examples

### Python API

```python
from inference.clip_checker import ConsistencyChecker

# Initialize checker
checker = ConsistencyChecker()

# Check single image-caption pair
result = checker.check_consistency(
    "data/images/sample_child_park.jpg", 
    "A child playing with a red ball in a park"
)

print(f"Consistent: {result['consistent']}")
print(f"Score: {result['similarity_score']}")
print(f"Explanation: {result['explanation']}")

# Batch processing
pairs = [
    ("image1.jpg", "Caption 1"),
    ("image2.jpg", "Caption 2")
]
results = checker.batch_check(pairs)
```

### Command Line Testing

```powershell
# Test the inference module directly
cd "c:\Visual consistency checker"
python -c "
from inference.clip_checker import check_image_caption_consistency
result = check_image_caption_consistency('data/images/sample_child_park.jpg', 'A child playing with a red ball in a park')
print('Consistency:', result['consistent'])
print('Score:', result['similarity_score'])
print('Explanation:', result['explanation'])
"
```

## 🧪 Testing

Run the test suite:

```powershell
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python .\tests\test_consistency_checker.py
```

## 📝 Jupyter Notebooks

The project includes analysis notebooks:

1. **01_data_preparation.ipynb**: Load and explore datasets
2. **02_feature_extraction.ipynb**: Extract CLIP embeddings
3. **03_model_training.ipynb**: Advanced model fine-tuning

Run notebooks:

```powershell
# Install Jupyter (if not already installed)
pip install jupyter

# Start Jupyter
jupyter notebook
```

## 🔧 System Requirements

### Dependencies
- Python 3.8+
- PyTorch (CPU or CUDA)
- Transformers (Hugging Face)
- Flask
- PIL/Pillow
- NumPy, Pandas

### Hardware
- **Minimum**: 4GB RAM, CPU-only
- **Recommended**: 8GB+ RAM, NVIDIA GPU with CUDA support
- **Storage**: 2GB+ for CLIP model and datasets

## 🌐 Google Colab Usage

To run in Google Colab:

1. Upload the project to Google Drive
2. Mount Drive and install dependencies:

```python
from google.colab import drive
drive.mount('/content/drive')

# Navigate to project
%cd /content/drive/MyDrive/visual_story_checker

# Install requirements
!pip install -r requirements.txt

# Run consistency check
from inference.clip_checker import ConsistencyChecker
checker = ConsistencyChecker()
```

## 🐛 Troubleshooting

### Common Issues

1. **CLIP model download fails**
   ```powershell
   # Manual download with specific cache directory
   python -c "from transformers import CLIPModel; CLIPModel.from_pretrained('openai/clip-vit-base-patch32')"
   ```

2. **Out of memory errors**
   - Use CPU-only mode: Set `CUDA_VISIBLE_DEVICES=""` environment variable
   - Reduce batch size in `batch_check()` method

3. **Import errors**
   - Ensure virtual environment is activated
   - Check that all dependencies are installed: `pip list`

4. **Web app not loading**
   - Check that Flask is running: `python .\app\app.py`
   - Verify port 5000 is available

### Performance Optimization

- **GPU Usage**: Automatically detects and uses CUDA if available
- **Model Caching**: CLIP model is cached locally after first download
- **Batch Processing**: Use `batch_check()` for multiple image-caption pairs

## 📚 Additional Resources

- [CLIP Paper](https://arxiv.org/abs/2103.00020)
- [Hugging Face CLIP Documentation](https://huggingface.co/docs/transformers/model_doc/clip)
- [PyTorch Installation Guide](https://pytorch.org/get-started/locally/)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Run the test suite
5. Submit a pull request

## 📄 License

This project is for educational and research purposes. Please check the licenses of individual components (CLIP, PyTorch, etc.) for commercial usage rights.
