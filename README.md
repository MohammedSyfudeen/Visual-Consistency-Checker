# AI Text-to-Image Relevance Checker

An advanced AI-powered system that analyzes the semantic relevance between text descriptions and images. Using state-of-the-art models like BLIP and CLIP, this application can detect inconsistencies in gender, actions, context, and objects between user-provided text and uploaded images.

## ✨ Features

- **Advanced AI Analysis**: Uses BLIP for image captioning and CLIP for semantic similarity
- **Contradiction Detection**: Identifies mismatches in gender, actions, objects, and context
- **Interactive Web Interface**: Beautiful Twitter-like dark theme UI
- **Real-time Analysis**: Instant feedback with detailed scoring and explanations
- **Comprehensive Results**: Detailed breakdown of relevance scores, contradictions, and similarities

## 🎯 Use Cases

Perfect for detecting inconsistencies like:
- "A boy eating an apple" vs. image of a girl eating an apple
- "People running in a park" vs. image of people sitting
- "A red car on the street" vs. image of a blue car
- Context mismatches and object contradictions

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- 4GB+ RAM (for AI models)
- Modern web browser

### Installation

1. **Clone or download this repository**
   ```bash
   cd "Visual consistency checker"
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Test the setup** (optional)
   ```bash
   python test_setup.py
   ```

4. **Start the application**
   ```bash
   cd src/web_app
   python app.py
   ```

5. **Open your browser**
   Navigate to `http://localhost:5000`

## 📁 Project Structure

```
Visual consistency checker/
├── src/
│   ├── ai_models/
│   │   ├── image_captioning.py     # BLIP-based image captioning
│   │   └── semantic_analyzer.py    # CLIP-based semantic analysis
│   └── web_app/
│       ├── app.py                  # Flask web application
│       ├── templates/
│       │   └── index.html          # Main web interface
│       └── static/
│           ├── css/
│           │   └── style.css       # Twitter-like styling
│           └── js/
│               └── app.js          # Interactive functionality
├── requirements.txt                # Python dependencies
├── test_setup.py                  # System verification script
└── README.md                      # This file
```

## 🛠️ How It Works

### 1. Image Analysis
- **BLIP Model**: Generates detailed captions describing the image
- **Object Detection**: Identifies key objects, people, and actions
- **Context Analysis**: Understands the scene and setting

### 2. Text Processing
- **Semantic Parsing**: Analyzes user-provided text for key elements
- **Entity Extraction**: Identifies people, objects, actions, and descriptors
- **Intent Understanding**: Determines what the text is describing

### 3. Relevance Scoring
- **CLIP Similarity**: Measures overall text-image alignment
- **Contradiction Detection**: Identifies specific mismatches
- **Context Consistency**: Evaluates scene and setting matches
- **Confidence Scoring**: Provides reliability metrics

### 4. Results Presentation
- **Overall Score**: 0-100% relevance rating
- **Detailed Breakdown**: Analysis of specific elements
- **Contradiction List**: Specific inconsistencies found
- **Explanation**: Human-readable analysis summary

## 🎨 User Interface

The application features a modern, Twitter-like dark theme interface with:

- **Intuitive Input**: Simple text area and drag-and-drop image upload
- **Real-time Validation**: Instant feedback on form completion
- **Loading Animation**: Engaging progress indicators during analysis
- **Rich Results**: Comprehensive analysis display with visual elements
- **Responsive Design**: Works on desktop, tablet, and mobile devices

## 🧠 AI Models Used

### BLIP (Bootstrapping Language-Image Pre-training)
- **Purpose**: Generate detailed image captions
- **Capabilities**: Understands objects, people, actions, and scenes
- **Model**: `Salesforce/blip-image-captioning-base`

### CLIP (Contrastive Language-Image Pre-training)
- **Purpose**: Measure text-image similarity
- **Capabilities**: Cross-modal understanding and similarity scoring
- **Model**: `openai/clip-vit-base-patch32`

### Sentence Transformers
- **Purpose**: Text semantic similarity analysis
- **Capabilities**: Understanding text meaning and context
- **Model**: `all-MiniLM-L6-v2`

## 🔧 Configuration

The AI models are configured in the respective modules:

- **Image Captioning**: `src/ai_models/image_captioning.py`
- **Semantic Analysis**: `src/ai_models/semantic_analyzer.py`

Default settings provide optimal performance for most use cases. Advanced users can modify model parameters and thresholds.

## 📊 Performance Notes

### First Run
- Models will be downloaded automatically (several GB)
- Initial analysis may take longer as models load
- Subsequent analyses are much faster

### System Requirements
- **Minimum**: 4GB RAM, dual-core processor
- **Recommended**: 8GB+ RAM, GPU for faster processing
- **Storage**: 5GB free space for models and cache

## 🐛 Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   pip install -r requirements.txt
   ```

2. **Model Download Fails**
   - Check internet connection
   - Ensure sufficient disk space
   - Try running `python test_setup.py`

3. **Out of Memory**
   - Close other applications
   - Use smaller images (resize to 512px max)
   - Restart the application

4. **Slow Performance**
   - GPU acceleration will help significantly
   - Reduce image size before upload
   - Ensure adequate RAM available

### Getting Help

Run the system check to identify issues:
```bash
python test_setup.py
```

## 🤝 Contributing

This project is designed for educational and research purposes. Contributions and improvements are welcome!

## 📄 License

This project is for educational use. Please respect the licenses of the underlying AI models:
- BLIP: Salesforce Research License
- CLIP: MIT License
- Other dependencies: See individual package licenses

## 🌟 Examples

### Highly Relevant (90%+)
- **Text**: "A woman walking her dog in the park"
- **Image**: Woman with leash walking golden retriever on grass

### Partially Relevant (50-70%)
- **Text**: "Children playing soccer"
- **Image**: Children playing basketball (different sport, same context)

### Not Relevant (0-30%)
- **Text**: "A man driving a red car"
- **Image**: Woman riding a bicycle (different person, different vehicle)

## 🔮 Future Enhancements

- [ ] Support for multiple images
- [ ] Batch processing capabilities
- [ ] API endpoint for developers
- [ ] Enhanced mobile experience
- [ ] Custom model fine-tuning options
- [ ] Integration with popular platforms

---

**Ready to start analyzing?** Run `python test_setup.py` to verify your installation, then launch the application with `python src/web_app/app.py`!