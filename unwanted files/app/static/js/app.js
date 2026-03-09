// Visual Consistency Checker - JavaScript Functionality

class VisualConsistencyChecker {
    constructor() {
        this.initializeElements();
        this.setupEventListeners();
        this.setupDragAndDrop();
    }

    initializeElements() {
        this.textInput = document.getElementById('textInput');
        this.imageInput = document.getElementById('imageInput');
        this.uploadArea = document.getElementById('uploadArea');
        this.imagePreview = document.getElementById('imagePreview');
        this.previewImg = document.getElementById('previewImg');
        this.analyzeForm = document.getElementById('analyzeForm');
        this.analyzeBtn = document.getElementById('analyzeBtn');
        this.charCount = document.getElementById('charCount');
        this.confidenceSlider = document.getElementById('confidenceSlider');
        this.confidenceValue = document.getElementById('confidenceValue');
        
        // Result elements
        this.resultsSection = document.getElementById('resultsSection');
        this.loadingSection = document.getElementById('loadingSection');
        this.errorSection = document.getElementById('errorSection');
        
        this.scoreValue = document.getElementById('scoreValue');
        this.scoreLevel = document.getElementById('scoreLevel');
        this.scoreDescription = document.getElementById('scoreDescription');
        this.detectedObjects = document.getElementById('detectedObjects');
        this.correctMatches = document.getElementById('correctMatches');
        this.missedItems = document.getElementById('missedItems');
        this.extraItems = document.getElementById('extraItems');
        this.summaryText = document.getElementById('summaryText');
        this.resultTimestamp = document.getElementById('resultTimestamp');
        this.errorMessage = document.getElementById('errorMessage');
    }

    setupEventListeners() {
        // Text input character counter
        this.textInput.addEventListener('input', () => {
            const length = this.textInput.value.length;
            this.charCount.textContent = length;
            this.charCount.style.color = length > 250 ? 'var(--error-color)' : 'var(--text-secondary)';
            this.updateSubmitButton();
        });

        // Image input change
        this.imageInput.addEventListener('change', (e) => {
            this.handleImageSelect(e.target.files[0]);
        });

        // Form submission
        this.analyzeForm.addEventListener('submit', (e) => {
            e.preventDefault();
            this.analyzeConsistency();
        });

        // Upload area click
        this.uploadArea.addEventListener('click', () => {
            this.imageInput.click();
        });

        // Confidence slider
        this.confidenceSlider.addEventListener('input', (e) => {
            const value = parseFloat(e.target.value);
            this.confidenceValue.textContent = Math.round(value * 100) + '%';
        });
    }

    setupDragAndDrop() {
        // Prevent default drag behaviors
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            this.uploadArea.addEventListener(eventName, this.preventDefaults, false);
        });

        // Highlight drop area when item is dragged over it
        ['dragenter', 'dragover'].forEach(eventName => {
            this.uploadArea.addEventListener(eventName, () => {
                this.uploadArea.classList.add('drag-over');
            }, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            this.uploadArea.addEventListener(eventName, () => {
                this.uploadArea.classList.remove('drag-over');
            }, false);
        });

        // Handle dropped files
        this.uploadArea.addEventListener('drop', (e) => {
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                this.handleImageSelect(files[0]);
            }
        }, false);
    }

    preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    handleImageSelect(file) {
        if (!file) return;

        // Validate file type
        if (!file.type.startsWith('image/')) {
            this.showError('Please select a valid image file.');
            return;
        }

        // Validate file size (16MB max)
        if (file.size > 16 * 1024 * 1024) {
            this.showError('Image file is too large. Please select an image smaller than 16MB.');
            return;
        }

        // Preview the image
        const reader = new FileReader();
        reader.onload = (e) => {
            this.previewImg.src = e.target.result;
            this.uploadArea.style.display = 'none';
            this.imagePreview.style.display = 'block';
            this.updateSubmitButton();
        };
        reader.readAsDataURL(file);
    }

    updateSubmitButton() {
        const hasText = this.textInput.value.trim().length > 0;
        const hasImage = this.imagePreview.style.display === 'block';
        this.analyzeBtn.disabled = !(hasText && hasImage);
    }

    async analyzeConsistency() {
        try {
            this.showLoading();

            const formData = new FormData();
            formData.append('text', this.textInput.value.trim());
            formData.append('image', this.imageInput.files[0]);
            formData.append('confidence', this.confidenceSlider.value);

            const response = await fetch('/analyze', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (response.ok && data.success) {
                this.displayResults(data);
            } else {
                this.showError(data.error || 'Analysis failed. Please try again.');
            }

        } catch (error) {
            console.error('Analysis error:', error);
            this.showError('Network error. Please check your connection and try again.');
        }
    }

    displayResults(data) {
        this.hideAllSections();
        
        // Update timestamp
        const timestamp = new Date(data.timestamp).toLocaleString();
        this.resultTimestamp.textContent = timestamp;

        // Display consistency score
        this.displayConsistencyScore(data.analysis);

        // Display detected objects
        this.displayDetectedObjects(data.detections);

        // Display analysis details
        this.displayAnalysisDetails(data.analysis);

        // Display summary
        this.summaryText.textContent = data.analysis.analysis_summary || 'Analysis completed.';

        // Show results section
        this.resultsSection.style.display = 'block';
    }

    displayConsistencyScore(analysis) {
        const score = analysis.consistency_score || 0;
        const level = analysis.consistency_level || 'Unknown';
        
        this.scoreValue.textContent = Math.round(score * 100) + '%';
        this.scoreLevel.textContent = level;
        
        // Update score circle
        const scoreCircle = document.querySelector('.score-circle');
        const angle = score * 360;
        scoreCircle.style.setProperty('--score-angle', `${angle}deg`);
        
        // Set level color and description
        let color, description;
        switch (level.toLowerCase()) {
            case 'high':
                color = 'var(--success-color)';
                description = 'Excellent match between your description and detected objects!';
                break;
            case 'moderate':
                color = 'var(--warning-color)';
                description = 'Good match with some differences.';
                break;
            case 'low':
                color = 'var(--error-color)';
                description = 'Significant differences found.';
                break;
            case 'perfect':
                color = 'var(--success-color)';
                description = 'Perfect consistency!';
                break;
            default:
                color = 'var(--text-secondary)';
                description = 'Analysis completed.';
        }
        
        this.scoreLevel.style.color = color;
        this.scoreDescription.textContent = description;
    }

    displayDetectedObjects(detections) {
        if (!detections || !detections.detections || detections.detections.length === 0) {
            this.detectedObjects.innerHTML = '<span class="no-objects">No objects detected</span>';
            return;
        }

        const objectsHtml = detections.detections.map(detection => {
            const confidence = Math.round(detection.confidence * 100);
            return `
                <div class="object-tag">
                    <span>${detection.class_name}</span>
                    <span class="confidence">${confidence}%</span>
                </div>
            `;
        }).join('');

        this.detectedObjects.innerHTML = objectsHtml;
    }

    displayAnalysisDetails(analysis) {
        // Correct matches
        const matches = analysis.matches || [];
        this.correctMatches.textContent = matches.length > 0 ? matches.join(', ') : 'None';

        // Missed items (mentioned but not detected)
        const mismatches = analysis.mismatches || [];
        this.missedItems.textContent = mismatches.length > 0 ? mismatches.join(', ') : 'None';

        // Extra items (detected but not mentioned)
        const notMentioned = analysis.not_mentioned || [];
        this.extraItems.textContent = notMentioned.length > 0 ? notMentioned.join(', ') : 'None';
    }

    showLoading() {
        this.hideAllSections();
        this.loadingSection.style.display = 'block';
    }

    showError(message) {
        this.hideAllSections();
        this.errorMessage.textContent = message;
        this.errorSection.style.display = 'block';
    }

    hideAllSections() {
        this.resultsSection.style.display = 'none';
        this.loadingSection.style.display = 'none';
        this.errorSection.style.display = 'none';
    }
}

// Global functions for button actions
function removeImage() {
    const checker = window.consistencyChecker;
    checker.imageInput.value = '';
    checker.uploadArea.style.display = 'block';
    checker.imagePreview.style.display = 'none';
    checker.updateSubmitButton();
}

function clearAll() {
    const checker = window.consistencyChecker;
    checker.textInput.value = '';
    checker.charCount.textContent = '0';
    removeImage();
    checker.hideAllSections();
}

function tryAnother() {
    clearAll();
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

function tryAgain() {
    const checker = window.consistencyChecker;
    checker.hideAllSections();
}

function shareResult() {
    // Implement sharing functionality
    if (navigator.share) {
        navigator.share({
            title: 'Visual Consistency Check Result',
            text: 'Check out my visual consistency analysis result!',
            url: window.location.href
        }).catch(console.error);
    } else {
        // Fallback: copy link to clipboard
        navigator.clipboard.writeText(window.location.href).then(() => {
            alert('Link copied to clipboard!');
        }).catch(() => {
            alert('Unable to share. Please copy the URL manually.');
        });
    }
}

// Add drag over styles
const style = document.createElement('style');
style.textContent = `
    .upload-area.drag-over {
        border-color: var(--primary-color) !important;
        background-color: rgba(29, 155, 240, 0.1) !important;
        transform: scale(1.02);
    }
    
    .no-objects {
        color: var(--text-secondary);
        font-style: italic;
        padding: 10px;
        display: block;
        text-align: center;
        border: 1px dashed var(--border-color);
        border-radius: 8px;
    }
`;
document.head.appendChild(style);

// Initialize the application when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.consistencyChecker = new VisualConsistencyChecker();
    
    // Add some visual enhancements
    const observerOptions = {
        threshold: 0.1,
        rootMargin: '0px 0px -50px 0px'
    };

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.style.opacity = '1';
                entry.target.style.transform = 'translateY(0)';
            }
        });
    }, observerOptions);

    // Observe elements for scroll animations
    document.querySelectorAll('.compose-card, .result-card, .loading-card, .error-card').forEach(el => {
        el.style.opacity = '0';
        el.style.transform = 'translateY(20px)';
        el.style.transition = 'opacity 0.4s ease, transform 0.4s ease';
        observer.observe(el);
    });
    
    // Initialize with fade in
    setTimeout(() => {
        document.querySelectorAll('.compose-card').forEach(el => {
            el.style.opacity = '1';
            el.style.transform = 'translateY(0)';
        });
    }, 100);
});

// Add some Easter eggs and polish
document.addEventListener('keydown', (e) => {
    // Ctrl/Cmd + Enter to submit form
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        const form = document.getElementById('analyzeForm');
        if (!window.consistencyChecker.analyzeBtn.disabled) {
            form.dispatchEvent(new Event('submit'));
        }
    }
});

// Add visual feedback for form interactions
document.addEventListener('focusin', (e) => {
    if (e.target.matches('input, textarea')) {
        e.target.parentElement.style.transform = 'scale(1.01)';
    }
});

document.addEventListener('focusout', (e) => {
    if (e.target.matches('input, textarea')) {
        e.target.parentElement.style.transform = 'scale(1)';
    }
});

console.log('🎉 Visual Consistency Checker initialized successfully!');