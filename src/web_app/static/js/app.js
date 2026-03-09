// Text-to-Image Relevance Checker - Interactive JavaScript

class RelevanceChecker {
    constructor() {
        this.init();
        this.setupEventListeners();
        this.isAnalyzing = false;
    }

    init() {
        // Get DOM elements
        this.form = document.getElementById('analysisForm');
        this.textInput = document.getElementById('textInput');
        this.fileInput = document.getElementById('imageInput');
        this.uploadArea = document.getElementById('uploadArea');
        this.analyzeBtn = document.getElementById('analyzeBtn');
        this.resultsSection = document.getElementById('resultsSection');
        this.loadingSection = document.getElementById('loadingSection');
        this.errorSection = document.getElementById('errorSection');

        // Debug: Check if elements are found
        console.log('DOM Elements found:', {
            form: !!this.form,
            textInput: !!this.textInput,
            fileInput: !!this.fileInput,
            uploadArea: !!this.uploadArea,
            analyzeBtn: !!this.analyzeBtn,
            resultsSection: !!this.resultsSection,
            loadingSection: !!this.loadingSection,
            errorSection: !!this.errorSection
        });

        // Initialize character counter
        this.updateCharCounter();
    }

    setupEventListeners() {
        // Form submission
        this.form.addEventListener('submit', (e) => this.handleFormSubmit(e));

        // Text input events
        this.textInput.addEventListener('input', () => this.updateCharCounter());
        this.textInput.addEventListener('input', () => this.validateForm());

        // File input events
        this.fileInput.addEventListener('change', (e) => this.handleFileSelect(e));
        
        // Drag and drop events
        this.uploadArea.addEventListener('dragover', (e) => this.handleDragOver(e));
        this.uploadArea.addEventListener('dragleave', (e) => this.handleDragLeave(e));
        this.uploadArea.addEventListener('drop', (e) => this.handleDrop(e));

        // Modal events
        this.setupModalEvents();

        // Button events
        this.setupButtonEvents();

        // Initial form validation
        this.validateForm();
    }

    setupModalEvents() {
        const modal = document.getElementById('examplesModal');
        const openModal = document.getElementById('openExamplesModal');
        const closeModal = document.querySelector('.modal-close');

        if (openModal) {
            openModal.addEventListener('click', () => this.showModal(modal));
        }

        if (closeModal) {
            closeModal.addEventListener('click', () => this.hideModal(modal));
        }

        // Close modal on backdrop click
        if (modal) {
            modal.addEventListener('click', (e) => {
                if (e.target === modal) this.hideModal(modal);
            });
        }

        // Close modal on escape key
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && modal && !modal.classList.contains('hidden')) {
                this.hideModal(modal);
            }
        });
    }

    setupButtonEvents() {
        const tryAgainBtn = document.getElementById('tryAgainBtn');
        const newAnalysisBtn = document.getElementById('newAnalysisBtn');
        const shareResultsBtn = document.getElementById('shareResultsBtn');

        if (tryAgainBtn) {
            tryAgainBtn.addEventListener('click', () => this.resetAnalysis());
        }

        if (newAnalysisBtn) {
            newAnalysisBtn.addEventListener('click', () => this.resetAnalysis());
        }

        if (shareResultsBtn) {
            shareResultsBtn.addEventListener('click', () => this.shareResults());
        }
    }

    updateCharCounter() {
        const charCount = this.textInput.value.length;
        const maxChars = 500; // Set a reasonable limit
        const counter = document.querySelector('.char-counter');
        
        if (counter) {
            counter.textContent = `${charCount}/${maxChars}`;
            
            if (charCount > maxChars * 0.9) {
                counter.style.color = 'var(--warning-color)';
            } else if (charCount === maxChars) {
                counter.style.color = 'var(--error-color)';
            } else {
                counter.style.color = 'var(--text-secondary)';
            }
        }
    }

    validateForm() {
        const hasText = this.textInput.value.trim().length > 0;
        const hasImage = this.fileInput.files.length > 0;
        
        this.analyzeBtn.disabled = !hasText || !hasImage || this.isAnalyzing;
        
        // Update button text based on validation
        if (!hasText && !hasImage) {
            this.analyzeBtn.innerHTML = '<i class="fas fa-brain"></i> Add text and image to analyze';
        } else if (!hasText) {
            this.analyzeBtn.innerHTML = '<i class="fas fa-brain"></i> Add description text';
        } else if (!hasImage) {
            this.analyzeBtn.innerHTML = '<i class="fas fa-brain"></i> Upload an image';
        } else {
            this.analyzeBtn.innerHTML = '<i class="fas fa-brain"></i> Analyze Relevance';
        }
    }

    handleFileSelect(event) {
        const file = event.target.files[0];
        if (file) {
            this.processFile(file);
        }
    }

    handleDragOver(event) {
        event.preventDefault();
        this.uploadArea.classList.add('drag-over');
    }

    handleDragLeave(event) {
        event.preventDefault();
        this.uploadArea.classList.remove('drag-over');
    }

    handleDrop(event) {
        event.preventDefault();
        this.uploadArea.classList.remove('drag-over');
        
        const files = event.dataTransfer.files;
        if (files.length > 0) {
            this.processFile(files[0]);
        }
    }

    processFile(file) {
        // Validate file type
        if (!file.type.startsWith('image/')) {
            this.showError('Please select a valid image file.');
            return;
        }

        // Validate file size (5MB limit)
        const maxSize = 5 * 1024 * 1024; // 5MB
        if (file.size > maxSize) {
            this.showError('Image file size must be less than 5MB.');
            return;
        }

        // Update file input
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(file);
        this.fileInput.files = dataTransfer.files;

        // Show image preview
        this.showImagePreview(file);
        this.validateForm();
    }

    showImagePreview(file) {
        const reader = new FileReader();
        reader.onload = (e) => {
            // Create preview HTML
            const previewHTML = `
                <div class="image-preview">
                    <img src="${e.target.result}" alt="Preview">
                    <button type="button" class="remove-image" onclick="relevanceChecker.removeImage()">
                        <i class="fas fa-times"></i>
                    </button>
                </div>
            `;
            
            this.uploadArea.innerHTML = previewHTML;
        };
        reader.readAsDataURL(file);
    }

    removeImage() {
        // Reset file input
        this.fileInput.value = '';
        
        // Reset upload area
        this.uploadArea.innerHTML = `
            <div class="upload-content">
                <i class="fas fa-cloud-upload-alt"></i>
                <h3>Drop your image here</h3>
                <p>or click to browse • JPG, PNG, GIF up to 5MB</p>
                <input type="file" id="imageInput" name="image" accept="image/*" required>
            </div>
        `;
        
        // Re-attach file input event listener
        this.fileInput = document.getElementById('imageInput');
        this.fileInput.addEventListener('change', (e) => this.handleFileSelect(e));
        
        this.validateForm();
    }

    async handleFormSubmit(event) {
        event.preventDefault();
        
        if (this.isAnalyzing) {
            return;
        }

        this.isAnalyzing = true;
        this.showLoading();
        
        try {
            const formData = new FormData();
            formData.append('text', this.textInput.value.trim());
            formData.append('image', this.fileInput.files[0]);

            const response = await fetch('/analyze', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();
            console.log('Received data from server:', data); // Debug log
            
            if (data.error) {
                throw new Error(data.error);
            }

            if (!data.success) {
                throw new Error('Server returned unsuccessful response');
            }

            this.showResults(data);
        } catch (error) {
            console.error('Analysis error:', error);
            this.showError(error.message || 'An unexpected error occurred. Please try again.');
        } finally {
            this.isAnalyzing = false;
            this.validateForm();
        }
    }

    showLoading() {
        this.hideAllSections();
        if (this.loadingSection) {
            this.loadingSection.style.display = 'block';
            this.loadingSection.classList.remove('hidden');
        }
        
        // Animate loading steps
        this.animateLoadingSteps();
    }

    animateLoadingSteps() {
        const steps = this.loadingSection.querySelectorAll('.step');
        const stepDuration = 2000; // 2 seconds per step
        
        steps.forEach((step, index) => {
            setTimeout(() => {
                // Remove active class from previous steps
                steps.forEach(s => s.classList.remove('active'));
                // Add active class to current step
                step.classList.add('active');
            }, index * stepDuration);
        });
    }

    showResults(data) {
        console.log('Showing results with data:', data); // Debug log
        this.hideAllSections();
        
        // Show results section using both methods
        if (this.resultsSection) {
            this.resultsSection.style.display = 'block';
            this.resultsSection.classList.remove('hidden');
            console.log('Results section should now be visible');
        } else {
            console.error('Results section not found!');
        }
        
        // Update timestamp
        const timestamp = document.getElementById('analysisTimestamp');
        if (timestamp) {
            timestamp.textContent = new Date().toLocaleString();
        }

        // Update relevance score
        this.updateRelevanceScore(data.overall_score, data.relevance_level);
        
        // Update analysis breakdown
        this.updateAnalysisBreakdown(data);
        
        // Update contradictions
        this.updateContradictions(data.contradictions);
        
        // Update similarity score
        this.updateSimilarityScore(data.similarity_score);
        
        // Update explanation
        this.updateExplanation(data.explanation);
        
        // Scroll to results
        this.resultsSection.scrollIntoView({ behavior: 'smooth' });
    }

    updateRelevanceScore(score, level) {
        const scoreValue = document.getElementById('scoreValue');
        const scoreLevel = document.getElementById('scoreLevel');
        const scoreExplanation = document.getElementById('scoreExplanation');
        const scoreProgress = document.querySelector('.score-progress');
        
        if (scoreValue) scoreValue.textContent = `${Math.round(score)}%`;
        if (scoreLevel) scoreLevel.textContent = level;
        
        // Update score circle animation
        if (scoreProgress) {
            const angle = (score / 100) * 360;
            scoreProgress.style.setProperty('--score-angle', `${angle}deg`);
        }
        
        // Set score level color and explanation
        const colors = {
            'Highly Relevant': { color: 'var(--success-color)', explanation: 'The text and image are highly consistent with each other.' },
            'Relevant': { color: 'var(--primary-color)', explanation: 'The text and image match well with minor differences.' },
            'Partially Relevant': { color: 'var(--warning-color)', explanation: 'Some elements match, but there are notable inconsistencies.' },
            'Not Relevant': { color: 'var(--error-color)', explanation: 'The text and image do not match or contradict each other.' }
        };
        
        const levelData = colors[level] || colors['Not Relevant'];
        
        if (scoreLevel) {
            scoreLevel.style.color = levelData.color;
        }
        
        if (scoreExplanation) {
            scoreExplanation.textContent = levelData.explanation;
        }
    }

    updateAnalysisBreakdown(data) {
        const breakdown = {
            'Generated Caption': data.generated_caption || 'Not available',
            'Key Objects': data.detected_objects ? data.detected_objects.join(', ') : 'None detected',
            'People Detected': data.people_count ? `${data.people_count}` : '0',
            'Actions': data.detected_actions ? data.detected_actions.join(', ') : 'None detected'
        };

        const analysisGrid = document.querySelector('.analysis-grid');
        if (analysisGrid) {
            analysisGrid.innerHTML = Object.entries(breakdown).map(([key, value]) => `
                <div class="analysis-item">
                    <div class="item-header">
                        <i class="fas fa-${this.getIconForItem(key)}"></i>
                        <h5>${key}</h5>
                    </div>
                    <div class="item-content">${value}</div>
                </div>
            `).join('');
        }
    }

    getIconForItem(key) {
        const icons = {
            'Generated Caption': 'eye',
            'Key Objects': 'cube',
            'People Detected': 'users',
            'Actions': 'running'
        };
        return icons[key] || 'info-circle';
    }

    updateContradictions(contradictions) {
        const contradictionsList = document.getElementById('contradictionsList');
        const contradictionsSection = document.querySelector('.contradictions-section');
        
        if (!contradictions || contradictions.length === 0) {
            if (contradictionsSection) {
                contradictionsSection.style.display = 'none';
            }
            return;
        }
        
        if (contradictionsSection) {
            contradictionsSection.style.display = 'block';
        }
        
        if (contradictionsList) {
            contradictionsList.innerHTML = contradictions.map(contradiction => `
                <div class="contradiction-item">
                    <div class="contradiction-type">${contradiction.type || 'Inconsistency'}</div>
                    <div class="contradiction-details">${contradiction.details || contradiction}</div>
                </div>
            `).join('');
        }
    }

    updateSimilarityScore(score) {
        const similarityFill = document.getElementById('similarityFill');
        const similarityScore = document.getElementById('similarityScoreValue');
        
        if (similarityFill) {
            // Animate the progress bar
            setTimeout(() => {
                similarityFill.style.width = `${score}%`;
            }, 500);
        }
        
        if (similarityScore) {
            similarityScore.textContent = `${Math.round(score)}%`;
        }
    }

    updateExplanation(explanation) {
        const explanationText = document.getElementById('explanationText');
        if (explanationText) {
            explanationText.textContent = explanation || 'No explanation available.';
        }
    }

    showError(message) {
        this.hideAllSections();
        if (this.errorSection) {
            this.errorSection.style.display = 'block';
            this.errorSection.classList.remove('hidden');
        }
        
        const errorMessage = document.getElementById('errorMessage');
        if (errorMessage) {
            errorMessage.textContent = message;
        }
    }

    hideAllSections() {
        if (this.resultsSection) {
            this.resultsSection.style.display = 'none';
            this.resultsSection.classList.add('hidden');
        }
        if (this.loadingSection) {
            this.loadingSection.style.display = 'none';
            this.loadingSection.classList.add('hidden');
        }
        if (this.errorSection) {
            this.errorSection.style.display = 'none';
            this.errorSection.classList.add('hidden');
        }
    }

    resetAnalysis() {
        // Clear form
        this.textInput.value = '';
        this.removeImage();
        
        // Hide sections
        this.hideAllSections();
        
        // Reset form state
        this.isAnalyzing = false;
        this.validateForm();
        this.updateCharCounter();
        
        // Scroll to top
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }

    shareResults() {
        const score = document.getElementById('scoreValue')?.textContent || 'N/A';
        const level = document.getElementById('scoreLevel')?.textContent || 'N/A';
        
        const shareText = `I just analyzed text-to-image relevance and got a ${score} score (${level})! Check out this AI-powered consistency checker.`;
        
        if (navigator.share) {
            navigator.share({
                title: 'AI Relevance Analysis Results',
                text: shareText,
                url: window.location.href
            }).catch(err => console.log('Error sharing:', err));
        } else {
            // Fallback to copying to clipboard
            navigator.clipboard.writeText(shareText).then(() => {
                this.showNotification('Results copied to clipboard!');
            }).catch(() => {
                this.showNotification('Unable to share results');
            });
        }
    }

    showNotification(message, type = 'info') {
        // Create notification element
        const notification = document.createElement('div');
        notification.className = `notification notification-${type}`;
        notification.innerHTML = `
            <i class="fas fa-${type === 'success' ? 'check-circle' : 'info-circle'}"></i>
            <span>${message}</span>
        `;
        
        // Add styles
        notification.style.cssText = `
            position: fixed;
            top: 20px;
            right: 20px;
            background: var(--card-color);
            color: var(--text-primary);
            padding: 16px 20px;
            border-radius: 8px;
            border: 1px solid var(--border-color);
            box-shadow: var(--card-shadow);
            z-index: 10000;
            display: flex;
            align-items: center;
            gap: 8px;
            transform: translateX(100%);
            transition: transform 0.3s ease;
        `;
        
        document.body.appendChild(notification);
        
        // Animate in
        setTimeout(() => {
            notification.style.transform = 'translateX(0)';
        }, 10);
        
        // Remove after delay
        setTimeout(() => {
            notification.style.transform = 'translateX(100%)';
            setTimeout(() => {
                document.body.removeChild(notification);
            }, 300);
        }, 3000);
    }

    showModal(modal) {
        if (modal) {
            modal.classList.remove('hidden');
            document.body.style.overflow = 'hidden';
        }
    }

    hideModal(modal) {
        if (modal) {
            modal.classList.add('hidden');
            document.body.style.overflow = '';
        }
    }
}

// Utility functions
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

// Initialize the application when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.relevanceChecker = new RelevanceChecker();
    
    // Add some entrance animations
    const cards = document.querySelectorAll('.analysis-card, .intro-banner');
    cards.forEach((card, index) => {
        card.style.opacity = '0';
        card.style.transform = 'translateY(20px)';
        
        setTimeout(() => {
            card.style.transition = 'opacity 0.6s ease, transform 0.6s ease';
            card.style.opacity = '1';
            card.style.transform = 'translateY(0)';
        }, index * 200);
    });
});

// Add some interactive enhancements
document.addEventListener('DOMContentLoaded', () => {
    // Add hover effects to interactive elements
    const interactiveElements = document.querySelectorAll('.btn, .analysis-item, .scenario');
    
    interactiveElements.forEach(element => {
        element.addEventListener('mouseenter', function() {
            if (!this.disabled) {
                this.style.transform = 'translateY(-2px)';
            }
        });
        
        element.addEventListener('mouseleave', function() {
            this.style.transform = 'translateY(0)';
        });
    });
    
    // Add focus indicators for accessibility
    const focusableElements = document.querySelectorAll('button, input, textarea, [tabindex]');
    
    focusableElements.forEach(element => {
        element.addEventListener('focus', function() {
            this.style.outline = '2px solid var(--primary-color)';
            this.style.outlineOffset = '2px';
        });
        
        element.addEventListener('blur', function() {
            this.style.outline = '';
            this.style.outlineOffset = '';
        });
    });
});

// Handle service worker registration for PWA capabilities (optional)
if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
        // Service worker registration would go here if needed
        console.log('App loaded successfully');
    });
}