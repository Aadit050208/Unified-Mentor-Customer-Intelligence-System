// Client Compass - Premium Interactive JavaScript

// Initialize on DOM load
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
});

function initializeApp() {
    setupTabs();
    setupForms();
    setupAnimations();
    setupInputEnhancements();
}

// Premium Tab Switching with Smooth Transitions
function setupTabs() {
    const tabButtons = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');
    
    tabButtons.forEach((button, index) => {
        button.addEventListener('click', () => {
            const targetTab = button.getAttribute('data-tab');
            
            // Remove active class with animation
            tabButtons.forEach(btn => {
                btn.classList.remove('active');
                btn.style.transform = 'scale(0.95)';
            });
            
            tabContents.forEach(content => {
                content.style.opacity = '0';
                content.style.transform = 'translateY(20px)';
                setTimeout(() => {
                    content.classList.remove('active');
                }, 200);
            });
            
            // Add active class with animation
            setTimeout(() => {
                button.classList.add('active');
                button.style.transform = 'scale(1)';
                
                const targetContent = document.getElementById(targetTab);
                targetContent.classList.add('active');
                setTimeout(() => {
                    targetContent.style.opacity = '1';
                    targetContent.style.transform = 'translateY(0)';
                }, 50);
            }, 200);
        });
        
        // Initial animation delay
        setTimeout(() => {
            button.style.opacity = '1';
            button.style.transform = 'translateY(0)';
        }, index * 100);
    });
}

// Premium Form Setup
function setupAnalyzerForm() {
    const form = document.getElementById('analyzerForm');
    const resultsDiv = document.getElementById('analyzerResults');
    
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // Show premium loading state
        showLoadingState(resultsDiv, 'Analyzing ticket with AI...');
        
        // Get form data
        const formData = {
            ticket_subject: document.getElementById('ticket_subject').value,
            ticket_description: document.getElementById('ticket_description').value,
            ticket_priority: document.getElementById('ticket_priority').value,
            ticket_channel: document.getElementById('ticket_channel').value,
            product_category: document.getElementById('product_category').value
        };
        
        try {
            const response = await fetch('/api/predict/full', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(formData)
            });
            
            const data = await response.json();
            
            if (response.ok) {
                displayAnalyzerResults(data);
            } else {
                showError(resultsDiv, data.error || 'An error occurred');
            }
        } catch (error) {
            showError(resultsDiv, `Failed to analyze ticket: ${error.message}`);
        }
    });
}

function setupPredictionForm() {
    const form = document.getElementById('predictionForm');
    const resultsDiv = document.getElementById('predictionResults');
    
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        showLoadingState(resultsDiv, 'Generating predictions...');
        
        const formData = {
            ticket_priority: document.getElementById('pred_priority').value,
            ticket_channel: document.getElementById('pred_channel').value,
            ticket_type: document.getElementById('pred_type').value,
            first_response_time: parseFloat(document.getElementById('first_response').value),
            time_to_resolution: parseFloat(document.getElementById('resolution_time').value),
            response_efficiency: parseFloat(document.getElementById('response_efficiency').value)
        };
        
        try {
            const response = await fetch('/api/predict/full', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(formData)
            });
            
            const data = await response.json();
            
            if (response.ok) {
                displayPredictionResults(data);
            } else {
                showError(resultsDiv, data.error || 'An error occurred');
            }
        } catch (error) {
            showError(resultsDiv, `Failed to generate predictions: ${error.message}`);
        }
    });
}

// Premium Loading State
function showLoadingState(container, message) {
    container.classList.remove('hidden');
    container.innerHTML = `
        <div style="text-align: center; padding: 3rem;">
            <div class="loader"></div>
            <p style="margin-top: 1.5rem; font-size: 1.1rem; color: var(--text-secondary); font-weight: 500;">
                ${message}
            </p>
            <div style="margin-top: 1rem; display: flex; justify-content: center; gap: 0.5rem;">
                <div style="width: 8px; height: 8px; background: #667eea; border-radius: 50%; animation: bounce 1.4s infinite;"></div>
                <div style="width: 8px; height: 8px; background: #764ba2; border-radius: 50%; animation: bounce 1.4s infinite 0.2s;"></div>
                <div style="width: 8px; height: 8px; background: #f093fb; border-radius: 50%; animation: bounce 1.4s infinite 0.4s;"></div>
            </div>
        </div>
        <style>
            @keyframes bounce {
                0%, 80%, 100% { transform: scale(0); }
                40% { transform: scale(1); }
            }
        </style>
    `;
}

// Premium Error Display
function showError(container, message) {
    container.classList.remove('hidden');
    container.innerHTML = `
        <div class="result-section" style="border-left-color: #ef4444; animation: shake 0.5s;">
            <h3 style="color: #ef4444;">⚠️ Error</h3>
            <p style="color: var(--text-secondary); margin-top: 0.5rem;">${message}</p>
        </div>
        <style>
            @keyframes shake {
                0%, 100% { transform: translateX(0); }
                25% { transform: translateX(-10px); }
                75% { transform: translateX(10px); }
            }
        </style>
    `;
}

// Premium Results Display
function displayAnalyzerResults(data) {
    const resultsDiv = document.getElementById('analyzerResults');
    let html = '<div style="margin-bottom: 2rem;"><h3 style="font-size: 2rem; background: var(--primary-gradient); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">✅ Analysis Complete!</h3></div>';
    
    // Sentiment & Emotion with animation
    if (data.sentiment) {
        const emotion = data.sentiment.emotion.toLowerCase();
        const emotionEmoji = {
            'calm': '😌',
            'frustrated': '😤',
            'angry': '😠',
            'neutral': '😐'
        };
        
        html += `
            <div class="result-section" style="animation-delay: 0.1s;">
                <h3>${emotionEmoji[emotion] || '😊'} Emotional State</h3>
                <div class="result-grid">
                    <div class="result-item">
                        <strong>Emotion</strong>
                        <span class="value emotion-${emotion}">${data.sentiment.emotion}</span>
                    </div>
                    <div class="result-item">
                        <strong>Sentiment</strong>
                        <span class="value">${data.sentiment.sentiment}</span>
                    </div>
                    <div class="result-item">
                        <strong>Confidence</strong>
                        <span class="value">${(data.sentiment.confidence * 100).toFixed(1)}%</span>
                    </div>
                </div>
            </div>
        `;
    }
    
    // Categorization
    if (data.categorization) {
        html += `
            <div class="result-section" style="animation-delay: 0.2s;">
                <h3>🏷️ Ticket Categorization</h3>
                <div class="result-grid">
                    <div class="result-item">
                        <strong>Type</strong>
                        <span class="value">${data.categorization.ticket_type}</span>
                    </div>
                    <div class="result-item">
                        <strong>Priority</strong>
                        <span class="value">${data.categorization.priority}</span>
                    </div>
                    <div class="result-item">
                        <strong>Urgency</strong>
                        <span class="value">${data.categorization.urgency}</span>
                    </div>
                </div>
            </div>
        `;
    }
    
    // Satisfaction Prediction with animated gauge
    if (data.satisfaction) {
        const score = data.satisfaction.satisfaction_score;
        const percentage = (score / 5) * 100;
        html += `
            <div class="result-section" style="animation-delay: 0.3s;">
                <h3>⭐ Predicted Satisfaction</h3>
                <div style="text-align: center; margin: 2rem 0;">
                    <div class="gauge" style="--percentage: ${percentage}%">
                        <div class="gauge-value">${score.toFixed(1)}</div>
                    </div>
                    </div>
                    <p style="margin-top: 1.5rem; font-size: 1.2rem; font-weight: 600;">
                        Category: <strong style="background: var(--primary-gradient); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">${data.satisfaction.satisfaction_category || data.satisfaction.satisfaction_level}</strong>
                    </p>
                </div>
            </div>
        `;
    }
    
    // Resolution Time
    if (data.resolution_time) {
        html += `
            <div class="result-section" style="animation-delay: 0.4s;">
                <h3>⏱️ Predicted Resolution Time</h3>
                <div style="text-align: center; padding: 3rem;">
                    <div style="font-size: 4rem; font-weight: 800; background: var(--primary-gradient); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; margin-bottom: 0.5rem; letter-spacing: -0.02em;">
                        ${data.resolution_time.formatted}
                    </div>
                    <p style="color: var(--text-secondary); font-size: 1.1rem; font-weight: 500;">Estimated Resolution Time</p>
                </div>
            </div>
        `;
    }
    
    // Risk Assessment
    if (data.risk_assessment) {
        const risk = data.risk_assessment.risk_level.toLowerCase();
        html += `
            <div class="result-section" style="animation-delay: 0.5s;">
                <h3>⚠️ Risk Assessment</h3>
                <p style="margin-bottom: 1rem; font-size: 1.1rem;">
                    Risk Level: <span class="risk-badge risk-${risk}">${data.risk_assessment.risk_level}</span>
                </p>
                <ul style="list-style: none; padding: 0;">
                    ${data.risk_assessment.factors.map((factor, idx) => 
                        `<li style="padding: 0.75rem 0; border-bottom: 1px solid #e2e8f0; animation: slideInLeft 0.3s ease-out ${idx * 0.1}s both;">
                            <span style="color: #667eea; margin-right: 0.5rem;">•</span> ${factor}
                        </li>`
                    ).join('')}
                </ul>
            </div>
        `;
    }
    
    resultsDiv.innerHTML = html;
    resultsDiv.classList.remove('hidden');
    
    // Animate results in
    setTimeout(() => {
        const sections = resultsDiv.querySelectorAll('.result-section');
        sections.forEach((section, idx) => {
            setTimeout(() => {
                section.style.opacity = '1';
                section.style.transform = 'translateX(0)';
            }, idx * 100);
        });
    }, 100);
}

function displayPredictionResults(data) {
    const resultsDiv = document.getElementById('predictionResults');
    let html = '<div style="margin-bottom: 2rem;"><h3 style="font-size: 2rem; background: var(--primary-gradient); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">✅ Predictions Generated!</h3></div>';
    
    // Satisfaction
    if (data.satisfaction) {
        const score = data.satisfaction.satisfaction_score;
        const percentage = (score / 5) * 100;
        html += `
            <div class="result-section">
                <h3>⭐ Predicted Satisfaction</h3>
                <div style="text-align: center; margin: 2rem 0;">
                    <div class="gauge" style="--percentage: ${percentage}%">
                        <div class="gauge-value">${score.toFixed(1)}</div>
                    </div>
                    <p style="margin-top: 1.5rem; font-size: 1.2rem; font-weight: 600;">
                        Category: <strong style="background: var(--primary-gradient); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">${data.satisfaction.satisfaction_category || data.satisfaction.satisfaction_level}</strong>
                    </p>
                </div>
            </div>
        `;
    }
    
    // Resolution Time
    if (data.resolution_time) {
        html += `
            <div class="result-section">
                <h3>⏱️ Predicted Resolution Time</h3>
                <div style="text-align: center; padding: 3rem;">
                    <div style="font-size: 4rem; font-weight: 800; background: var(--primary-gradient); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; margin-bottom: 0.5rem; letter-spacing: -0.02em;">
                        ${data.resolution_time.formatted}
                    </div>
                    <p style="color: var(--text-secondary); font-size: 1.1rem; font-weight: 500;">Estimated Time</p>
                </div>
            </div>
        `;
    }
    
    resultsDiv.innerHTML = html;
    resultsDiv.classList.remove('hidden');
}

// Premium Animations
function setupAnimations() {
    // Intersection Observer for scroll animations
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
    
    // Observe all cards and sections
    document.querySelectorAll('.card, .result-section').forEach(el => {
        el.style.opacity = '0';
        el.style.transform = 'translateY(30px)';
        el.style.transition = 'opacity 0.6s ease-out, transform 0.6s ease-out';
        observer.observe(el);
    });
}

// Premium Input Enhancements
function setupInputEnhancements() {
    // Add floating label effect
    const inputs = document.querySelectorAll('input, textarea, select');
    inputs.forEach(input => {
        input.addEventListener('focus', function() {
            this.parentElement.style.transform = 'scale(1.02)';
        });
        
        input.addEventListener('blur', function() {
            this.parentElement.style.transform = 'scale(1)';
        });
    });
    
    // Add character counter for textarea
    const textarea = document.getElementById('ticket_description');
    if (textarea) {
        const counter = document.createElement('div');
        counter.style.cssText = 'text-align: right; margin-top: 0.5rem; font-size: 0.85rem; color: var(--text-muted);';
        textarea.parentElement.appendChild(counter);
        
        textarea.addEventListener('input', function() {
            const length = this.value.length;
            counter.textContent = `${length} characters`;
            if (length > 500) {
                counter.style.color = 'var(--warning)';
            } else {
                counter.style.color = 'var(--text-muted)';
            }
        });
    }
}

// Setup forms
function setupForms() {
    setupAnalyzerForm();
    setupPredictionForm();
}
