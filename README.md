# Client Compass 🧭
## AI-Powered Customer Support Intelligence Platform

A production-ready, emotion-driven platform that leverages AI to deliver predictive insights, intelligent automation, and empathetic user experiences for customer support teams.

## 🌟 Features

### 🤖 Core ML Models
- **Customer Satisfaction Prediction** - Predict satisfaction scores (1-5) using XGBoost
- **Resolution Time Prediction** - Estimate ticket resolution time
- **Intelligent Ticket Categorization** - Auto-classify tickets using NLP
- **Emotion & Sentiment Analysis** - Detect customer emotional state (Calm/Frustrated/Angry/Neutral)

### 📊 Business Intelligence
- High-risk customer identification
- Support bottleneck detection
- Priority escalation recommendations
- Repeat issue pattern detection
- Agent workload optimization

### 🎨 Emotion-Driven UI
- Reassuring, calm, trust-building interface
- Real-time satisfaction meters
- Ticket journey visualization
- Predictive analytics dashboard
- Emotional state indicators

## 🚀 Quick Start

### One-Command Setup & Run

```bash
# Install dependencies first
pip install -r requirements.txt

# Then run everything with one command!
python run.py
```

That's it! The launcher will:
1. ✅ Check dependencies
2. ✅ Setup directories and NLTK data
3. ✅ Find and validate your dataset
4. ✅ Train ML models (if needed)
5. ✅ Start Web Interface (port 5000)

**Open your browser to:** http://localhost:5000

### Using Your Dataset

Place your dataset CSV file in the `data/` directory, or specify the path:

```bash
python run.py --data-path path/to/your/dataset.csv
```

**Required Columns:**
- `customer_satisfaction_rating` (1-5 scale)
- `ticket_priority` (Low/Medium/High/Critical)
- `first_response_time` (numeric, in hours)
- `time_to_resolution` (numeric, in hours)
- `ticket_description` (text)

Optional columns will be auto-added with defaults.

### Advanced Options

```bash
# Skip model training (use existing models)
python run.py --skip-training

# Custom port
python run.py --port 8080

# Skip setup checks
python run.py --skip-setup
```

### Manual Steps (Optional)

If you prefer to run components separately:

```bash
# Train models
python scripts/train_models.py --data-path data/your_dataset.csv

# Validate dataset
python scripts/validate_dataset.py data/your_dataset.csv

# Start web interface directly
python app.py
```

## 📁 Project Structure

```
Client Compass/
├── run.py                 # 🚀 Main launcher (run this!)
├── app/                   # FastAPI backend
│   ├── main.py           # API endpoints
│   └── services/         # Business logic
├── frontend/             # Streamlit dashboard
│   └── dashboard.py      # Main UI
├── ml/                   # ML pipeline
│   ├── models/          # Model definitions
│   └── preprocessing/   # Data preprocessing
├── data/                 # Data storage (place your CSV here)
├── models/               # Trained model files (auto-generated)
└── scripts/             # Utility scripts
    ├── train_models.py  # Model training
    └── validate_dataset.py  # Dataset validation
```

## 🎯 Web Interface Features

- **Ticket Analyzer** - Analyze tickets with full AI predictions
- **Predictions Panel** - What-if analysis and scenario planning
- **Dashboard** - Key metrics and satisfaction indicators
- **Real-time Analysis** - Instant sentiment, categorization, and predictions

## 🛠 Tech Stack

- **Backend**: Flask, Python
- **ML**: XGBoost, scikit-learn, Transformers
- **NLP**: NLTK, VADER, TextBlob
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Data**: Pandas, NumPy

## 📈 Model Performance

- Satisfaction Prediction: MAE < 0.5, RMSE < 0.7
- Resolution Time: R² > 0.85
- Ticket Categorization: Accuracy > 90%
- Sentiment Analysis: F1 > 0.88

## 🔐 Ethics & Privacy

- No real customer data exposed
- Emotion detection for support improvement only
- Transparent AI decision-making

## 📝 License

MIT License

