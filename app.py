"""
Client Compass - Web Application
Single Flask app that serves HTML interface and handles ML predictions
"""
import os
import sys
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib
from pathlib import Path

# Add current directory to path
parent_dir = os.path.dirname(os.path.abspath(__file__))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from ml.preprocessing.feature_engineering import FeatureEngineer
from ml.models.satisfaction_model import SatisfactionPredictor
from ml.models.resolution_time_model import ResolutionTimePredictor
from ml.models.ticket_categorizer import TicketCategorizer
from ml.models.sentiment_analyzer import SentimentAnalyzer

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)

# Global ML models
ml_models = {
    'feature_engineer': None,
    'satisfaction_model': None,
    'resolution_model': None,
    'categorizer': None,
    'sentiment_analyzer': None
}

def load_models():
    """Load all ML models"""
    models_dir = Path('models')
    
    try:
        # Load feature engineer
        if (models_dir / 'feature_engineer.pkl').exists():
            ml_models['feature_engineer'] = joblib.load(models_dir / 'feature_engineer.pkl')
        
        # Load satisfaction model
        if (models_dir / 'satisfaction_model.pkl').exists():
            ml_models['satisfaction_model'] = SatisfactionPredictor()
            ml_models['satisfaction_model'].load(str(models_dir / 'satisfaction_model.pkl'))
        
        # Load resolution time model
        if (models_dir / 'resolution_time_model.pkl').exists():
            ml_models['resolution_model'] = ResolutionTimePredictor()
            ml_models['resolution_model'].load(str(models_dir / 'resolution_time_model.pkl'))
        
        # Load categorizer
        if (models_dir / 'ticket_categorizer.pkl').exists():
            ml_models['categorizer'] = TicketCategorizer()
            ml_models['categorizer'].load(str(models_dir / 'ticket_categorizer.pkl'))
        
        # Initialize sentiment analyzer
        ml_models['sentiment_analyzer'] = SentimentAnalyzer()
        
        return True
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

def prepare_ticket_data(data):
    """Prepare ticket data for prediction with robust defaults for missing values"""
    # Map API input to dataset column names with safe defaults
    ticket_data = {
        'ticket_priority': str(data.get('ticket_priority', 'Medium')).strip(),
        'ticket_type': str(data.get('ticket_type', 'Technical Issue')).strip(),
        'ticket_channel': str(data.get('ticket_channel', 'Email')).strip(),
        'first_response_time': float(data.get('first_response_time', data.get('first_response_time_hours', 4.0))),
        'time_to_resolution': float(data.get('time_to_resolution', data.get('resolution_time_hours', 12.0))),
        'response_efficiency': float(data.get('response_efficiency', 0.7)),
        'sentiment_score': float(data.get('sentiment_score', 0.0)),
        'product_category': str(data.get('product_category', 'Software')).strip(),
        'customer_location': str(data.get('customer_location', 'New York')).strip(),
        'customer_gender': str(data.get('customer_gender', 'Other')).strip()
    }
    
    # Validate and normalize priority
    valid_priorities = ['Low', 'Medium', 'High', 'Critical']
    if ticket_data['ticket_priority'] not in valid_priorities:
        ticket_data['ticket_priority'] = 'Medium'
    
    # Add priority encoding
    priority_map = {'Low': 1, 'Medium': 2, 'High': 3, 'Critical': 4}
    ticket_data['ticket_priority_encoded'] = priority_map.get(ticket_data['ticket_priority'], 2)
    
    # Ensure numeric values are valid
    if not np.isfinite(ticket_data['first_response_time']) or ticket_data['first_response_time'] < 0:
        ticket_data['first_response_time'] = 4.0
    if not np.isfinite(ticket_data['time_to_resolution']) or ticket_data['time_to_resolution'] < 0:
        ticket_data['time_to_resolution'] = 12.0
    if not np.isfinite(ticket_data['response_efficiency']) or ticket_data['response_efficiency'] < 0 or ticket_data['response_efficiency'] > 1:
        ticket_data['response_efficiency'] = 0.7
    if not np.isfinite(ticket_data['sentiment_score']) or ticket_data['sentiment_score'] < -1 or ticket_data['sentiment_score'] > 1:
        ticket_data['sentiment_score'] = 0.0
    
    return pd.DataFrame([ticket_data])

@app.route('/')
def index():
    """Serve main HTML page"""
    return render_template('index.html')

@app.route('/api/predict/full', methods=['POST'])
def predict_full():
    """Full prediction pipeline"""
    try:
        data = request.json
        
        results = {}
        
        # 1. Analyze sentiment
        description = data.get('ticket_description', '')
        if ml_models['sentiment_analyzer']:
            sentiment_result = ml_models['sentiment_analyzer'].analyze(description)
            results['sentiment'] = sentiment_result
            data['sentiment_score'] = sentiment_result['sentiment_score']
        
        # 2. Categorize ticket
        if ml_models['categorizer'] and ml_models['categorizer'].is_trained:
            categorization = ml_models['categorizer'].categorize(
                description,
                data.get('ticket_subject', '')
            )
            results['categorization'] = categorization
            data['ticket_type'] = categorization['ticket_type']
            data['ticket_priority'] = categorization['priority']
        
        # 3. Prepare data for predictions
        ticket_df = prepare_ticket_data(data)
        
        # 4. Transform features with error handling
        if ml_models['feature_engineer']:
            try:
                X = ml_models['feature_engineer'].transform(ticket_df)
                
                # Ensure feature order matches training
                if hasattr(ml_models['satisfaction_model'], 'feature_columns') and ml_models['satisfaction_model'].is_trained:
                    # Reorder columns to match training
                    model_features = ml_models['satisfaction_model'].feature_columns
                    missing_features = set(model_features) - set(X.columns)
                    # Add missing features with defaults
                    for feat in missing_features:
                        X[feat] = 0.0
                    # Reorder to match training
                    X = X[model_features]
                
                # 5. Predict satisfaction
                if ml_models['satisfaction_model'] and ml_models['satisfaction_model'].is_trained:
                    try:
                        satisfaction_result = ml_models['satisfaction_model'].predict_satisfaction(X)
                        results['satisfaction'] = satisfaction_result
                    except Exception as e:
                        print(f"Error in satisfaction prediction: {e}")
                        results['satisfaction'] = {
                            'satisfaction_score': 3.0,
                            'satisfaction_level': 'Medium',
                            'satisfaction_category': 'Medium',
                            'note': 'Prediction may be less accurate due to missing data'
                        }
                
                # 6. Predict resolution time
                if ml_models['resolution_model'] and ml_models['resolution_model'].is_trained:
                    try:
                        # Ensure feature order matches
                        if hasattr(ml_models['resolution_model'], 'feature_columns'):
                            model_features = ml_models['resolution_model'].feature_columns
                            missing_features = set(model_features) - set(X.columns)
                            for feat in missing_features:
                                X[feat] = 0.0
                            X = X[model_features]
                        
                        resolution_result = ml_models['resolution_model'].predict_resolution_time(X)
                        results['resolution_time'] = resolution_result
                    except Exception as e:
                        print(f"Error in resolution time prediction: {e}")
                        results['resolution_time'] = {
                            'hours': 12.0,
                            'formatted': '12h',
                            'note': 'Prediction may be less accurate due to missing data'
                        }
            except Exception as e:
                print(f"Error in feature transformation: {e}")
                # Return default predictions if transformation fails
                results['satisfaction'] = {
                    'satisfaction_score': 3.0,
                    'satisfaction_level': 'Medium',
                    'satisfaction_category': 'Medium'
                }
                results['resolution_time'] = {
                    'hours': 12.0,
                    'formatted': '12h'
                }
        
        # 7. Risk assessment
        risk_level = 'Low'
        if sentiment_result and sentiment_result['emotion'] in ['Angry', 'Frustrated']:
            risk_level = 'High'
        elif sentiment_result and sentiment_result['sentiment'] == 'Negative':
            risk_level = 'Medium'
        
        results['risk_assessment'] = {
            'risk_level': risk_level,
            'factors': [
                f"Emotion: {sentiment_result.get('emotion', 'Unknown')}",
                f"Sentiment: {sentiment_result.get('sentiment', 'Unknown')}"
            ]
        }
        
        return jsonify(results)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Health check"""
    models_loaded = all(v is not None for k, v in ml_models.items() if k != 'sentiment_analyzer')
    return jsonify({
        'status': 'healthy',
        'models_loaded': models_loaded
    })

if __name__ == '__main__':
    print("=" * 60)
    print("🧭 Client Compass - Starting Web Application")
    print("=" * 60)
    
    # Load models
    print("\n📦 Loading ML models...")
    if load_models():
        print("✅ Models loaded successfully")
    else:
        print("⚠️  Some models failed to load. Train models first: python scripts/train_models.py")
    
    print("\n🚀 Starting web server...")
    print("📱 Open your browser to: http://localhost:5000")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=5000, debug=True)

