"""
ML Service - Business logic for ML predictions
"""
import pandas as pd
import numpy as np
import sys
import os
import joblib

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from ml.preprocessing.feature_engineering import FeatureEngineer
from ml.models.satisfaction_model import SatisfactionPredictor
from ml.models.resolution_time_model import ResolutionTimePredictor
from ml.models.ticket_categorizer import TicketCategorizer
from ml.models.sentiment_analyzer import SentimentAnalyzer

class MLService:
    """Service layer for ML model predictions"""
    
    def __init__(self):
        self.feature_engineer = None
        self.satisfaction_model = None
        self.resolution_model = None
        self.categorizer = None
        self.sentiment_analyzer = None
        self._load_models()
    
    def _load_models(self):
        """Load all trained models"""
        models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'models')
        
        try:
            # Load feature engineer
            feature_engineer_path = os.path.join(models_dir, 'feature_engineer.pkl')
            if os.path.exists(feature_engineer_path):
                self.feature_engineer = joblib.load(feature_engineer_path)
            else:
                self.feature_engineer = FeatureEngineer()
            
            # Load satisfaction model
            satisfaction_path = os.path.join(models_dir, 'satisfaction_model.pkl')
            if os.path.exists(satisfaction_path):
                self.satisfaction_model = SatisfactionPredictor()
                self.satisfaction_model.load(satisfaction_path)
            
            # Load resolution time model
            resolution_path = os.path.join(models_dir, 'resolution_time_model.pkl')
            if os.path.exists(resolution_path):
                self.resolution_model = ResolutionTimePredictor()
                self.resolution_model.load(resolution_path)
            
            # Load categorizer
            categorizer_path = os.path.join(models_dir, 'ticket_categorizer.pkl')
            if os.path.exists(categorizer_path):
                self.categorizer = TicketCategorizer()
                self.categorizer.load(categorizer_path)
            
            # Initialize sentiment analyzer
            self.sentiment_analyzer = SentimentAnalyzer()
            
        except Exception as e:
            print(f"⚠️ Warning: Could not load some models: {e}")
            print("💡 Run 'python scripts/train_models.py' to train models")
    
    def _create_ticket_dataframe(self, data: dict) -> pd.DataFrame:
        """Convert request data to DataFrame"""
        # Set defaults
        defaults = {
            'ticket_priority_encoded': {'Low': 1, 'Medium': 2, 'High': 3, 'Critical': 4}.get(
                data.get('ticket_priority', 'Medium'), 2
            ),
            # Support both old and new column names
            'first_response_time': data.get('first_response_time', data.get('first_response_time_hours', 4.0)),
            'time_to_resolution': data.get('time_to_resolution', data.get('resolution_time_hours', 12.0)),
            # Also keep old names for backward compatibility
            'first_response_time_hours': data.get('first_response_time', data.get('first_response_time_hours', 4.0)),
            'resolution_time_hours': data.get('time_to_resolution', data.get('resolution_time_hours', 12.0)),
            'response_efficiency': data.get('response_efficiency', 0.7),
            'sentiment_score': data.get('sentiment_score', 0.0),
            'ticket_type': data.get('ticket_type', 'Technical Issue'),
            'ticket_channel': data.get('ticket_channel', 'Email'),
            'product_category': data.get('product_category', 'Software'),
            'customer_location': data.get('customer_location', 'New York'),
            'customer_gender': data.get('customer_gender', 'Other')
        }
        
        # Update with provided values
        defaults.update(data)
        
        return pd.DataFrame([defaults])
    
    def predict_satisfaction(self, data: dict):
        """Predict customer satisfaction"""
        if not self.satisfaction_model or not self.satisfaction_model.is_trained:
            raise ValueError("Satisfaction model not loaded. Please train models first.")
        
        # Create DataFrame
        df = self._create_ticket_dataframe(data)
        
        # Transform features
        X = self.feature_engineer.transform(df)
        
        # Predict
        result = self.satisfaction_model.predict_satisfaction(X)
        return result
    
    def predict_resolution_time(self, data: dict):
        """Predict resolution time"""
        if not self.resolution_model or not self.resolution_model.is_trained:
            raise ValueError("Resolution time model not loaded. Please train models first.")
        
        # Create DataFrame
        df = self._create_ticket_dataframe(data)
        
        # Transform features
        X = self.feature_engineer.transform(df)
        
        # Predict
        result = self.resolution_model.predict_resolution_time(X)
        return result
    
    def categorize_ticket(self, description: str, subject: str = ""):
        """Categorize ticket"""
        if not self.categorizer or not self.categorizer.is_trained:
            raise ValueError("Categorizer not loaded. Please train models first.")
        
        result = self.categorizer.categorize(description, subject)
        return result
    
    def analyze_sentiment(self, text: str):
        """Analyze sentiment"""
        result = self.sentiment_analyzer.analyze(text)
        return result
    
    def full_prediction_pipeline(self, data: dict):
        """Complete prediction pipeline"""
        results = {}
        
        # 1. Analyze sentiment
        description = data.get('ticket_description', '')
        sentiment_result = self.analyze_sentiment(description)
        results['sentiment'] = sentiment_result
        
        # Update data with sentiment score
        data['sentiment_score'] = sentiment_result['sentiment_score']
        
        # 2. Categorize ticket
        if self.categorizer and self.categorizer.is_trained:
            categorization = self.categorize_ticket(
                description,
                data.get('ticket_subject', '')
            )
            results['categorization'] = categorization
            
            # Update data with categorized values
            data['ticket_type'] = categorization['ticket_type']
            data['ticket_priority'] = categorization['priority']
        
        # 3. Predict resolution time
        if self.resolution_model and self.resolution_model.is_trained:
            resolution_result = self.predict_resolution_time(data)
            results['resolution_time'] = resolution_result
        
        # 4. Predict satisfaction
        if self.satisfaction_model and self.satisfaction_model.is_trained:
            satisfaction_result = self.predict_satisfaction(data)
            results['satisfaction'] = satisfaction_result
        
        # 5. Risk assessment
        risk_level = 'Low'
        if sentiment_result['emotion'] in ['Angry', 'Frustrated']:
            risk_level = 'High'
        elif sentiment_result['sentiment'] == 'Negative':
            risk_level = 'Medium'
        
        results['risk_assessment'] = {
            'risk_level': risk_level,
            'factors': [
                f"Emotion: {sentiment_result['emotion']}",
                f"Sentiment: {sentiment_result['sentiment']}"
            ]
        }
        
        return results

