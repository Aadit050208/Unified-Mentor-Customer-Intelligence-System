"""
Intelligent Ticket Categorization using NLP
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
import re

class TicketCategorizer:
    """Auto-classify tickets using NLP"""
    
    def __init__(self):
        self.type_classifier = None
        self.priority_classifier = None
        self.vectorizer = None
        self.is_trained = False
    
    def preprocess_text(self, text):
        """Basic text preprocessing"""
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        return text
    
    def train(self, df, test_size=0.2, random_state=42):
        """Train ticket categorization models"""
        # Prepare text features
        df = df.copy()
        
        # Combine ticket description and subject (if available)
        description = df['ticket_description'].fillna('')
        if 'ticket_subject' in df.columns:
            subject = df['ticket_subject'].fillna('')
        else:
            subject = pd.Series([''] * len(df))
        df['combined_text'] = (description + ' ' + subject).str.strip()
        df['combined_text'] = df['combined_text'].apply(self.preprocess_text)
        
        # Split data
        X_train, X_test, y_type_train, y_type_test, y_priority_train, y_priority_test = train_test_split(
            df['combined_text'],
            df['ticket_type'],
            df['ticket_priority'],
            test_size=test_size,
            random_state=random_state
        )
        
        # Vectorize text
        print("Vectorizing text features...")
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        # Train Ticket Type Classifier
        print("Training Ticket Type Classifier...")
        self.type_classifier = LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            multi_class='multinomial'
        )
        self.type_classifier.fit(X_train_vec, y_type_train)
        
        # Train Priority Classifier
        print("Training Priority Classifier...")
        self.priority_classifier = LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            multi_class='multinomial'
        )
        self.priority_classifier.fit(X_train_vec, y_priority_train)
        
        # Evaluate
        print("\n=== Ticket Type Classification Performance ===")
        y_type_pred = self.type_classifier.predict(X_test_vec)
        type_accuracy = accuracy_score(y_type_test, y_type_pred)
        print(f"Accuracy: {type_accuracy:.3f}")
        print("\nClassification Report:")
        print(classification_report(y_type_test, y_type_pred))
        
        print("\n=== Priority Classification Performance ===")
        y_priority_pred = self.priority_classifier.predict(X_test_vec)
        priority_accuracy = accuracy_score(y_priority_test, y_priority_pred)
        print(f"Accuracy: {priority_accuracy:.3f}")
        print("\nClassification Report:")
        print(classification_report(y_priority_test, y_priority_pred))
        
        self.is_trained = True
        return {
            'type_accuracy': type_accuracy,
            'priority_accuracy': priority_accuracy
        }
    
    def categorize(self, description, subject=""):
        """Categorize a ticket with robust error handling"""
        if not self.is_trained:
            # Return defaults if not trained
            return {
                'ticket_type': 'Technical Issue',
                'priority': 'Medium',
                'urgency': 'Normal',
                'type_confidence': 0.5,
                'priority_confidence': 0.5,
                'note': 'Model not trained, using defaults'
            }
        
        try:
            # Preprocess
            combined_text = self.preprocess_text(f"{subject} {description}")
            
            # Handle empty text
            if not combined_text or len(combined_text.strip()) == 0:
                return {
                    'ticket_type': 'Technical Issue',
                    'priority': 'Medium',
                    'urgency': 'Normal',
                    'type_confidence': 0.3,
                    'priority_confidence': 0.3,
                    'note': 'Insufficient text for categorization'
                }
            
            # Vectorize
            text_vec = self.vectorizer.transform([combined_text])
            
            # Predict
            ticket_type = self.type_classifier.predict(text_vec)[0]
            priority = self.priority_classifier.predict(text_vec)[0]
            
            # Get confidence scores
            type_probs = self.type_classifier.predict_proba(text_vec)[0]
            priority_probs = self.priority_classifier.predict_proba(text_vec)[0]
            
            type_confidence = float(np.max(type_probs))
            priority_confidence = float(np.max(priority_probs))
            
            # Determine urgency
            urgency = 'High' if priority in ['High', 'Critical'] else 'Normal'
            
            return {
                'ticket_type': ticket_type,
                'priority': priority,
                'urgency': urgency,
                'type_confidence': round(type_confidence, 3),
                'priority_confidence': round(priority_confidence, 3)
            }
        except Exception as e:
            print(f"Error in categorization: {e}")
            # Return safe defaults on error
            return {
                'ticket_type': 'Technical Issue',
                'priority': 'Medium',
                'urgency': 'Normal',
                'type_confidence': 0.3,
                'priority_confidence': 0.3,
                'note': f'Categorization error: {str(e)}'
            }
    
    def save(self, filepath):
        """Save model to disk"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        model_data = {
            'type_classifier': self.type_classifier,
            'priority_classifier': self.priority_classifier,
            'vectorizer': self.vectorizer
        }
        joblib.dump(model_data, filepath)
        print(f"✅ Model saved to {filepath}")
    
    def load(self, filepath):
        """Load model from disk"""
        model_data = joblib.load(filepath)
        self.type_classifier = model_data['type_classifier']
        self.priority_classifier = model_data['priority_classifier']
        self.vectorizer = model_data['vectorizer']
        self.is_trained = True
        print(f"✅ Model loaded from {filepath}")

