"""
Customer Emotion & Sentiment Analyzer
"""
import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import joblib
import os

class SentimentAnalyzer:
    """Analyze customer sentiment and emotion"""
    
    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()
        self.is_trained = True  # VADER doesn't need training
    
    def analyze(self, text):
        """Analyze sentiment and emotion from text"""
        if pd.isna(text) or not text:
            return {
                'sentiment': 'Neutral',
                'emotion': 'Neutral',
                'sentiment_score': 0.0,
                'confidence': 0.5
            }
        
        # VADER Sentiment
        vader_scores = self.vader.polarity_scores(str(text))
        compound = vader_scores['compound']
        
        # TextBlob for additional validation
        blob = TextBlob(str(text))
        polarity = blob.sentiment.polarity
        
        # Combined sentiment score
        sentiment_score = (compound + polarity) / 2
        
        # Determine sentiment category
        if sentiment_score >= 0.1:
            sentiment = 'Positive'
        elif sentiment_score <= -0.1:
            sentiment = 'Negative'
        else:
            sentiment = 'Neutral'
        
        # Determine emotion
        if sentiment_score <= -0.5:
            emotion = 'Angry'
        elif sentiment_score <= -0.1:
            emotion = 'Frustrated'
        elif sentiment_score >= 0.3:
            emotion = 'Calm'
        else:
            emotion = 'Neutral'
        
        # Confidence based on absolute score
        confidence = min(abs(sentiment_score) * 2, 1.0)
        
        return {
            'sentiment': sentiment,
            'emotion': emotion,
            'sentiment_score': round(sentiment_score, 3),
            'confidence': round(confidence, 3),
            'vader_compound': round(compound, 3),
            'textblob_polarity': round(polarity, 3)
        }
    
    def analyze_batch(self, texts):
        """Analyze sentiment for multiple texts"""
        results = []
        for text in texts:
            results.append(self.analyze(text))
        return results
    
    def save(self, filepath):
        """Save analyzer (for consistency, though VADER doesn't need saving)"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        # VADER is rule-based, no model to save
        print(f"✅ Sentiment analyzer ready (VADER is rule-based)")


