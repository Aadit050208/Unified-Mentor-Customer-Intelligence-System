"""
Ticket Resolution Time Prediction Model
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
import joblib
import os

class ResolutionTimePredictor:
    """Predict ticket resolution time"""
    
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.is_trained = False
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """Train resolution time prediction model"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Train XGBoost Regressor (Primary)
        print("Training Resolution Time Prediction Model...")
        self.model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            eval_metric='rmse'
        )
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        
        # Store feature columns
        self.feature_columns = X.columns.tolist()
        
        # Evaluate
        print("\n=== Resolution Time Model Performance ===")
        y_pred = self.model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        print(f"RMSE: {rmse:.3f} hours")
        print(f"R² Score: {r2:.3f}")
        
        self.is_trained = True
        return {'rmse': rmse, 'r2': r2}
    
    def predict_resolution_time(self, X):
        """Predict resolution time in hours"""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Ensure feature order matches training
        X = X[self.feature_columns]
        
        # Predict
        hours = self.model.predict(X)[0]
        hours = max(0.5, hours)  # Minimum 0.5 hours
        
        # Convert to human-readable format
        if hours < 24:
            return {
                'hours': round(hours, 2),
                'formatted': f"{int(hours)}h {int((hours % 1) * 60)}m" if hours >= 1 else f"{int(hours * 60)}m"
            }
        else:
            days = hours / 24
            return {
                'hours': round(hours, 2),
                'formatted': f"{int(days)}d {int((days % 1) * 24)}h"
            }
    
    def save(self, filepath):
        """Save model to disk"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        model_data = {
            'model': self.model,
            'feature_columns': self.feature_columns
        }
        joblib.dump(model_data, filepath)
        print(f"✅ Model saved to {filepath}")
    
    def load(self, filepath):
        """Load model from disk"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.feature_columns = model_data['feature_columns']
        self.is_trained = True
        print(f"✅ Model loaded from {filepath}")


