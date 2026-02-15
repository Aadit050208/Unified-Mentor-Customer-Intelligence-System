"""
Customer Satisfaction Prediction Model
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, f1_score, classification_report
import xgboost as xgb
import joblib
import os

class SatisfactionPredictor:
    """Predict customer satisfaction (Regression + Classification)"""
    
    def __init__(self):
        self.regression_model = None
        self.classification_model = None
        self.feature_columns = None
        self.is_trained = False
    
    def prepare_targets(self, y_regression):
        """Convert regression target to classification"""
        # Regression: 1-5 scale
        # Classification: Low (1-2) -> 0, Medium (3) -> 1, High (4-5) -> 2
        # XGBoost requires numeric labels, so we encode them
        y_classification = []
        for score in y_regression:
            if score <= 2:
                y_classification.append(0)  # Low
            elif score == 3:
                y_classification.append(1)  # Medium
            else:
                y_classification.append(2)  # High
        return np.array(y_classification)
    
    def _decode_classification(self, y_encoded):
        """Decode numeric labels back to string labels"""
        label_map = {0: 'Low', 1: 'Medium', 2: 'High'}
        if isinstance(y_encoded, (list, np.ndarray)):
            return [label_map.get(int(val), 'Medium') for val in y_encoded]
        return label_map.get(int(y_encoded), 'Medium')
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """Train both regression and classification models"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Prepare classification targets
        y_train_clf = self.prepare_targets(y_train)
        y_test_clf = self.prepare_targets(y_test)
        
        # Train XGBoost Regression (Primary)
        print("Training XGBoost Regression Model...")
        self.regression_model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            eval_metric='rmse'
        )
        self.regression_model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        
        # Train XGBoost Classification
        print("Training XGBoost Classification Model...")
        self.classification_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            eval_metric='mlogloss'
        )
        self.classification_model.fit(
            X_train, y_train_clf,
            eval_set=[(X_test, y_test_clf)],
            verbose=False
        )
        
        # Store feature columns
        self.feature_columns = X.columns.tolist()
        
        # Evaluate
        print("\n=== Regression Model Performance ===")
        y_pred_reg = self.regression_model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred_reg)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred_reg))
        print(f"MAE: {mae:.3f}")
        print(f"RMSE: {rmse:.3f}")
        
        print("\n=== Classification Model Performance ===")
        y_pred_clf = self.classification_model.predict(X_test)
        accuracy = accuracy_score(y_test_clf, y_pred_clf)
        f1 = f1_score(y_test_clf, y_pred_clf, average='weighted')
        print(f"Accuracy: {accuracy:.3f}")
        print(f"F1 Score: {f1:.3f}")
        print("\nClassification Report:")
        # Decode labels for display
        y_test_clf_decoded = self._decode_classification(y_test_clf)
        y_pred_clf_decoded = self._decode_classification(y_pred_clf)
        print(classification_report(y_test_clf_decoded, y_pred_clf_decoded))
        
        self.is_trained = True
        return {
            'regression': {'mae': mae, 'rmse': rmse},
            'classification': {'accuracy': accuracy, 'f1': f1}
        }
    
    def predict_satisfaction(self, X, return_classification=True):
        """Predict satisfaction score and category"""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Ensure feature order matches training
        X = X[self.feature_columns]
        
        # Regression prediction
        satisfaction_score = self.regression_model.predict(X)[0]
        satisfaction_score = max(1.0, min(5.0, satisfaction_score))  # Clip to 1-5
        
        result = {
            'satisfaction_score': round(satisfaction_score, 2),
            'satisfaction_level': self._score_to_level(satisfaction_score)
        }
        
        # Classification prediction
        if return_classification:
            satisfaction_category_encoded = self.classification_model.predict(X)[0]
            satisfaction_category = self._decode_classification(satisfaction_category_encoded)
            result['satisfaction_category'] = satisfaction_category
        
        return result
    
    def _score_to_level(self, score):
        """Convert score to level"""
        if score <= 2:
            return 'Low'
        elif score <= 3.5:
            return 'Medium'
        else:
            return 'High'
    
    def save(self, filepath):
        """Save model to disk"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        model_data = {
            'regression_model': self.regression_model,
            'classification_model': self.classification_model,
            'feature_columns': self.feature_columns
        }
        joblib.dump(model_data, filepath)
        print(f"✅ Model saved to {filepath}")
    
    def load(self, filepath):
        """Load model from disk"""
        model_data = joblib.load(filepath)
        self.regression_model = model_data['regression_model']
        self.classification_model = model_data['classification_model']
        self.feature_columns = model_data['feature_columns']
        self.is_trained = True
        print(f"✅ Model loaded from {filepath}")

