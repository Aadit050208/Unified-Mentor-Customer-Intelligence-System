"""
Feature engineering and preprocessing utilities
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import re

class FeatureEngineer:
    """Feature engineering pipeline for customer support tickets"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.is_fitted = False
    
    def extract_time_features(self, df):
        """Extract time-based features"""
        df = df.copy()
        
        # Response time categories (using actual column name: first_response_time)
        response_col = 'first_response_time' if 'first_response_time' in df.columns else 'first_response_time_hours'
        if response_col in df.columns:
            df['response_time_category'] = pd.cut(
                df[response_col],
                bins=[0, 2, 6, 12, 24, float('inf')],
                labels=['Very Fast', 'Fast', 'Moderate', 'Slow', 'Very Slow']
            )
        
        # Resolution time categories (using actual column name: time_to_resolution)
        resolution_col = 'time_to_resolution' if 'time_to_resolution' in df.columns else 'resolution_time_hours'
        if resolution_col in df.columns:
            df['resolution_time_category'] = pd.cut(
                df[resolution_col],
                bins=[0, 4, 12, 24, 48, float('inf')],
                labels=['Very Fast', 'Fast', 'Moderate', 'Slow', 'Very Slow']
            )
        
        # Efficiency score
        if response_col in df.columns and resolution_col in df.columns:
            df['efficiency_score'] = (
                (1 / (1 + df[response_col])) * 0.4 +
                (1 / (1 + df[resolution_col])) * 0.6
            )
        
        return df
    
    def encode_categorical(self, df, columns=None, fit=False):
        """Encode categorical variables with robust handling of unseen categories"""
        df = df.copy()
        
        if columns is None:
            columns = [
                'ticket_type', 'ticket_channel', 'product_category',
                'customer_location', 'customer_gender'
            ]
        
        for col in columns:
            if col in df.columns:
                if fit:
                    if col not in self.label_encoders:
                        self.label_encoders[col] = LabelEncoder()
                    # Ensure 'Unknown' is in the encoder for unseen categories
                    unique_values = df[col].astype(str).unique().tolist()
                    if 'Unknown' not in unique_values:
                        unique_values.append('Unknown')
                    # Fit with all values including Unknown
                    self.label_encoders[col].fit(unique_values)
                    df[col + '_encoded'] = self.label_encoders[col].transform(df[col].astype(str))
                else:
                    if col in self.label_encoders:
                        # Handle unseen categories - map to 'Unknown'
                        known_categories = set(self.label_encoders[col].classes_)
                        df[col] = df[col].astype(str)
                        # Replace unseen categories with 'Unknown'
                        mask = ~df[col].isin(known_categories)
                        if mask.any():
                            df.loc[mask, col] = 'Unknown'
                        # If 'Unknown' is not in encoder, use the most common category
                        if 'Unknown' not in known_categories and mask.any():
                            # Use first category as fallback
                            fallback = self.label_encoders[col].classes_[0]
                            df.loc[mask, col] = fallback
                        df[col + '_encoded'] = self.label_encoders[col].transform(df[col])
            else:
                # Column missing - create with default value
                if not fit:
                    # Use most common category from training or default
                    default_value = 'Unknown'
                    if col in self.label_encoders and len(self.label_encoders[col].classes_) > 0:
                        default_value = self.label_encoders[col].classes_[0]
                    df[col] = default_value
                    if col in self.label_encoders:
                        df[col + '_encoded'] = self.label_encoders[col].transform([default_value])[0]
        
        return df
    
    def create_interaction_features(self, df):
        """Create interaction features"""
        df = df.copy()
        
        # Priority x Response Time
        response_col = 'first_response_time' if 'first_response_time' in df.columns else 'first_response_time_hours'
        if 'ticket_priority_encoded' in df.columns and response_col in df.columns:
            df['priority_response_interaction'] = (
                df['ticket_priority_encoded'] * df[response_col]
            )
        
        # Channel x Type
        if 'ticket_channel_encoded' in df.columns and 'ticket_type_encoded' in df.columns:
            df['channel_type_interaction'] = (
                df['ticket_channel_encoded'] * df['ticket_type_encoded']
            )
        
        # Efficiency x Priority
        df['efficiency_priority'] = (
            df['response_efficiency'] * df['ticket_priority_encoded']
        )
        
        return df
    
    def prepare_features(self, df, fit=False):
        """Complete feature engineering pipeline with robust handling of missing features"""
        df = df.copy()
        
        # Extract time features
        df = self.extract_time_features(df)
        
        # Encode categorical
        df = self.encode_categorical(df, fit=fit)
        
        # Create interactions
        df = self.create_interaction_features(df)
        
        # Define expected features with defaults
        feature_defaults = {
            'ticket_priority_encoded': 2,  # Medium
            'response_efficiency': 0.7,
            'sentiment_score': 0.0,
            'efficiency_score': 0.5,
            'priority_response_interaction': 8.0,
            'efficiency_priority': 1.4
        }
        
        # Add time columns with defaults
        response_col = 'first_response_time' if 'first_response_time' in df.columns else 'first_response_time_hours'
        resolution_col = 'time_to_resolution' if 'time_to_resolution' in df.columns else 'resolution_time_hours'
        
        if response_col in df.columns:
            feature_defaults[response_col] = df[response_col].iloc[0] if len(df) > 0 else 4.0
        else:
            feature_defaults['first_response_time'] = 4.0
            
        if resolution_col in df.columns:
            feature_defaults[resolution_col] = df[resolution_col].iloc[0] if len(df) > 0 else 12.0
        else:
            feature_defaults['time_to_resolution'] = 12.0
        
        # Add encoded categoricals with defaults
        categorical_defaults = {
            'ticket_type_encoded': 0,
            'ticket_channel_encoded': 0,
            'product_category_encoded': 0,
            'customer_location_encoded': 0
        }
        feature_defaults.update(categorical_defaults)
        
        # Fill missing features with defaults
        for feature, default_value in feature_defaults.items():
            if feature not in df.columns:
                df[feature] = default_value
        
        # Select final features - use the order from training if available
        if hasattr(self, 'feature_columns') and self.feature_columns:
            # Use the same feature order as training
            feature_columns = [f for f in self.feature_columns if f in df.columns]
            # Add any missing features from defaults
            for f in self.feature_columns:
                if f not in feature_columns and f in feature_defaults:
                    feature_columns.append(f)
        else:
            # Build feature list
            feature_columns = list(feature_defaults.keys())
        
        # Ensure all expected features are present
        for feature in feature_columns:
            if feature not in df.columns:
                df[feature] = feature_defaults.get(feature, 0.0)
        
        # Select only the features we need
        available_features = [f for f in feature_columns if f in df.columns]
        
        return df[available_features], available_features
    
    def fit_transform(self, df):
        """Fit and transform training data"""
        X, feature_cols = self.prepare_features(df, fit=True)
        # Store feature columns for consistent ordering in transform
        self.feature_columns = feature_cols
        X_scaled = self.scaler.fit_transform(X)
        self.is_fitted = True
        return pd.DataFrame(X_scaled, columns=feature_cols, index=X.index)
    
    def transform(self, df):
        """Transform new data"""
        if not self.is_fitted:
            raise ValueError("FeatureEngineer must be fitted before transform")
        X, feature_cols = self.prepare_features(df, fit=False)
        X_scaled = self.scaler.transform(X)
        return pd.DataFrame(X_scaled, columns=feature_cols, index=X.index)

