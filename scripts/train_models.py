"""
Train all ML models
"""
import pandas as pd
import sys
import os

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from ml.preprocessing.feature_engineering import FeatureEngineer
from ml.models.satisfaction_model import SatisfactionPredictor
from ml.models.resolution_time_model import ResolutionTimePredictor
from ml.models.ticket_categorizer import TicketCategorizer
from ml.models.sentiment_analyzer import SentimentAnalyzer
import argparse

def prepare_dataframe(df):
    """Prepare dataframe by adding missing columns with defaults"""
    df = df.copy()
    
    # Add missing recommended columns with defaults
    if 'ticket_type' not in df.columns:
        df['ticket_type'] = 'Technical Issue'
        print("  ⚠️  Added ticket_type (default: 'Technical Issue')")
    
    if 'ticket_channel' not in df.columns:
        df['ticket_channel'] = 'Email'
        print("  ⚠️  Added ticket_channel (default: 'Email')")
    
    if 'response_efficiency' not in df.columns:
        # Calculate from first_response_time if available
        if 'first_response_time' in df.columns:
            df['response_efficiency'] = 1 - (df['first_response_time'] / 48)
            df['response_efficiency'] = df['response_efficiency'].clip(0.1, 1.0)
            print("  ⚠️  Added response_efficiency (calculated from first_response_time)")
        else:
            df['response_efficiency'] = 0.7
            print("  ⚠️  Added response_efficiency (default: 0.7)")
    
    if 'sentiment_score' not in df.columns:
        df['sentiment_score'] = 0.0
        print("  ⚠️  Added sentiment_score (default: 0.0)")
        print("  💡 Note: Sentiment will be calculated from ticket_description during training")
    
    if 'ticket_priority_encoded' not in df.columns and 'ticket_priority' in df.columns:
        priority_map = {'Low': 1, 'Medium': 2, 'High': 3, 'Critical': 4}
        df['ticket_priority_encoded'] = df['ticket_priority'].map(priority_map).fillna(2)
        print("  ⚠️  Added ticket_priority_encoded (mapped from ticket_priority)")
    
    # Add optional columns if missing
    if 'product_category' not in df.columns:
        df['product_category'] = 'Software'
    if 'customer_location' not in df.columns:
        df['customer_location'] = 'New York'
    if 'customer_gender' not in df.columns:
        df['customer_gender'] = 'Other'
    
    return df

def train_all_models(data_path='data/cleaned_customer_support_tickets.csv'):
    """Train all ML models"""
    
    print("=" * 60)
    print("🚀 Training Client Compass ML Models")
    print("=" * 60)
    
    # Load data
    print(f"\n📊 Loading data from {data_path}...")
    if not os.path.exists(data_path):
        print(f"❌ Data file not found: {data_path}")
        print("\n💡 Options:")
        print("   1. Place your dataset at: data/cleaned_customer_support_tickets.csv")
        print("   2. Or specify path: python scripts/train_models.py --data-path your_file.csv")
        print("   3. Or generate sample data: python scripts/generate_sample_data.py")
        return
    
    try:
        df = pd.read_csv(data_path)
        print(f"✅ Loaded {len(df)} tickets, {len(df.columns)} columns")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    # Validate required columns (matching actual dataset column names)
    required_cols = ['customer_satisfaction_rating', 'ticket_priority', 'first_response_time', 
                     'time_to_resolution', 'ticket_description']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        print(f"\n❌ Missing required columns: {', '.join(missing_cols)}")
        print("💡 Run validation: python scripts/validate_dataset.py " + data_path)
        return
    
    # Prepare dataframe (add missing optional columns)
    print("\n🔧 Preparing dataset...")
    df = prepare_dataframe(df)
    
    # Initialize feature engineer
    print("\n🔧 Feature Engineering...")
    feature_engineer = FeatureEngineer()
    X = feature_engineer.fit_transform(df)
    
    # Save feature engineer
    import joblib
    os.makedirs('models', exist_ok=True)
    joblib.dump(feature_engineer, 'models/feature_engineer.pkl')
    print("✅ Feature engineer saved")
    
    # 1. Train Satisfaction Model
    print("\n" + "=" * 60)
    print("1️⃣ Training Customer Satisfaction Prediction Model")
    print("=" * 60)
    satisfaction_model = SatisfactionPredictor()
    y_satisfaction = df['customer_satisfaction_rating']
    satisfaction_model.train(X, y_satisfaction)
    satisfaction_model.save('models/satisfaction_model.pkl')
    
    # 2. Train Resolution Time Model
    print("\n" + "=" * 60)
    print("2️⃣ Training Resolution Time Prediction Model")
    print("=" * 60)
    resolution_model = ResolutionTimePredictor()
    y_resolution = df['time_to_resolution']
    resolution_model.train(X, y_resolution)
    resolution_model.save('models/resolution_time_model.pkl')
    
    # 3. Train Ticket Categorizer
    print("\n" + "=" * 60)
    print("3️⃣ Training Ticket Categorization Model")
    print("=" * 60)
    categorizer = TicketCategorizer()
    categorizer.train(df)
    categorizer.save('models/ticket_categorizer.pkl')
    
    # 4. Initialize Sentiment Analyzer (no training needed)
    print("\n" + "=" * 60)
    print("4️⃣ Initializing Sentiment Analyzer")
    print("=" * 60)
    sentiment_analyzer = SentimentAnalyzer()
    sentiment_analyzer.save('models/sentiment_analyzer.pkl')
    
    print("\n" + "=" * 60)
    print("✅ All models trained and saved successfully!")
    print("=" * 60)
    print("\n📁 Models saved in: models/")
    print("   - satisfaction_model.pkl")
    print("   - resolution_time_model.pkl")
    print("   - ticket_categorizer.pkl")
    print("   - sentiment_analyzer.pkl")
    print("   - feature_engineer.pkl")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Client Compass ML models')
    parser.add_argument('--data-path', 
                       default='data/cleaned_customer_support_tickets.csv',
                       help='Path to dataset CSV file (default: data/cleaned_customer_support_tickets.csv)')
    
    args = parser.parse_args()
    train_all_models(args.data_path)

