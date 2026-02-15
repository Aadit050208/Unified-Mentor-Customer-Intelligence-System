"""
Client Compass - Main Launcher
Runs everything: setup, validation, training, and Web Interface
"""
import os
import sys
import subprocess
import time
import argparse
from pathlib import Path

# Colors for terminal output
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def print_header(text):
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*60}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{text:^60}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'='*60}{Colors.ENDC}\n")

def print_success(text):
    print(f"{Colors.OKGREEN}✅ {text}{Colors.ENDC}")

def print_warning(text):
    print(f"{Colors.WARNING}⚠️  {text}{Colors.ENDC}")

def print_error(text):
    print(f"{Colors.FAIL}❌ {text}{Colors.ENDC}")

def print_info(text):
    print(f"{Colors.OKCYAN}💡 {text}{Colors.ENDC}")

def check_dependencies():
    """Check if required packages are installed"""
    print_header("Checking Dependencies")
    
    required_packages = [
        'pandas', 'numpy', 'sklearn', 'xgboost', 'fastapi', 
        'streamlit', 'plotly', 'nltk', 'vaderSentiment', 'textblob'
    ]
    
    missing = []
    for package in required_packages:
        try:
            if package == 'sklearn':
                __import__('sklearn')
            elif package == 'vaderSentiment':
                __import__('vaderSentiment')
            else:
                __import__(package)
            print_success(f"{package} installed")
        except ImportError:
            print_error(f"{package} not found")
            missing.append(package)
    
    if missing:
        print_error(f"Missing packages: {', '.join(missing)}")
        print_info("Run: pip install -r requirements.txt")
        return False
    
    return True

def setup_directories():
    """Create necessary directories"""
    print_header("Setting Up Directories")
    
    directories = ['data', 'models', 'logs']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print_success(f"Created {directory}/")
    
    return True

def setup_nltk():
    """Download NLTK data"""
    print_header("Setting Up NLTK Data")
    
    try:
        import nltk
        nltk_data = ['vader_lexicon', 'punkt', 'stopwords']
        
        for data_name in nltk_data:
            try:
                nltk.data.find(f'tokenizers/{data_name}' if data_name == 'punkt' else f'sentiment/{data_name}' if data_name == 'vader_lexicon' else f'corpora/{data_name}')
                print_success(f"NLTK {data_name} available")
            except LookupError:
                print_info(f"Downloading {data_name}...")
                nltk.download(data_name, quiet=True)
                print_success(f"NLTK {data_name} downloaded")
        
        return True
    except Exception as e:
        print_warning(f"Could not setup NLTK: {e}")
        return True  # Continue anyway

def find_dataset():
    """Find dataset file"""
    data_dir = Path('data')
    
    # Look for common dataset names
    possible_names = [
        'cleaned_customer_support_tickets.csv',
        'customer_support_tickets.csv',
        'tickets.csv',
        'dataset.csv'
    ]
    
    # Check for any CSV in data directory
    csv_files = list(data_dir.glob('*.csv'))
    
    if csv_files:
        # Prefer files with common names
        for name in possible_names:
            file_path = data_dir / name
            if file_path.exists():
                return str(file_path)
        # Return first CSV found
        return str(csv_files[0])
    
    return None

def validate_dataset(file_path):
    """Quick validation of dataset"""
    print_header("Validating Dataset")
    
    if not os.path.exists(file_path):
        print_error(f"Dataset not found: {file_path}")
        return False
    
    try:
        import pandas as pd
        df = pd.read_csv(file_path)
        print_success(f"Loaded {len(df)} rows, {len(df.columns)} columns")
        
        # Check required columns (matching actual dataset column names)
        required = ['customer_satisfaction_rating', 'ticket_priority', 
                   'first_response_time', 'time_to_resolution', 
                   'ticket_description']
        missing = [col for col in required if col not in df.columns]
        
        if missing:
            print_error(f"Missing required columns: {', '.join(missing)}")
            return False
        
        print_success("Dataset validation passed")
        return True
    except Exception as e:
        print_error(f"Error validating dataset: {e}")
        return False

def prepare_dataframe(df):
    """Add missing columns with defaults"""
    df = df.copy()
    
    if 'ticket_type' not in df.columns:
        df['ticket_type'] = 'Technical Issue'
    if 'ticket_channel' not in df.columns:
        df['ticket_channel'] = 'Email'
    if 'response_efficiency' not in df.columns:
        # Support both old and new column names
        time_col = 'first_response_time' if 'first_response_time' in df.columns else 'first_response_time_hours'
        if time_col in df.columns:
            df['response_efficiency'] = 1 - (df[time_col] / 48)
            df['response_efficiency'] = df['response_efficiency'].clip(0.1, 1.0)
        else:
            df['response_efficiency'] = 0.7
    if 'sentiment_score' not in df.columns:
        df['sentiment_score'] = 0.0
    if 'ticket_priority_encoded' not in df.columns and 'ticket_priority' in df.columns:
        priority_map = {'Low': 1, 'Medium': 2, 'High': 3, 'Critical': 4}
        df['ticket_priority_encoded'] = df['ticket_priority'].map(priority_map).fillna(2)
    if 'product_category' not in df.columns:
        df['product_category'] = 'Software'
    if 'customer_location' not in df.columns:
        df['customer_location'] = 'New York'
    if 'customer_gender' not in df.columns:
        df['customer_gender'] = 'Other'
    
    return df

def train_models(data_path, skip_training=False):
    """Train ML models"""
    if skip_training:
        print_header("Skipping Model Training")
        print_info("Using existing models (if available)")
        return True
    
    print_header("Training ML Models")
    
    # Check if models already exist
    models_dir = Path('models')
    required_models = [
        'satisfaction_model.pkl',
        'resolution_time_model.pkl',
        'ticket_categorizer.pkl',
        'feature_engineer.pkl'
    ]
    
    all_exist = all((models_dir / model).exists() for model in required_models)
    
    if all_exist:
        response = input("Models already exist. Retrain? (y/n): ").lower()
        if response != 'y':
            print_info("Using existing models")
            return True
    
    # Import training functions
    try:
        parent_dir = os.path.dirname(os.path.abspath(__file__))
        if parent_dir not in sys.path:
            sys.path.append(parent_dir)
        
        import pandas as pd
        from ml.preprocessing.feature_engineering import FeatureEngineer
        from ml.models.satisfaction_model import SatisfactionPredictor
        from ml.models.resolution_time_model import ResolutionTimePredictor
        from ml.models.ticket_categorizer import TicketCategorizer
        from ml.models.sentiment_analyzer import SentimentAnalyzer
        import joblib
        
        # Load and prepare data
        print_info("Loading dataset...")
        df = pd.read_csv(data_path)
        df = prepare_dataframe(df)
        print_success(f"Loaded {len(df)} tickets")
        
        # Feature engineering
        print_info("Feature engineering...")
        feature_engineer = FeatureEngineer()
        X = feature_engineer.fit_transform(df)
        os.makedirs('models', exist_ok=True)
        joblib.dump(feature_engineer, 'models/feature_engineer.pkl')
        print_success("Feature engineer saved")
        
        # Train satisfaction model
        print_info("Training satisfaction model...")
        satisfaction_model = SatisfactionPredictor()
        y_satisfaction = df['customer_satisfaction_rating']
        satisfaction_model.train(X, y_satisfaction)
        satisfaction_model.save('models/satisfaction_model.pkl')
        
        # Train resolution time model
        print_info("Training resolution time model...")
        resolution_model = ResolutionTimePredictor()
        y_resolution = df['time_to_resolution']
        resolution_model.train(X, y_resolution)
        resolution_model.save('models/resolution_time_model.pkl')
        
        # Train categorizer
        print_info("Training ticket categorizer...")
        categorizer = TicketCategorizer()
        categorizer.train(df)
        categorizer.save('models/ticket_categorizer.pkl')
        
        # Initialize sentiment analyzer
        print_info("Initializing sentiment analyzer...")
        sentiment_analyzer = SentimentAnalyzer()
        sentiment_analyzer.save('models/sentiment_analyzer.pkl')
        
        print_success("All models trained successfully!")
        return True
        
    except Exception as e:
        print_error(f"Error training models: {e}")
        import traceback
        traceback.print_exc()
        return False

def start_web_app(port=5000):
    """Start Flask web application"""
    print_header("Starting Web Application")
    
    try:
        # Use CREATE_NEW_PROCESS_GROUP on Windows for proper signal handling
        creation_flags = 0
        if sys.platform == 'win32':
            creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP
        
        web_process = subprocess.Popen(
            [sys.executable, "app.py"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=creation_flags
        )
        
        # Wait a bit for server to start
        time.sleep(3)
        
        if web_process.poll() is None:
            print_success(f"Web application started on http://localhost:{port}")
            print_info("Open your browser to access the interface")
            return web_process
        else:
            stdout, stderr = web_process.communicate()
            print_error("Web application failed to start")
            print_error(stderr.decode() if stderr else "Unknown error")
            return None
    except Exception as e:
        print_error(f"Error starting web application: {e}")
        return None

def start_web_app(port=5000):
    """Start Flask web application"""
    print_header("Starting Web Application")
    
    try:
        # Use CREATE_NEW_PROCESS_GROUP on Windows for proper signal handling
        creation_flags = 0
        if sys.platform == 'win32':
            creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP
        
        web_process = subprocess.Popen(
            [sys.executable, "app.py"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=creation_flags
        )
        
        # Wait a bit for server to start
        time.sleep(3)
        
        if web_process.poll() is None:
            print_success(f"Web application started on http://localhost:{port}")
            print_info("Open your browser to access the interface")
            return web_process
        else:
            stdout, stderr = web_process.communicate()
            print_error("Web application failed to start")
            print_error(stderr.decode() if stderr else "Unknown error")
            return None
    except Exception as e:
        print_error(f"Error starting web application: {e}")
        return None

def main():
    """Main launcher function"""
    parser = argparse.ArgumentParser(description='Client Compass Launcher')
    parser.add_argument('--data-path', help='Path to dataset CSV file')
    parser.add_argument('--skip-training', action='store_true', 
                       help='Skip model training (use existing models)')
    parser.add_argument('--port', type=int, default=5000,
                       help='Web server port (default: 5000)')
    parser.add_argument('--skip-setup', action='store_true',
                       help='Skip dependency checks and setup')
    
    args = parser.parse_args()
    
    print_header("🧭 Client Compass - AI-Powered Customer Support Intelligence")
    
    # Step 1: Check dependencies
    if not args.skip_setup:
        if not check_dependencies():
            sys.exit(1)
        
        if not setup_directories():
            sys.exit(1)
        
        if not setup_nltk():
            print_warning("NLTK setup had issues, but continuing...")
    else:
        print_info("Skipping setup checks...")
    
    # Step 2: Find dataset
    data_path = args.data_path or find_dataset()
    
    if not data_path:
        print_error("No dataset found!")
        print_info("Place your dataset CSV file in the data/ directory")
        print_info("Or specify with: python run.py --data-path path/to/your/data.csv")
        sys.exit(1)
    
    print_success(f"Using dataset: {data_path}")
    
    # Step 3: Validate dataset
    if not validate_dataset(data_path):
        print_error("Dataset validation failed")
        print_info("Ensure your dataset has required columns:")
        print_info("  - customer_satisfaction_rating")
        print_info("  - ticket_priority")
        print_info("  - first_response_time")
        print_info("  - time_to_resolution")
        print_info("  - ticket_description")
        sys.exit(1)
    
    # Step 4: Train models
    if not train_models(data_path, args.skip_training):
        print_warning("Model training failed, but continuing...")
        print_info("You may need to train models manually")
    
    # Step 5: Start Web Application
    web_process = start_web_app(5000)
    if not web_process:
        print_error("Web application failed to start")
        sys.exit(1)
    
    # Final message
    print_header("🚀 Client Compass is Running!")
    print_success("Everything is set up and running!")
    print(f"\n{Colors.BOLD}Access the Interface:{Colors.ENDC}")
    print(f"  🌐 Web Interface: http://localhost:5000")
    print(f"\n{Colors.WARNING}Press Ctrl+C to stop the application{Colors.ENDC}\n")
    
    # Keep running until interrupted
    try:
        while True:
            time.sleep(1)
            # Check if process is still running
            if web_process.poll() is not None:
                print_warning("Web application stopped")
                break
    except KeyboardInterrupt:
        print_header("Shutting Down")
        print_info("Stopping web application...")
        if web_process:
            if sys.platform == 'win32':
                web_process.terminate()
                time.sleep(1)
                if web_process.poll() is None:
                    web_process.kill()
            else:
                web_process.terminate()
        print_success("Application stopped. Goodbye!")

if __name__ == "__main__":
    main()

