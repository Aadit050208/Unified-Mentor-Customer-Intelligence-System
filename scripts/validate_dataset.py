"""
Validate and prepare dataset for Client Compass
"""
import pandas as pd
import sys
import os
import argparse

def validate_dataset(file_path):
    """Validate dataset structure and columns"""
    print("=" * 60)
    print("🔍 Validating Dataset")
    print("=" * 60)
    
    # Check if file exists
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return False
    
    # Load dataset
    try:
        print(f"\n📊 Loading dataset from {file_path}...")
        df = pd.read_csv(file_path)
        print(f"✅ Loaded {len(df)} rows, {len(df.columns)} columns")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return False
    
    # Required columns (matching actual dataset column names)
    required_columns = {
        'customer_satisfaction_rating': 'Target variable (1-5 scale)',
        'ticket_priority': 'Priority level (Low/Medium/High/Critical)',
        'first_response_time': 'First response time (numeric)',
        'time_to_resolution': 'Resolution time (numeric)',
        'ticket_description': 'Ticket description text'
    }
    
    # Recommended columns
    recommended_columns = {
        'ticket_type': 'Ticket type',
        'ticket_channel': 'Channel (Email/Phone/Chat/etc)',
        'response_efficiency': 'Response efficiency score',
        'sentiment_score': 'Sentiment score'
    }
    
    # Optional columns
    optional_columns = {
        'ticket_subject': 'Ticket subject',
        'ticket_resolution': 'Resolution text',
        'product_category': 'Product category',
        'customer_location': 'Customer location'
    }
    
    print("\n" + "=" * 60)
    print("📋 Column Validation")
    print("=" * 60)
    
    # Check required columns
    print("\n🔴 Required Columns:")
    missing_required = []
    for col, desc in required_columns.items():
        if col in df.columns:
            print(f"  ✅ {col} - {desc}")
        else:
            print(f"  ❌ {col} - {desc} - MISSING")
            missing_required.append(col)
    
    # Check recommended columns
    print("\n🟡 Recommended Columns:")
    missing_recommended = []
    for col, desc in recommended_columns.items():
        if col in df.columns:
            print(f"  ✅ {col} - {desc}")
        else:
            print(f"  ⚠️  {col} - {desc} - Missing (will use defaults)")
            missing_recommended.append(col)
    
    # Check optional columns
    print("\n🟢 Optional Columns:")
    for col, desc in optional_columns.items():
        if col in df.columns:
            print(f"  ✅ {col} - {desc}")
        else:
            print(f"  ℹ️  {col} - {desc} - Not present")
    
    # Data quality checks
    print("\n" + "=" * 60)
    print("📊 Data Quality Checks")
    print("=" * 60)
    
    # Check for missing values
    print("\n🔍 Missing Values:")
    missing_counts = df.isnull().sum()
    if missing_counts.sum() > 0:
        for col, count in missing_counts.items():
            if count > 0:
                pct = (count / len(df)) * 100
                print(f"  ⚠️  {col}: {count} ({pct:.1f}%)")
    else:
        print("  ✅ No missing values found")
    
    # Check satisfaction rating range (support both column names)
    rating_col = 'customer_satisfaction_rating' if 'customer_satisfaction_rating' in df.columns else 'satisfaction_rating'
    if rating_col in df.columns:
        print("\n⭐ Satisfaction Rating Range:")
        min_rating = df[rating_col].min()
        max_rating = df[rating_col].max()
        print(f"  Range: {min_rating} to {max_rating}")
        if min_rating < 1 or max_rating > 5:
            print("  ⚠️  Warning: Ratings should be between 1-5")
        else:
            print("  ✅ Ratings are in valid range (1-5)")
    
    # Check priority values
    if 'ticket_priority' in df.columns:
        print("\n🎯 Ticket Priority Values:")
        priorities = df['ticket_priority'].value_counts()
        print(f"  {dict(priorities)}")
        valid_priorities = ['Low', 'Medium', 'High', 'Critical']
        unique_priorities = df['ticket_priority'].unique()
        invalid = [p for p in unique_priorities if p not in valid_priorities]
        if invalid:
            print(f"  ⚠️  Warning: Invalid priority values found: {invalid}")
        else:
            print("  ✅ All priorities are valid")
    
    # Check numeric columns (support both old and new column names)
    numeric_cols = []
    if 'first_response_time' in df.columns:
        numeric_cols.append('first_response_time')
    elif 'first_response_time_hours' in df.columns:
        numeric_cols.append('first_response_time_hours')
    if 'time_to_resolution' in df.columns:
        numeric_cols.append('time_to_resolution')
    elif 'resolution_time_hours' in df.columns:
        numeric_cols.append('resolution_time_hours')
    numeric_cols.extend(['response_efficiency', 'sentiment_score'])
    
    print("\n🔢 Numeric Columns:")
    for col in numeric_cols:
        if col in df.columns:
            if df[col].dtype in ['int64', 'float64']:
                print(f"  ✅ {col}: numeric (range: {df[col].min():.2f} to {df[col].max():.2f})")
            else:
                print(f"  ⚠️  {col}: not numeric (type: {df[col].dtype})")
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 Validation Summary")
    print("=" * 60)
    
    if missing_required:
        print(f"\n❌ Validation FAILED")
        print(f"Missing required columns: {', '.join(missing_required)}")
        print("\n💡 You need to add these columns to your dataset or create them.")
        return False
    else:
        print(f"\n✅ Validation PASSED")
        print(f"✅ All required columns present")
        if missing_recommended:
            print(f"⚠️  Missing {len(missing_recommended)} recommended columns (will use defaults)")
        print(f"\n📊 Dataset is ready for training!")
        print(f"💡 Run: python scripts/train_models.py --data-path {file_path}")
        return True

def prepare_dataset(input_path, output_path=None):
    """Prepare dataset by adding missing columns with defaults"""
    if output_path is None:
        output_path = input_path.replace('.csv', '_prepared.csv')
    
    print("\n" + "=" * 60)
    print("🔧 Preparing Dataset")
    print("=" * 60)
    
    df = pd.read_csv(input_path)
    original_cols = set(df.columns)
    
    # Add missing recommended columns with defaults
    if 'ticket_type' not in df.columns:
        df['ticket_type'] = 'Technical Issue'
        print("  ✅ Added ticket_type (default: 'Technical Issue')")
    
    if 'ticket_channel' not in df.columns:
        df['ticket_channel'] = 'Email'
        print("  ✅ Added ticket_channel (default: 'Email')")
    
    if 'response_efficiency' not in df.columns:
        # Calculate from first_response_time if available (support both column names)
        time_col = 'first_response_time' if 'first_response_time' in df.columns else 'first_response_time_hours'
        if time_col in df.columns:
            df['response_efficiency'] = 1 - (df[time_col] / 48)
            df['response_efficiency'] = df['response_efficiency'].clip(0.1, 1.0)
            print(f"  ✅ Added response_efficiency (calculated from {time_col})")
        else:
            df['response_efficiency'] = 0.7
            print("  ✅ Added response_efficiency (default: 0.7)")
    
    if 'sentiment_score' not in df.columns:
        df['sentiment_score'] = 0.0
        print("  ✅ Added sentiment_score (default: 0.0)")
        print("  💡 Note: Sentiment will be calculated from ticket_description during training")
    
    if 'ticket_priority_encoded' not in df.columns and 'ticket_priority' in df.columns:
        priority_map = {'Low': 1, 'Medium': 2, 'High': 3, 'Critical': 4}
        df['ticket_priority_encoded'] = df['ticket_priority'].map(priority_map).fillna(2)
        print("  ✅ Added ticket_priority_encoded (mapped from ticket_priority)")
    
    # Save prepared dataset
    df.to_csv(output_path, index=False)
    print(f"\n✅ Prepared dataset saved to: {output_path}")
    print(f"📊 Rows: {len(df)}, Columns: {len(df.columns)}")
    
    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Validate and prepare dataset')
    parser.add_argument('file_path', help='Path to dataset CSV file')
    parser.add_argument('--prepare', action='store_true', help='Prepare dataset by adding missing columns')
    parser.add_argument('--output', help='Output path for prepared dataset')
    
    args = parser.parse_args()
    
    # Validate
    is_valid = validate_dataset(args.file_path)
    
    # Prepare if requested
    if args.prepare:
        if is_valid or input("\n⚠️  Dataset has issues. Prepare anyway? (y/n): ").lower() == 'y':
            prepare_dataset(args.file_path, args.output)
    elif not is_valid:
        print("\n💡 Tip: Use --prepare flag to automatically add missing columns")
        print(f"   python scripts/validate_dataset.py {args.file_path} --prepare")

