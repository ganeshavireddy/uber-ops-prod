import pandas as pd
import os
import sys

# Add the project root to the path so we can import src.feature_eng
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src import feature_eng

def load_and_process_data():
    print("🚀 Starting Data Processing...")
    
    # 1. Define Paths (Adjusted for your project structure)
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
    PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
    
    # Input Files
    taxi_path = os.path.join(RAW_DIR, 'yellow_tripdata_2024-01.parquet')
    weather_path = os.path.join(RAW_DIR, '4191253.csv')
    
    # Output File
    output_path = os.path.join(PROCESSED_DIR, 'model_data.parquet')

    # 2. Load Raw Data
    if not os.path.exists(taxi_path):
        print(f"❌ Critical Error: Taxi data not found at {taxi_path}")
        return

    print(f"📂 Loading Taxi Data from: {taxi_path}")
    taxi_df = pd.read_parquet(taxi_path)

    if os.path.exists(weather_path):
        print(f"nb Loading Weather Data from: {weather_path}")
        weather_df = pd.read_csv(weather_path)
    else:
        print("⚠️ Weather file missing. Generating dummy weather data...")
        weather_df = pd.DataFrame({'DATE': [], 'PRCP': [], 'TAVG': []})

    # 3. Apply Feature Engineering
    print("🧠 Processing Features (this might take a moment)...")
    
    # Step A: Clean Dates
    taxi_df, weather_df = feature_eng.preprocess_dates(taxi_df, weather_df)
    
    # Step B: Create Rich Features (Sin/Cos, Traffic, etc.)
    final_df = feature_eng.create_rich_features(taxi_df)

    # 4. Save Output
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    final_df.to_parquet(output_path)
    
    print("-" * 30)
    print(f"✅ Data Processed Successfully!")
    print(f"💾 Saved to: {output_path}")
    print(f"📊 Final Shape: {final_df.shape}")
    print(f"features Included: {list(final_df.columns)}")
    print("-" * 30)

if __name__ == "__main__":
    load_and_process_data()