import pandas as pd
import numpy as np

def encode_features(df):
    """
    Prepares raw input data for the model.
    Matches the columns expected by the trained model.
    """
    # Ensure columns exist
    required_cols = ['LocationID', 'hour', 'traffic_density', 'weather_condition', 'event_count']
    for col in required_cols:
        if col not in df.columns:
            df[col] = 0
            
    # Simple encoding mapping (Example logic)
    # If your real model used OneHotEncoding, you would load the encoder here.
    # For now, we return the dataframe cleanly to avoid crashes.
    
    # Map weather string to numeric if your model expects numbers
    weather_map = {"Clear": 0, "Partly Cloudy": 1, "Rain": 2, "Snow": 3, "Storm": 4}
    if df['weather_condition'].dtype == object:
        df['weather_condition'] = df['weather_condition'].map(weather_map).fillna(0)
        
    return df