import pandas as pd
import numpy as np

def preprocess_dates(taxi_df, weather_df):
    taxi_df['tpep_pickup_datetime'] = pd.to_datetime(taxi_df['tpep_pickup_datetime'])
    taxi_df['date_only'] = taxi_df['tpep_pickup_datetime'].dt.normalize()
    taxi_df['hour'] = taxi_df['tpep_pickup_datetime'].dt.hour
    
    weather_df['DATE'] = pd.to_datetime(weather_df['DATE'])
    return taxi_df, weather_df

def create_rich_features(df):
    # 1. Aggregate Demand
    final_df = df.groupby(['date_only', 'hour', 'PULocationID']).size().reset_index(name='trip_count')

    # 2. Time Features
    final_df['day_of_week'] = final_df['date_only'].dt.dayofweek
    final_df['is_weekend'] = final_df['day_of_week'].isin([5, 6]).astype(int)
    final_df['hour_sin'] = np.sin(2 * np.pi * final_df['hour'] / 24)
    final_df['hour_cos'] = np.cos(2 * np.pi * final_df['hour'] / 24)
    
    # 3. CUSTOM RUSH HOUR LOGIC (7-10 AM, 4-10 PM)
    final_df['is_morning_rush'] = final_df['hour'].apply(lambda h: 1 if 7 <= h <= 10 else 0)
    final_df['is_evening_rush'] = final_df['hour'].apply(lambda h: 1 if 16 <= h <= 22 else 0)
    
    # 4. Placeholders
    final_df['traffic_congestion'] = 0.5 
    if 'PRCP' in df.columns:
        final_df['weather_main_Rain'] = (df['PRCP'] > 0).astype(int)
    else:
        final_df['weather_main_Rain'] = 0

    return final_df