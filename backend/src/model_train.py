import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import joblib
import os

def train_demand_model(data_path='data/processed/model_data.parquet'):
    if not os.path.exists(data_path):
        print("Data missing. Run data_loader.py first.")
        return

    df = pd.read_parquet(data_path)
    
    # Strict Feature List
    FEATURE_LIST = [
        'PULocationID', 'hour', 'hour_sin', 'hour_cos', 
        'day_of_week', 'is_weekend', 'traffic_congestion', 'weather_main_Rain',
        'is_morning_rush', 'is_evening_rush'
    ]
    
    X = df[FEATURE_LIST]
    y = df['trip_count']

    model = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
    model.fit(X, y)

    score = r2_score(y, model.predict(X))
    print(f"Model Trained! R2 Score: {score:.4f}")

    os.makedirs('outputs', exist_ok=True)
    joblib.dump(model, 'outputs/model.pkl')
    joblib.dump(FEATURE_LIST, 'outputs/feature_names.pkl')

if __name__ == "__main__":
    train_demand_model()