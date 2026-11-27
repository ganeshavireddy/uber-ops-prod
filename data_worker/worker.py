import time
import requests
import redis
import json
import os
import schedule
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

try:
    from src.external_apis import fetch_nyc_weather, get_traffic_congestion, get_nyc_events
except ImportError:
    # Dummy fallbacks if import fails
    fetch_nyc_weather = lambda: (20, "Clear")
    get_traffic_congestion = lambda x,y,z: 0.5
    get_nyc_events = lambda x: ("None", 0)

# Connect to Redis
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
r = redis.Redis(host=REDIS_HOST, port=6379, db=0)

TOMTOM = os.getenv("TOMTOM_KEY")
TM_KEY = os.getenv("TICKETMASTER_KEY")

def job():
    print("🔄 Worker: Fetching API Data...")
    
    # 1. Weather
    weather = fetch_nyc_weather()
    if not weather: weather = (20, "Clear")
    
    # 2. Traffic
    traf = get_traffic_congestion(40.7128, -74.0060, TOMTOM)
    if traf is None: traf = 0.0 # Error state handled by frontend
    
    # 3. Events
    ev = get_nyc_events(TM_KEY)
    if not ev: ev = ("Manual Mode", 0)
    
    # Pack data
    data = {
        "weather": {"temp": weather[0], "condition": weather[1]},
        "traffic": traf,
        "events": ev[1]
    }
    
    # Save to Cache
    r.set("live_metrics", json.dumps(data))
    print(f"✅ Cached: {data}")

# Run immediately & Schedule
job()
schedule.every(15).minutes.do(job)

while True:
    schedule.run_pending()
    time.sleep(1)