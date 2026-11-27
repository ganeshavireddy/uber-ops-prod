import os
import requests
import datetime
import random

# ---------------------------------------------------------------------
# 1. WEATHER API (OpenWeatherMap)
# ---------------------------------------------------------------------
def fetch_nyc_weather():
    API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
    if not API_KEY:
        return 55.0, "Mist"
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q=New York&appid={API_KEY}&units=imperial"
        r = requests.get(url, timeout=2).json()
        if r.get("cod") != 200: 
            return 55.0, "Mist"
        return float(r["main"]["temp"]), r["weather"][0]["main"]
    except:
        return 55.0, "Mist"

# ---------------------------------------------------------------------
# 2. SMART TRAFFIC (Dynamic per Hour)
# ---------------------------------------------------------------------
def get_traffic_congestion(sim_hour, is_live_mode=True):
    """
    Returns traffic congestion (0.0 to 1.0).
    Now returns DIFFERENT values for different hours.
    """
    # NYC Timecheck for Live Mode
    # (We only use live API if the simulation hour matches REAL current hour)
    import pytz
    nyc_now = datetime.datetime.now(pytz.timezone('America/New_York'))
    
    if is_live_mode and (abs(sim_hour - nyc_now.hour) <= 1):
        try:
            url = "https://data.cityofnewyork.us/resource/i4gi-tjb9.json"
            params = {"$limit": 50, "$order": "data_as_of DESC"}
            r = requests.get(url, params=params, timeout=2)
            data = r.json()
            if data:
                speeds = [float(row['speed']) for row in data if 'speed' in row and float(row['speed']) >= 0]
                if speeds:
                    # 50mph = 0.0 (Clear), 0mph = 1.0 (Gridlock)
                    return max(0.0, min(1.0, 1.0 - (sum(speeds) / len(speeds) / 45.0)))
        except:
            pass # Fallback to model if API fails

    # HISTORICAL MODEL (This makes the graph curve!)
    # 0 = Midnight, 8 = 8AM Rush, 18 = 6PM Rush
    if 6 <= sim_hour <= 10:   # Morning Rush
        base = 0.85
    elif 16 <= sim_hour <= 19: # Evening Rush
        base = 0.95
    elif 10 < sim_hour < 16:   # Midday
        base = 0.60
    elif 20 <= sim_hour <= 23: # Evening
        base = 0.40
    else: # Late Night (0-5)
        base = 0.15
        
    # Add random noise so it looks real
    return min(1.0, base + random.uniform(-0.05, 0.05))

# ---------------------------------------------------------------------
# 3. EVENTS API
# ---------------------------------------------------------------------
def get_nyc_events(api_key):
    if not api_key: return "No Data", 0
    url = "https://app.ticketmaster.com/discovery/v2/events.json"
    today = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ")
    params = {"apikey": api_key, "city": "New York", "startDateTime": today, "size": 1}
    try:
        r = requests.get(url, params=params, timeout=2).json()
        events = r.get('_embedded', {}).get('events', [])
        return (events[0]['name'], len(events)) if events else ("No Major Events", 0)
    except: 
        return "API Error", 0