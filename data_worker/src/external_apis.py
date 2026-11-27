import requests

def fetch_nyc_weather():
    """
    Fetches weather for NYC coordinates (40.7128, -74.0060)
    Uses Open-Meteo (Free, No Key needed)
    """
    try:
        url = "https://api.open-meteo.com/v1/forecast?latitude=40.7128&longitude=-74.0060&current_weather=true"
        response = requests.get(url, timeout=5)
        data = response.json()
        temp = data['current_weather']['temperature']
        code = data['current_weather']['weathercode']
        
        # Map code to string
        if code == 0: condition = "Clear"
        elif code <= 3: condition = "Partly Cloudy"
        elif code <= 67: condition = "Rain"
        elif code <= 77: condition = "Snow"
        else: condition = "Storm"
        
        return temp, condition
    except:
        return 20, "Clear"

def get_traffic_congestion(lat, lon, api_key):
    """
    Fetches traffic flow from TomTom
    """
    if not api_key or "paste" in api_key:
        return 0.5 # Simulation fallback
        
    try:
        base_url = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
        params = {'key': api_key, 'point': f"{lat},{lon}"}
        response = requests.get(base_url, params=params, timeout=5)
        data = response.json()
        
        current_speed = data['flowSegmentData']['currentSpeed']
        free_flow = data['flowSegmentData']['freeFlowSpeed']
        
        # Calculate congestion (0.0 to 1.0)
        congestion = 1 - (current_speed / free_flow)
        return max(0.0, min(1.0, congestion))
    except:
        return None # Let the worker handle the error

def get_nyc_events(api_key):
    """
    Fetches active event count from Ticketmaster
    """
    if not api_key or "paste" in api_key:
        return "Manual Mode", 1
        
    try:
        url = f"https://app.ticketmaster.com/discovery/v2/events.json"
        params = {
            'apikey': api_key,
            'city': 'New York',
            'segmentName': 'Sports',
            'size': 1
        }
        response = requests.get(url, params=params, timeout=5)
        data = response.json()
        total_events = data['page']['totalElements']
        
        # Cap events for the model (so it doesn't get crazy values)
        return "Live Data", min(total_events, 20)
    except:
        return "API Error", 0