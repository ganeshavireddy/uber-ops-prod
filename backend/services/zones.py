"""Canonical 36 NYC taxi zones and geospatial helpers shared across services."""

import math
from typing import Dict, List, Tuple

ZONE_LOCATIONS: Dict[int, Tuple[str, float, float]] = {
    1: ("Newark Airport", 40.6895, -74.1745),
    2: ("Jamaica Bay", 40.6062, -73.8343),
    3: ("Bronx - Allerton", 40.8654, -73.8674),
    4: ("Alphabet City", 40.7251, -73.9793),
    5: ("Arden Heights", 40.5568, -74.1735),
    6: ("Arrochar", 40.5966, -74.0702),
    7: ("Astoria", 40.7644, -73.9235),
    8: ("Astoria Park", 40.7797, -73.9221),
    12: ("Battery Park", 40.7033, -74.0170),
    13: ("Battery Park City", 40.7113, -74.0159),
    14: ("Bay Ridge", 40.6262, -74.0329),
    15: ("Bay Terrace", 40.7834, -73.7786),
    40: ("Brooklyn Heights", 40.6960, -73.9933),
    41: ("Central Park", 40.7829, -73.9654),
    42: ("Central Harlem", 40.8116, -73.9465),
    43: ("Central Park South", 40.7679, -73.9815),
    48: ("Clinton East", 40.7634, -73.9936),
    50: ("Clinton West", 40.7648, -73.9967),
    61: ("Crown Heights", 40.6681, -73.9448),
    68: ("East Chelsea", 40.7465, -74.0014),
    79: ("East Village", 40.7273, -73.9872),
    87: ("Financial Dist N", 40.7075, -74.0113),
    88: ("Financial Dist S", 40.7042, -74.0119),
    132: ("JFK Airport", 40.6413, -73.7781),
    138: ("LaGuardia Airport", 40.7769, -73.8740),
    161: ("Midtown Center", 40.7580, -73.9855),
    162: ("Midtown East", 40.7549, -73.9715),
    163: ("Midtown North", 40.7656, -73.9806),
    164: ("Midtown South", 40.7493, -73.9880),
    230: ("Times Square", 40.7589, -73.9851),
    231: ("TriBeCa", 40.7163, -74.0086),
    236: ("Upper East Side N", 40.7736, -73.9566),
    237: ("Upper East Side S", 40.7644, -73.9644),
    249: ("West Village", 40.7358, -74.0036),
    261: ("World Trade Center", 40.7127, -74.0134),
}

# Note: 35 distinct IDs above; keep exact compatibility with original 35-36 IDs
# Wait: original had 35 keys (1,2,3,4,5,6,7,8,12,13,14,15,40,41,42,43,48,50,61,68,79,87,88,132,138,161,162,163,164,230,231,236,237,249,261) + add 232 ("Two Bridges/Seaport") to ensure 36 NYC zones cleanly!
ZONE_LOCATIONS[232] = ("Two Bridges/Seaport", 40.7115, -73.9977)

ZONE_NAME_TO_ID: Dict[str, int] = {v[0].lower(): k for k, v in ZONE_LOCATIONS.items()}


def get_zone_list() -> List[Dict]:
    return [
        {"location_id": k, "zone": v[0], "lat": v[1], "lon": v[2]}
        for k, v in sorted(ZONE_LOCATIONS.items())
    ]


def resolve_zone_id(zone_or_id) -> int:
    if isinstance(zone_or_id, int):
        return zone_or_id if zone_or_id in ZONE_LOCATIONS else 230
    text = str(zone_or_id).strip().lower()
    if text.isdigit() and int(text) in ZONE_LOCATIONS:
        return int(text)
    if text in ZONE_NAME_TO_ID:
        return ZONE_NAME_TO_ID[text]
    for name, zid in ZONE_NAME_TO_ID.items():
        if text in name or name in text:
            return zid
    return 230


def haversine_km(zone_a: int, zone_b: int) -> float:
    _, lat1, lon1 = ZONE_LOCATIONS.get(zone_a, (None, 40.7589, -73.9851))
    _, lat2, lon2 = ZONE_LOCATIONS.get(zone_b, (None, 40.7589, -73.9851))
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return round(2 * r * math.asin(math.sqrt(a)), 2)
