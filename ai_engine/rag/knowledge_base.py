"""
Expanded NYC Ride-Hailing Operations Knowledge Base.
Preserves all 10 existing SOP and zone playbook documents and adds
emergency response, driver utilization, and revenue optimization playbooks.
"""

from typing import Any, Dict, List

OPS_KNOWLEDGE_DOCS: List[Dict[str, Any]] = [
    {
        "id": "sop-surge-pricing",
        "title": "Dynamic Surge Pricing & Driver Incentive Protocol",
        "category": "Pricing & Supply",
        "tags": ["surge", "pricing", "multiplier", "revenue", "rain", "snow", "late night", "incentive"],
        "content": (
            "Surge rules in the NYC Ops Center activate automatically at 1.5x during Rain or Snow conditions "
            "and 2.0x during late-night hours (10:00 PM to 4:00 AM), with 1.75x triggered when single-zone hourly "
            "demand reaches >=220 rides/hr. Operators should pair surge multipliers with targeted driver repositioning "
            "bonuses from adjacent oversupplied zones (e.g., Battery Park or Astoria toward Midtown Center or Times Square) "
            "to reduce rider cancellations. Pricing changes require human operator approval."
        ),
    },
    {
        "id": "sop-high-traffic",
        "title": "High Congestion (>75%) Routing & Staging SOP",
        "category": "Traffic Management",
        "tags": ["traffic", "congestion", "gridlock", "bottleneck", "side streets", "avenues", "delays"],
        "content": (
            "When live traffic congestion exceeds 75%, average pickup ETAs spike due to avenue gridlock. "
            "Dispatchers should advise drivers to avoid 5th, 6th, and Lexington Avenues in Midtown, stage on "
            "cross streets or West Side Highway / FDR Drive bypasses, and prioritize short-haul intra-borough trips "
            "to keep vehicle utilization high. At >85% congestion, limit long cross-river dispatches unless surge >= 1.5x."
        ),
    },
    {
        "id": "sop-weather-safety",
        "title": "Inclement Weather Operations (Rain, Snow, Storm)",
        "category": "Weather & Safety",
        "tags": ["weather", "rain", "snow", "storm", "safety", "visibility", "braking", "demand spike"],
        "content": (
            "Rain and Snow increase NYC ride demand by 25-45% while simultaneously reducing effective fleet speed by 20-35%. "
            "Operations managers must broadcast driver safety alerts (reduced speed limits, bridge/tunnel black-ice checks, "
            "increased following distance), enable 1.5x weather surge to retain active drivers online, and pre-position "
            "SUV/XL vehicles near major transit hubs (Penn Station / Midtown South, Grand Central / Midtown East)."
        ),
    },
    {
        "id": "zone-airports",
        "title": "Airport Operations: JFK (#132), LaGuardia (#138), Newark (#1)",
        "category": "Zone Playbook",
        "tags": ["jfk", "laguardia", "lga", "newark", "ewr", "airport", "flights", "queue", "terminal"],
        "content": (
            "JFK (Zone 132), LaGuardia (Zone 138), and Newark (Zone 1) experience distinct arrival waves between "
            "7:00 AM-10:00 AM and 4:00 PM-10:00 PM. Maintain a holding-lot buffer of at least 1.2x predicted hourly "
            "demand to absorb delayed flight banks. Watch Van Wyck Expressway (JFK) and Grand Central Parkway (LGA) "
            "congestion; if congestion >70%, route drivers via Belt Parkway or Astoria Blvd approaches."
        ),
    },
    {
        "id": "zone-midtown",
        "title": "Midtown Core: Times Square (#230), Midtown Center/East/North/South (#161-164)",
        "category": "Zone Playbook",
        "tags": ["midtown", "times square", "commuter", "rush hour", "theater", "penn station", "grand central"],
        "content": (
            "Midtown zones (#161-#164, #230) generate the highest weekday commuter and tourist volume, peaking at "
            "8:00 AM-9:00 AM (inbound/outbound offices) and 5:00 PM-8:00 PM (commute + Broadway theater curtain/egress). "
            "Times Square (#230) experiences severe pedestrian-induced curb delays between 6:00 PM and 11:00 PM; "
            "advise drivers to pick up one avenue west (8th/9th Ave) or east (6th Ave) to avoid Broadway gridlock."
        ),
    },
    {
        "id": "zone-downtown-fidi",
        "title": "Lower Manhattan: Financial District (#87, #88), WTC (#261), TriBeCa (#231), Battery Park (#12, #13)",
        "category": "Zone Playbook",
        "tags": ["financial district", "fidi", "wtc", "world trade center", "tribeca", "battery park", "wall street"],
        "content": (
            "Financial District (#87, #88) and WTC (#261) exhibit sharp morning arrival peaks (7:30 AM-9:30 AM) and "
            "evening departure surges (4:30 PM-7:00 PM) with sharp late-night drop-offs. TriBeCa (#231) and Battery Park "
            "City (#13) sustain steady evening dining demand. Watch Holland Tunnel and Brooklyn-Battery Tunnel backups "
            "during evening rush; route uptown trips via West Street (Route 9A)."
        ),
    },
    {
        "id": "zone-nightlife-villages",
        "title": "Nightlife & Dining Hubs: East Village (#79), West Village (#249), Alphabet City (#4), Chelsea (#68)",
        "category": "Zone Playbook",
        "tags": ["east village", "west village", "alphabet city", "chelsea", "nightlife", "weekend", "bars", "late night"],
        "content": (
            "East Village (#79), West Village (#249), Alphabet City (#4), and East Chelsea (#68) invert normal commuter "
            "curves: demand climbs steeply after 7:00 PM and stays elevated from 10:00 PM to 3:00 AM, especially Thursday "
            "through Saturday. Pre-stage drivers around 14th Street and Houston Street before 10:00 PM to capture 2.0x "
            "late-night surge without deadheading from Midtown."
        ),
    },
    {
        "id": "zone-outer-boroughs-uptown",
        "title": "Uptown & Outer Boroughs: UES (#236, #237), Harlem (#42), Astoria (#7), Brooklyn Heights (#40), Crown Heights (#61)",
        "category": "Zone Playbook",
        "tags": ["upper east side", "ues", "harlem", "astoria", "queens", "brooklyn", "crown heights", "bay ridge"],
        "content": (
            "Upper East Side (#236, #237) sees heavy morning hospital/school/commuter departures (7:00 AM-10:00 AM) "
            "heading into Midtown. Astoria (#7) and Brooklyn Heights (#40) serve as key residential feeder zones; during "
            "evening rush, drivers dropping off in outer boroughs often face empty return trips unless matched with "
            "Queensboro/Brooklyn Bridge inbound demand."
        ),
    },
    {
        "id": "sop-events-dispatch",
        "title": "Major Events & Ticketmaster Surge Dispatch Protocol",
        "category": "Events & Crowd Control",
        "tags": ["events", "ticketmaster", "concert", "sports", "msg", "madison square garden", "barclays", "egress"],
        "content": (
            "When active NYC events exceed 5 concurrent venues (e.g., Madison Square Garden in Midtown South #164, "
            "Barclays Center near Crown Heights #61/Brooklyn Heights #40, or Citi Field/Yankee Stadium), expect a "
            "localized demand spike 45 minutes before doors open and an acute 30-minute egress surge at event end. "
            "Stage drivers 2-3 blocks outside police perimeter closures and warn riders of pickup walk-zones."
        ),
    },
    {
        "id": "sop-fleet-balancing",
        "title": "Fleet Capacity & Supply-Demand Rebalancing Guide",
        "category": "Fleet Operations",
        "tags": ["fleet", "drivers", "capacity", "rebalance", "supply", "demand", "forecast", "kpi"],
        "content": (
            "Target fleet capacity is 1.2x predicted hourly rides to keep average wait times under 4 minutes. "
            "If a zone's demand-to-driver ratio exceeds 1.25 or 24-hour forecast shows an upcoming rush transition "
            "(6:00-7:00 AM or 4:00-5:00 PM), recommend driver repositioning from nearby oversupplied zones (<18 km) "
            "30 minutes prior to the inflection hour. Driver dispatch plans always require operator approval."
        ),
    },
    {
        "id": "sop-driver-utilization",
        "title": "Driver Utilization & Deadhead Minimization Playbook",
        "category": "Fleet Operations",
        "tags": ["utilization", "deadhead", "efficiency", "repositioning", "idle", "dispatch"],
        "content": (
            "To maximize driver utilization (>80%) while limiting deadhead miles, prioritize rebalancing moves under "
            "8 km first (e.g., Battery Park City #13 -> Financial District #87/#88, or Astoria #7 -> Midtown East #162). "
            "Avoid cross-borough deadhead transfers exceeding 18 km during >75% congestion unless sustained surge >= 1.5x "
            "offsets unpaid repositioning travel time."
        ),
    },
    {
        "id": "sop-emergency-response",
        "title": "Emergency Response, Bridge/Tunnel Closures & Transit Outages",
        "category": "Emergency Response",
        "tags": ["emergency", "closure", "tunnel", "bridge", "subway outage", "incident", "safety"],
        "content": (
            "During subway disruptions or bridge/tunnel closures (Holland, Lincoln, Queens-Midtown Tunnel), demand in "
            "adjacent Manhattan hubs spikes immediately. Pause automated routing through affected crossings, open manual "
            "incident tracking in the Incident Center, issue driver detour advisories, and shift surplus outer-borough "
            "units to safe staging pockets outside emergency cordons."
        ),
    },
    {
        "id": "sop-revenue-optimization",
        "title": "Revenue Optimization & Pricing Scenario Guidelines",
        "category": "Revenue Optimization",
        "tags": ["revenue", "fare", "margin", "yield", "surge", "airport", "midtown"],
        "content": (
            "Baseline revenue estimates use a $25 average NYC trip fare multiplied by zone surge. High-yield corridors "
            "combine strong demand density with minimal deadhead: Midtown (#161-#164, #230) during weekday peaks, "
            "JFK/LaGuardia (#132, #138) during arrival waves, and East/West Village (#79, #249) during 2.0x late-night hours. "
            "Reducing unmet demand in undersupplied high-surge zones yields the highest marginal revenue lift."
        ),
    },
]
