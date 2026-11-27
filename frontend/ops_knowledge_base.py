"""
Curated NYC Ride-Hailing Operations Knowledge Base for the Ops Co-Pilot RAG pipeline.
Each document has an id, title, category, tags, and content used for retrieval.
"""

OPS_KNOWLEDGE_DOCS = [
    {
        "id": "sop-surge-pricing",
        "title": "Dynamic Surge Pricing & Driver Incentive Protocol",
        "category": "Pricing & Supply",
        "tags": ["surge", "pricing", "multiplier", "revenue", "rain", "snow", "late night", "incentive"],
        "content": (
            "Surge rules in the NYC Ops Center activate automatically at 1.5x during Rain or Snow conditions "
            "and 2.0x during late-night hours (10:00 PM to 4:00 AM). When predicted hourly demand exceeds 150 rides/hr "
            "in a single zone or congestion exceeds 80%, operators should pair surge multipliers with targeted driver "
            "repositioning bonuses from adjacent low-demand zones (e.g., shifting idle drivers from Battery Park or "
            "Astoria toward Midtown Center or Times Square) to prevent rider cancellations."
        ),
    },
    {
        "id": "sop-high-traffic",
        "title": "High Congestion (>75%) Routing & Staging SOP",
        "category": "Traffic Management",
        "tags": ["traffic", "congestion", "gridlock", "bottleneck", "side streets", "avenues", "delays"],
        "content": (
            "When live traffic congestion exceeds 75%, average pickup ETAs spike due to avenue gridlock. "
            "Dispatchers should instruct drivers to avoid 5th, 6th, and Lexington Avenues in Midtown, stage on "
            "cross streets or West Side Highway / FDR Drive bypasses, and prioritize short-haul intra-borough trips "
            "to keep vehicle utilization high. At >85% congestion, pause long cross-river dispatches unless surge >= 1.5x."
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
            "If a zone's predicted demand exceeds available drivers or 24-hour forecast shows an upcoming rush transition "
            "(6:00-7:00 AM or 4:00-5:00 PM), trigger proactive driver nudges 30 minutes prior to the inflection hour. "
            "Revenue estimates assume an average base fare of $25 multiplied by active surge."
        ),
    },
]
