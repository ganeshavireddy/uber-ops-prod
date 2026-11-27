from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ZonePredictionRequest(BaseModel):
    location_id: int = Field(..., ge=1, le=300)
    hour: int = Field(..., ge=0, le=23)
    traffic: float = Field(..., ge=0.0, le=1.0)
    weather: str = Field(default="Clear", min_length=1, max_length=64)
    events: int = Field(default=0, ge=0, le=100)
    day_of_week: int = Field(default=-1, ge=-1, le=6)


class ZonePredictionResponse(BaseModel):
    location_id: int
    zone: str
    hour: int
    prediction: int
    surge_multiplier: float
    estimated_revenue: float
    source: str = "ml_model"


class BatchPredictionRequest(BaseModel):
    items: List[ZonePredictionRequest]


class BatchPredictionResponse(BaseModel):
    predictions: List[int]
    source: str = "ml_model"


class ForecastPoint(BaseModel):
    hour: int
    predicted_demand: int
    surge_multiplier: float
    estimated_revenue: float
    traffic_assumed: float


class Forecast24hResponse(BaseModel):
    location_id: int
    zone: str
    weather: str
    events: int
    forecast: List[ForecastPoint]
    peak_hour: int
    peak_demand: int


class HotspotZone(BaseModel):
    location_id: int
    zone: str
    lat: float
    lon: float
    predicted_demand: int
    surge_multiplier: float
    estimated_revenue: float


class HotspotsResponse(BaseModel):
    hour: int
    weather: str
    traffic: float
    events: int
    hotspots: List[HotspotZone]


class FleetRebalanceRequest(BaseModel):
    hour: int = Field(..., ge=0, le=23)
    traffic: float = Field(default=0.5, ge=0.0, le=1.0)
    weather: str = Field(default="Clear")
    events: int = Field(default=0, ge=0, le=100)
    method: str = Field(default="scipy", pattern="^(greedy|scipy)$")
    approve_batch_id: Optional[str] = None


class AgentChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default-session", min_length=1, max_length=128)
    hour: Optional[int] = Field(default=None, ge=0, le=23)
    pickup_zone: Optional[str] = None
    dropoff_zone: Optional[str] = None
    weather: Optional[str] = None
    traffic: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    events: Optional[int] = Field(default=None, ge=0, le=100)


class AgentAnalyzeRequest(BaseModel):
    horizon_hours: int = Field(default=3, ge=1, le=24)
    session_id: str = Field(default="default-session", min_length=1, max_length=128)
    focus_zone: Optional[str] = None


class AgentExecuteToolRequest(BaseModel):
    tool_name: str = Field(..., min_length=1, max_length=128)
    arguments: Dict[str, Any] = Field(default_factory=dict)
    session_id: str = Field(default="default-session", min_length=1, max_length=128)


class RagQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)
    category: Optional[str] = None
    context_data: Dict[str, Any] = Field(default_factory=dict)


class RagIngestRequest(BaseModel):
    id: str = Field(..., min_length=2, max_length=64)
    title: str = Field(..., min_length=3, max_length=200)
    category: str = Field(..., min_length=2, max_length=64)
    tags: List[str] = Field(default_factory=list)
    content: str = Field(..., min_length=10, max_length=5000)
