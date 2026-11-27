import os
import sys
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Load root .env automatically when running locally
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT_DIR, ".env"))
except Exception:
    pass

from backend.core.config import get_settings
from backend.core.logging_config import logger, request_id_ctx
from backend.database.session import init_db
from backend.routes import agent, analytics, fleet, monitoring, predictions, rag
from backend.services.demand_service import demand_service

settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    demand_service.load_or_train_model()
    logger.info("Uber Ops AI Backend initialized (DB + ML model ready).")
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Agentic AI-powered NYC Ride-Hailing Operations Backend",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")] if settings.cors_origins != "*" else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def correlation_id_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    token = request_id_ctx.set(req_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response
    finally:
        request_id_ctx.reset(token)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url.path}: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "request_id": request_id_ctx.get("-"),
        },
    )


# Mount modular v1 & monitoring routers
app.include_router(monitoring.router)
app.include_router(predictions.router)
app.include_router(fleet.router)
app.include_router(analytics.router)
app.include_router(rag.router)
app.include_router(agent.router)


# -------------------- BACKWARD-COMPATIBLE LEGACY ENDPOINTS --------------------

class LegacyPredictionRequest(BaseModel):
    location_id: int
    hour: int
    traffic: float
    weather: str
    events: int
    day_of_week: int = -1


class LegacyBatchPredictionRequest(BaseModel):
    items: List[LegacyPredictionRequest]


@app.get("/")
def legacy_health_check():
    """Backward-compatible root health check."""
    return {"status": "active", "model_loaded": demand_service.is_model_loaded}


@app.post("/predict")
def legacy_predict_demand(request: LegacyPredictionRequest):
    """Backward-compatible single-zone prediction endpoint."""
    try:
        res = demand_service.predict_zone(
            location_id=request.location_id,
            hour=request.hour,
            traffic=request.traffic,
            weather=request.weather,
            events=request.events,
            day_of_week=request.day_of_week,
        )
        return {"prediction": res["prediction"]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")


@app.post("/predict/batch")
def legacy_predict_batch(request: LegacyBatchPredictionRequest):
    """Backward-compatible batch prediction endpoint."""
    try:
        preds = demand_service.predict_batch([item.model_dump() for item in request.items])
        return {"predictions": preds}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {exc}")
