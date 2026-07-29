"""
backend/main.py
-----------------
FastAPI application entry point for the AntiG AI Forensic Platform.

Routers:
  /forensics  — log file upload + forensic analysis
  /threat     — XGBoost threat detection + alert management
"""

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# ── Make project root importable so backend can reach inference.py ────────────
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from backend.config import APP_TITLE, APP_DESCRIPTION, APP_VERSION, CORS_ALLOW_ORIGINS
from backend.routers.forensic_router import router as forensic_router
from backend.routers.threat_router   import router as threat_router
from backend.routers.traffic_router  import router as traffic_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("antigravity.main")


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan — pre-warm ML models at startup
# ─────────────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load XGBoost + anomaly models when the server starts."""
    try:
        from backend.services.ml_service import load_models
        logger.info("Pre-warming ML models …")
        load_models()
        logger.info("ML models ready.")
    except Exception as exc:
        logger.warning(f"Could not pre-warm models at startup: {exc}")
    yield
    logger.info("AntiG backend shutting down.")


# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(forensic_router)
app.include_router(threat_router)
app.include_router(traffic_router)


# ─────────────────────────────────────────────────────────────────────────────
# Root health-check
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
async def root():
    return {
        "status" : "online",
        "service": APP_TITLE,
        "version": APP_VERSION,
        "docs"   : "/docs",
        "endpoints": {
            "forensic_analysis" : "POST /forensics/analyze",
            "threat_analyze_json": "POST /threat/analyze",
            "threat_analyze_csv" : "POST /threat/analyze/upload",
            "pcap_analyze"       : "POST /traffic/analyze-pcap",
            "alerts"            : "GET  /threat/alerts",
            "model_info"        : "GET  /threat/model/info",
        },
    }


@app.get("/health", tags=["Health"])
async def health():
    """Lightweight liveness probe."""
    try:
        from backend.services.ml_service import get_model_info
        info = get_model_info()
        return {"status": "healthy", "model_engine": info.get("engine", "unknown")}
    except Exception as exc:
        return {"status": "degraded", "error": str(exc)}