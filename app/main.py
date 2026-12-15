"""FastAPI application factory for Credit Scoring service."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__, config
from app.api.routes import router
from app.database import init_db
from app.ml.service import CreditScoringService


@asynccontextmanager
async def lifespan(application: FastAPI):
    init_db(config.HISTORY_DB_PATH)
    service = CreditScoringService()
    service.load(config.MODEL_PATH)
    application.state.scoring_service = service
    yield
    service.clear()


def create_app() -> FastAPI:
    application = FastAPI(
        title="Credit Scoring API",
        description=(
            "Predict probability of default (PD), explain decisions with SHAP, "
            "manage human-in-the-loop REVIEW queue, and benchmark 8 ML models."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=config.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(router)
    return application


app = create_app()
