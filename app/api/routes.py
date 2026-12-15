"""FastAPI route definitions for Credit Scoring Web UI, prediction, history, and REVIEW workflow."""

import json

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from app import config
from app.database import (
    delete_all_history,
    fetch_history,
    fetch_pending_reviews,
    insert_scoring_record,
    update_review_decision,
)
from app.ml.service import CreditScoringService
from app.schemas import CreditApplication, PredictionResponse, ReviewDecisionRequest

router = APIRouter()


def _get_service(request: Request) -> CreditScoringService:
    return request.app.state.scoring_service


@router.get("/", include_in_schema=False)
def index():
    if not config.INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="Web UI not found.")
    return FileResponse(config.INDEX_PATH)


@router.get("/health", tags=["System"])
def health(request: Request):
    svc = _get_service(request)
    default_entry = svc.models.get(svc.default_model, {})
    return {
        "status": "ok",
        "modelName": svc.default_model,
        "availableModels": svc.available_models,
        "tApprove": default_entry.get("t_approve"),
        "tReject": default_entry.get("t_reject"),
    }


@router.get("/summary", tags=["Benchmarks"])
def summary():
    if not config.SUMMARY_PATH.exists():
        raise HTTPException(
            status_code=404, detail=f"Summary file not found at '{config.SUMMARY_PATH}'."
        )
    return json.loads(config.SUMMARY_PATH.read_text(encoding="utf-8"))


@router.get("/comparison", tags=["Benchmarks"])
def comparison():
    if not config.COMPARISON_PATH.exists():
        raise HTTPException(
            status_code=404, detail=f"Comparison file not found at '{config.COMPARISON_PATH}'."
        )
    return json.loads(config.COMPARISON_PATH.read_text(encoding="utf-8"))


@router.get("/history", tags=["Audit & Review"])
def get_history(limit: int = Query(20, ge=1, le=100)):
    return fetch_history(config.HISTORY_DB_PATH, limit=limit)


@router.delete("/history", tags=["Audit & Review"])
def clear_history():
    delete_all_history(config.HISTORY_DB_PATH)
    return {"status": "cleared"}


@router.get("/reviews", tags=["Audit & Review"])
def get_pending_reviews():
    return fetch_pending_reviews(config.HISTORY_DB_PATH)


@router.post("/reviews/{record_id}", tags=["Audit & Review"])
def submit_review(record_id: int, body: ReviewDecisionRequest):
    updated = update_review_decision(
        config.HISTORY_DB_PATH,
        record_id=record_id,
        action=body.action,
        reviewed_by=body.reviewedBy,
        note=body.note or "",
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Record #{record_id} not found.")
    return updated


@router.post("/predict", response_model=PredictionResponse, tags=["Scoring"])
def predict(payload: CreditApplication, request: Request):
    svc = _get_service(request)
    try:
        result = svc.score(payload.model_dump(), model_name=payload.modelName)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=exc.args[0]) from exc

    total_past_due = (
        payload.times30to59DaysLate + payload.times60to89DaysLate + payload.times90DaysLate
    )
    record_id = insert_scoring_record(
        config.HISTORY_DB_PATH,
        model_name=result["model_name"],
        age=payload.age,
        monthly_income=payload.monthlyIncome,
        debt_ratio=payload.debtRatio,
        revolving_utilization=payload.revolvingUtilization,
        total_past_due=total_past_due,
        probability_of_default=result["probability_of_default"],
        decision=result["decision"],
        top_reasons=result["top_reasons"],
        review_status=result["review_status"],
    )

    return PredictionResponse(
        id=record_id,
        modelName=result["model_name"],
        probabilityOfDefault=result["probability_of_default"],
        decision=result["decision"],
        reviewStatus=result["review_status"],
        topReasons=result["top_reasons"],
        explanationMethod=result["explanation_method"],
    )
