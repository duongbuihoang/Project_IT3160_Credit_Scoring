"""FastAPI inference service for Credit Scoring."""

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from typing import Literal, Optional

import dill
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import shap

from preprocessing import API_TO_COL, LABELS_VI, prepare, transform_only

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "outputs/credit_model.pkl"))
SUMMARY_PATH = Path(os.environ.get("SUMMARY_PATH", "outputs/summary.json"))
INDEX_PATH = Path("static/index.html")

state: dict = {}


def _load_bundle(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at '{path}'. Download credit_model.pkl from Colab into '{path}'."
        )
    try:
        with path.open("rb") as f:
            return dill.load(f)
    except Exception:
        return joblib.load(path)


def _shap_matrix(explainer, Xt: pd.DataFrame) -> np.ndarray:
    sv = explainer.shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv


@asynccontextmanager
async def lifespan(_app: FastAPI):
    bundle = _load_bundle(MODEL_PATH)
    pipeline = bundle["pipeline"]
    clf = pipeline.steps[-1][1]

    state["pipeline"] = pipeline
    state["calibrator"] = bundle["calibrator"]
    state["model_name"] = bundle.get("model_name", "unknown")
    state["t_approve"] = float(bundle["t_approve"])
    state["t_reject"] = float(bundle["t_reject"])
    state["features"] = list(bundle["features"])
    state["explainer"] = shap.TreeExplainer(clf) if hasattr(clf, "get_booster") or hasattr(clf, "tree_") or hasattr(clf, "estimators_") else None
    yield
    state.clear()


app = FastAPI(
    title="Credit Scoring API",
    description="Predict probability of default (PD), lending decision, and top risk factors.",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = os.environ.get("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cors_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CreditApplication(BaseModel):
    age: int = Field(..., ge=18, le=120, examples=[45])
    monthlyIncome: Optional[float] = Field(None, ge=0, examples=[8500])
    debtRatio: float = Field(..., ge=0, examples=[0.35])
    revolvingUtilization: float = Field(..., ge=0, examples=[0.72])
    numberOfDependents: Optional[int] = Field(None, ge=0, examples=[2])
    numberOfOpenCreditLines: int = Field(..., ge=0, examples=[9])
    numberRealEstateLoans: int = Field(..., ge=0, examples=[1])
    times30to59DaysLate: int = Field(..., ge=0, examples=[1])
    times60to89DaysLate: int = Field(..., ge=0, examples=[0])
    times90DaysLate: int = Field(..., ge=0, examples=[0])


class PredictionResponse(BaseModel):
    probabilityOfDefault: float
    decision: Literal["APPROVE", "REVIEW", "REJECT"]
    topReasons: list[str]


@app.get("/", include_in_schema=False)
def index():
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="Web UI not found.")
    return FileResponse(INDEX_PATH)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "modelName": state.get("model_name"),
        "tApprove": state.get("t_approve"),
        "tReject": state.get("t_reject"),
    }


@app.get("/summary")
def summary():
    if not SUMMARY_PATH.exists():
        raise HTTPException(status_code=404, detail=f"Summary file not found at '{SUMMARY_PATH}'.")
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CreditApplication):
    pipeline = state["pipeline"]
    calibrator = state["calibrator"]
    features = state["features"]
    t_approve = state["t_approve"]
    t_reject = state["t_reject"]
    explainer = state.get("explainer")

    row = {API_TO_COL[k]: v for k, v in payload.model_dump().items() if k in API_TO_COL}
    raw = prepare(pd.DataFrame([row], columns=list(API_TO_COL.values())))

    raw_prob = pipeline.predict_proba(raw)[:, 1]
    pd_value = float(calibrator.predict(raw_prob)[0])

    if pd_value < t_approve:
        decision = "APPROVE"
    elif pd_value < t_reject:
        decision = "REVIEW"
    else:
        decision = "REJECT"

    reasons: list[str] = []
    if explainer is not None:
        Xt = transform_only(pipeline, raw, features)
        sv = _shap_matrix(explainer, Xt)[0]
        shown = pipeline.named_steps["clean"].transform(raw).iloc[0]
        top_idx = [i for i in np.argsort(-sv)[:3] if sv[i] > 0]
        reasons = [
            f"{LABELS_VI.get(features[i], features[i])}: {round(float(shown[features[i]]), 2):g}"
            for i in top_idx
        ]

    return PredictionResponse(
        probabilityOfDefault=round(pd_value, 4),
        decision=decision,
        topReasons=reasons or ["Không có yếu tố rủi ro nổi bật"],
    )
