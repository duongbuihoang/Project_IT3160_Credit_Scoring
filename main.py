"""FastAPI inference service for Credit Scoring with SQLite history & model comparison."""

from contextlib import asynccontextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
from typing import Literal, Optional

import dill
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import shap
from sklearn.preprocessing import StandardScaler

from preprocessing import API_TO_COL, LABELS_VI, prepare, transform_only

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "outputs/credit_model.pkl"))
SUMMARY_PATH = Path(os.environ.get("SUMMARY_PATH", "outputs/summary.json"))
COMPARISON_PATH = Path(os.environ.get("COMPARISON_PATH", "outputs/model_comparison.json"))
HISTORY_DB_PATH = Path(os.environ.get("HISTORY_DB_PATH", "outputs/history.db"))
INDEX_PATH = Path("static/index.html")

state: dict = {}


def _init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scoring_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                model_name TEXT NOT NULL,
                age INTEGER NOT NULL,
                monthly_income REAL,
                debt_ratio REAL NOT NULL,
                revolving_utilization REAL NOT NULL,
                total_past_due INTEGER NOT NULL,
                probability_of_default REAL NOT NULL,
                decision TEXT NOT NULL,
                top_reasons TEXT NOT NULL,
                review_status TEXT NOT NULL DEFAULT 'AUTO_DECIDED',
                reviewed_by TEXT,
                review_note TEXT,
                reviewed_at TEXT
            )
            """
        )
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(scoring_history)").fetchall()
        }
        migrations = [
            ("review_status", "TEXT NOT NULL DEFAULT 'AUTO_DECIDED'"),
            ("reviewed_by", "TEXT"),
            ("review_note", "TEXT"),
            ("reviewed_at", "TEXT"),
        ]
        for col_name, col_def in migrations:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE scoring_history ADD COLUMN {col_name} {col_def}")
        conn.commit()


def _load_bundle(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at '{path}'. Run 'python train.py' first."
        )
    try:
        with path.open("rb") as f:
            return dill.load(f)
    except Exception:
        return joblib.load(path)


EXPLAIN_NOTES = {
    "ensemble": "TreeSHAP xấp xỉ: chỉ giải thích thành phần XGBoost bên trong ensemble, không phải toàn bộ ensemble.",
    "tree": "TreeSHAP chính xác cho mô hình cây.",
    "linear": "Đóng góp tuyến tính w_j * z_j so với mốc chuẩn hóa z = 0 (tương đương LinearSHAP interventional khi giả định đặc trưng độc lập).",
    None: "Không có giải thích cho mô hình này.",
}


def _build_explainer(pipeline):
    """Return (kind, explainer, note_key)."""
    clf = pipeline.steps[-1][1]
    # Ensembles (StackingClassifier / UncertaintyHybridEstimator): approximate with the XGBoost member.
    if hasattr(clf, "named_estimators_") and "xgb" in clf.named_estimators_:
        xgb_member = clf.named_estimators_["xgb"]
        xgb_tree = xgb_member.named_steps["est"] if hasattr(xgb_member, "named_steps") else xgb_member
        return ("tree", shap.TreeExplainer(xgb_tree), "ensemble")
    if hasattr(clf, "get_booster") or hasattr(clf, "booster_") or hasattr(clf, "tree_") or hasattr(clf, "estimators_") or clf.__class__.__name__ == "CatBoostClassifier":
        return ("tree", shap.TreeExplainer(clf), "tree")
    if hasattr(clf, "coef_"):
        return ("linear", clf, "linear")
    return (None, None, None)


def _display_frame(pipeline, raw: pd.DataFrame) -> pd.DataFrame:
    """Human-readable feature values: run preprocessing steps but skip scaling (and SMOTE)."""
    clf = pipeline.steps[-1][1]
    if hasattr(clf, "prep_"):
        return pd.DataFrame(clf.prep_.transform(raw))
    if hasattr(clf, "named_estimators_") and "xgb" in clf.named_estimators_:
        xgb_member = clf.named_estimators_["xgb"]
        if hasattr(xgb_member, "named_steps") and "clean" in xgb_member.named_steps:
            return pd.DataFrame(xgb_member.named_steps["clean"].transform(raw))
    Xd = raw
    for _, step in pipeline.steps[:-1]:
        if isinstance(step, StandardScaler) or not hasattr(step, "transform"):
            continue
        Xd = step.transform(Xd)
    return pd.DataFrame(Xd)


def _shap_values_for_row(explainer_entry, Xt: pd.DataFrame) -> Optional[np.ndarray]:
    kind, obj = explainer_entry[0], explainer_entry[1]
    if kind == "tree":
        sv = obj.shap_values(Xt)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        return sv[0]
    if kind == "linear":
        # Linear contribution approximation on standardized features.
        return np.asarray(obj.coef_[0]) * np.asarray(Xt)[0]
    return None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _init_db(HISTORY_DB_PATH)
    bundle = _load_bundle(MODEL_PATH)

    default_name = bundle.get("model_name", "XGBoost")
    models_map = bundle.get("models")
    if not models_map:
        models_map = {
            default_name: {
                "pipeline": bundle["pipeline"],
                "calibrator": bundle["calibrator"],
                "t_approve": float(bundle["t_approve"]),
                "t_reject": float(bundle["t_reject"]),
            }
        }

    explainers = {name: _build_explainer(entry["pipeline"]) for name, entry in models_map.items()}

    state["default_model"] = default_name
    state["models"] = models_map
    state["explainers"] = explainers
    state["features"] = list(bundle["features"])
    yield
    state.clear()


app = FastAPI(
    title="Credit Scoring API",
    description="Predict probability of default (PD), compare 2026 SOTA vs baselines, and store scoring history.",
    version="2.0.0",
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
    modelName: Optional[str] = Field(None, description="Optional model name to score with.")


class PredictionResponse(BaseModel):
    id: int
    modelName: str
    probabilityOfDefault: float
    decision: Literal["APPROVE", "REVIEW", "REJECT"]
    reviewStatus: str
    topReasons: list[str]
    explanationMethod: str


class ReviewDecisionRequest(BaseModel):
    action: Literal["APPROVED_MANUAL", "REJECTED_MANUAL"]
    reviewedBy: str = Field("Cán bộ tín dụng", min_length=1, max_length=80)
    note: Optional[str] = Field("", max_length=300)


@app.get("/", include_in_schema=False)
def index():
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="Web UI not found.")
    return FileResponse(INDEX_PATH)


@app.get("/health")
def health():
    default_name = state.get("default_model")
    default_entry = state.get("models", {}).get(default_name, {})
    return {
        "status": "ok",
        "modelName": default_name,
        "availableModels": list(state.get("models", {}).keys()),
        "tApprove": default_entry.get("t_approve"),
        "tReject": default_entry.get("t_reject"),
    }


@app.get("/summary")
def summary():
    if not SUMMARY_PATH.exists():
        raise HTTPException(status_code=404, detail=f"Summary file not found at '{SUMMARY_PATH}'.")
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


@app.get("/comparison")
def comparison():
    if not COMPARISON_PATH.exists():
        raise HTTPException(status_code=404, detail=f"Comparison file not found at '{COMPARISON_PATH}'.")
    return json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))


def _row_to_dict(r: sqlite3.Row) -> dict:
    return {
        "id": r["id"],
        "createdAt": r["created_at"],
        "modelName": r["model_name"],
        "age": r["age"],
        "monthlyIncome": r["monthly_income"],
        "debtRatio": r["debt_ratio"],
        "revolvingUtilization": r["revolving_utilization"],
        "totalPastDue": r["total_past_due"],
        "probabilityOfDefault": r["probability_of_default"],
        "decision": r["decision"],
        "topReasons": json.loads(r["top_reasons"]),
        "reviewStatus": r["review_status"],
        "reviewedBy": r["reviewed_by"],
        "reviewNote": r["review_note"],
        "reviewedAt": r["reviewed_at"],
    }


@app.get("/history")
def get_history(limit: int = Query(20, ge=1, le=100)):
    with sqlite3.connect(HISTORY_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM scoring_history ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


@app.get("/reviews")
def get_pending_reviews():
    with sqlite3.connect(HISTORY_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM scoring_history WHERE review_status = 'PENDING_REVIEW' ORDER BY id DESC"
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


@app.post("/reviews/{record_id}")
def submit_review(record_id: int, body: ReviewDecisionRequest):
    reviewed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(HISTORY_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        existing = conn.execute(
            "SELECT id, review_status FROM scoring_history WHERE id = ?",
            (record_id,),
        ).fetchone()
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Record #{record_id} not found.")
        conn.execute(
            """
            UPDATE scoring_history
            SET review_status = ?, reviewed_by = ?, review_note = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (body.action, body.reviewedBy.strip(), (body.note or "").strip(), reviewed_at, record_id),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM scoring_history WHERE id = ?", (record_id,)).fetchone()
    return _row_to_dict(updated)


@app.delete("/history")
def clear_history():
    with sqlite3.connect(HISTORY_DB_PATH) as conn:
        conn.execute("DELETE FROM scoring_history")
        conn.commit()
    return {"status": "cleared"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CreditApplication):
    models_map = state["models"]
    selected_name = payload.modelName or state["default_model"]
    if selected_name not in models_map:
        raise HTTPException(status_code=400, detail=f"Unknown model '{selected_name}'.")

    entry = models_map[selected_name]
    pipeline = entry["pipeline"]
    calibrator = entry["calibrator"]
    t_approve = float(entry["t_approve"])
    t_reject = float(entry["t_reject"])
    features = state["features"]
    explainer_entry = state["explainers"].get(selected_name, (None, None, None))

    data = payload.model_dump()
    row = {API_TO_COL[k]: v for k, v in data.items() if k in API_TO_COL}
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
    Xt = transform_only(pipeline, raw, features)
    sv = _shap_values_for_row(explainer_entry, Xt)
    if sv is not None:
        xt_cols = list(Xt.columns)
        shown_row = _display_frame(pipeline, raw).iloc[0]  # original (unscaled) values for display
        top_idx = [i for i in np.argsort(-sv)[:3] if sv[i] > 0]
        reasons = [
            f"{LABELS_VI.get(xt_cols[i], xt_cols[i])}: {round(float(shown_row[xt_cols[i]]), 2):g}"
            for i in top_idx
        ]

    final_reasons = reasons or ["Không có yếu tố rủi ro nổi bật"]
    pd_rounded = round(pd_value, 4)
    total_past_due = (
        payload.times30to59DaysLate + payload.times60to89DaysLate + payload.times90DaysLate
    )
    review_status = "PENDING_REVIEW" if decision == "REVIEW" else "AUTO_DECIDED"

    with sqlite3.connect(HISTORY_DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO scoring_history (
                created_at, model_name, age, monthly_income, debt_ratio,
                revolving_utilization, total_past_due, probability_of_default,
                decision, top_reasons, review_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                selected_name,
                payload.age,
                payload.monthlyIncome,
                payload.debtRatio,
                payload.revolvingUtilization,
                total_past_due,
                pd_rounded,
                decision,
                json.dumps(final_reasons, ensure_ascii=False),
                review_status,
            ),
        )
        record_id = int(cur.lastrowid)
        conn.commit()

    return PredictionResponse(
        id=record_id,
        modelName=selected_name,
        probabilityOfDefault=pd_rounded,
        decision=decision,
        reviewStatus=review_status,
        topReasons=final_reasons,
        explanationMethod=EXPLAIN_NOTES[explainer_entry[2]],
    )
