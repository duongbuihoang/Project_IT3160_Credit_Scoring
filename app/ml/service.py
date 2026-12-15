"""Model registry, bundle loading, calibrated PD prediction, and 3-zone decision logic."""

from pathlib import Path
import sys
from typing import Optional

import dill
import joblib
import pandas as pd

from app.ml import preprocessing as _preprocessing_module
from app.ml.explainer import build_explainer, explain_top_reasons
from app.ml.preprocessing import API_TO_COL, prepare

# Ensure legacy pickles referencing top-level 'preprocessing' resolve cleanly.
sys.modules.setdefault("preprocessing", _preprocessing_module)


def load_bundle(path: Path) -> dict:
    """Load serialized model bundle from disk via dill or joblib."""
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at '{path}'. Run 'python scripts/train.py' first."
        )
    try:
        with path.open("rb") as f:
            return dill.load(f)
    except Exception:
        return joblib.load(path)


class CreditScoringService:
    """Encapsulates loaded ML models, isotonic calibrators, thresholds, and SHAP explainers."""

    def __init__(self) -> None:
        self.default_model: str = "XGBoost"
        self.models: dict = {}
        self.explainers: dict = {}
        self.features: list[str] = []

    def load(self, model_path: Path) -> None:
        bundle = load_bundle(model_path)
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
        self.default_model = default_name
        self.models = models_map
        self.explainers = {
            name: build_explainer(entry["pipeline"]) for name, entry in models_map.items()
        }
        self.features = list(bundle["features"])

    def clear(self) -> None:
        self.models.clear()
        self.explainers.clear()
        self.features.clear()

    @property
    def available_models(self) -> list[str]:
        return list(self.models.keys())

    def score(self, payload_dict: dict, model_name: Optional[str] = None) -> dict:
        selected_name = model_name or self.default_model
        if selected_name not in self.models:
            raise KeyError(f"Unknown model '{selected_name}'.")

        entry = self.models[selected_name]
        pipeline = entry["pipeline"]
        calibrator = entry["calibrator"]
        t_approve = float(entry["t_approve"])
        t_reject = float(entry["t_reject"])
        explainer_entry = self.explainers.get(selected_name, (None, None, None))

        row = {API_TO_COL[k]: v for k, v in payload_dict.items() if k in API_TO_COL}
        raw = prepare(pd.DataFrame([row], columns=list(API_TO_COL.values())))

        raw_prob = pipeline.predict_proba(raw)[:, 1]
        pd_value = float(calibrator.predict(raw_prob)[0])

        if pd_value < t_approve:
            decision = "APPROVE"
        elif pd_value < t_reject:
            decision = "REVIEW"
        else:
            decision = "REJECT"

        top_reasons, explanation_method = explain_top_reasons(
            pipeline=pipeline,
            explainer_entry=explainer_entry,
            raw=raw,
            features=self.features,
        )

        return {
            "model_name": selected_name,
            "probability_of_default": round(pd_value, 4),
            "decision": decision,
            "review_status": "PENDING_REVIEW" if decision == "REVIEW" else "AUTO_DECIDED",
            "top_reasons": top_reasons,
            "explanation_method": explanation_method,
        }
