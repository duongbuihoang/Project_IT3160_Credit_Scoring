"""SHAP explainability and human-readable feature attribution utilities."""

from typing import Optional

import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import StandardScaler

from app.ml.preprocessing import LABELS_VI, transform_only

EXPLAIN_NOTES = {
    "ensemble": "TreeSHAP xấp xỉ: chỉ giải thích thành phần XGBoost bên trong ensemble, không phải toàn bộ ensemble.",
    "tree": "TreeSHAP chính xác cho mô hình cây.",
    "linear": "Đóng góp tuyến tính w_j * z_j so với mốc chuẩn hóa z = 0 (tương đương LinearSHAP interventional khi giả định đặc trưng độc lập).",
    None: "Không có giải thích cho mô hình này.",
}


def build_explainer(pipeline) -> tuple:
    """Return (kind, explainer_obj, note_key) for a fitted pipeline."""
    clf = pipeline.steps[-1][1]
    if hasattr(clf, "named_estimators_") and "xgb" in clf.named_estimators_:
        xgb_member = clf.named_estimators_["xgb"]
        xgb_tree = xgb_member.named_steps["est"] if hasattr(xgb_member, "named_steps") else xgb_member
        return ("tree", shap.TreeExplainer(xgb_tree), "ensemble")
    if (
        hasattr(clf, "get_booster")
        or hasattr(clf, "booster_")
        or hasattr(clf, "tree_")
        or hasattr(clf, "estimators_")
        or clf.__class__.__name__ == "CatBoostClassifier"
    ):
        return ("tree", shap.TreeExplainer(clf), "tree")
    if hasattr(clf, "coef_"):
        return ("linear", clf, "linear")
    return (None, None, None)


def display_frame(pipeline, raw: pd.DataFrame) -> pd.DataFrame:
    """Return unscaled preprocessed feature values for human-readable display."""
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


def shap_values_for_row(explainer_entry: tuple, Xt: pd.DataFrame) -> Optional[np.ndarray]:
    """Compute per-feature risk contributions for a single transformed row."""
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
        return np.asarray(obj.coef_[0]) * np.asarray(Xt)[0]
    return None


def explain_top_reasons(
    pipeline,
    explainer_entry: tuple,
    raw: pd.DataFrame,
    features: list[str],
    top_k: int = 3,
) -> tuple[list[str], str]:
    """Return (top_reasons_vi, explanation_method_note) for a single raw input row."""
    Xt = transform_only(pipeline, raw, features)
    sv = shap_values_for_row(explainer_entry, Xt)
    reasons: list[str] = []
    if sv is not None:
        xt_cols = list(Xt.columns)
        shown_row = display_frame(pipeline, raw).iloc[0]
        top_idx = [i for i in np.argsort(-sv)[:top_k] if sv[i] > 0]
        reasons = [
            f"{LABELS_VI.get(xt_cols[i], xt_cols[i])}: {round(float(shown_row[xt_cols[i]]), 2):g}"
            for i in top_idx
        ]
    final_reasons = reasons or ["Không có yếu tố rủi ro nổi bật"]
    note = EXPLAIN_NOTES[explainer_entry[2]]
    return final_reasons, note
