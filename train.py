"""Train the Credit Scoring model locally using preprocessing.py and save with joblib."""

import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from preprocessing import CleanTransformer, prepare

SEED = 42
TARGET = "SeriousDlqin2yrs"
COST_FN = 100
COST_FP = 5
REVIEW_BAND = 3

DATA_ZIP = Path("cs-training.csv.zip")
DATA_CSV = Path("cs-training.csv")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)


def load_dataset() -> pd.DataFrame:
    if not DATA_CSV.exists():
        if not DATA_ZIP.exists():
            raise FileNotFoundError("Neither cs-training.csv nor cs-training.csv.zip was found.")
        with zipfile.ZipFile(DATA_ZIP, "r") as zf:
            zf.extractall(".")
    df = pd.read_csv(DATA_CSV)
    return df.loc[:, ~df.columns.str.startswith("Unnamed")]


def ks_stat(y_true, p):
    fpr, tpr, _ = roc_curve(y_true, p)
    return float(np.max(tpr - fpr))


def recall_at_top(y_true, p, frac=0.2):
    k = int(len(p) * frac)
    return float(y_true[np.argsort(-p)[:k]].sum() / y_true.sum())


def total_cost(y_true, p, t):
    reject = p >= t
    fn = int(((~reject) & (y_true == 1)).sum())
    fp = int((reject & (y_true == 0)).sum())
    return fn * COST_FN + fp * COST_FP


def main():
    df = prepare(load_dataset(), drop_bad_rows=True)
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED
    )

    features = CleanTransformer().fit(X_train).transform(X_train.head(5)).columns.tolist()

    best_name = "XGBoost (không xử lý)"
    pipe = ImbPipeline([
        ("clean", CleanTransformer()),
        ("clf", XGBClassifier(
            n_estimators=600,
            learning_rate=0.02,
            max_depth=5,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.6,
            scale_pos_weight=1,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=SEED,
        )),
    ])

    print("Training XGBoost pipeline...")
    pipe.fit(X_train, y_train)

    yv = y_val.to_numpy()
    p_val_raw = pipe.predict_proba(X_val)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_val_raw, yv)
    p_val = iso.predict(p_val_raw)

    thresholds = np.linspace(0.005, 0.5, 200)
    costs = np.array([total_cost(yv, p_val, t) for t in thresholds])
    t_approve = float(thresholds[costs.argmin()])
    t_reject = min(t_approve * REVIEW_BAND, 0.99)

    yt = y_test.to_numpy()
    p_test_raw = pipe.predict_proba(X_test)[:, 1]
    p_test = iso.predict(p_test_raw)
    pred_reject = p_test >= t_approve
    tn, fp, fn, tp = confusion_matrix(yt, pred_reject).ravel()

    summary = {
        "best_model": best_name,
        "test_metrics": {
            "ROC-AUC": round(float(roc_auc_score(yt, p_test_raw)), 4),
            "PR-AUC": round(float(average_precision_score(yt, p_test_raw)), 4),
            "KS": round(ks_stat(yt, p_test_raw), 4),
            "Recall@20%": round(recall_at_top(yt, p_test_raw, 0.2), 4),
        },
        "threshold": {
            "t_approve": round(t_approve, 4),
            "t_reject": round(t_reject, 4),
        },
        "recall_at_threshold": round(float(tp / (tp + fn)), 4),
        "precision_at_threshold": round(float(tp / (tp + fp)) if (tp + fp) else 0.0, 4),
        "cost": {
            "model": int(total_cost(yt, p_test, t_approve)),
            "approve_all": int(yt.sum()) * COST_FN,
            "reject_all": int((yt == 0).sum()) * COST_FP,
        },
    }

    joblib.dump({
        "pipeline": pipe,
        "calibrator": iso,
        "model_name": best_name,
        "t_approve": t_approve,
        "t_reject": t_reject,
        "features": features,
    }, OUT_DIR / "credit_model.pkl")

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved outputs/credit_model.pkl and outputs/summary.json successfully!")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
