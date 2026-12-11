"""Train baseline and recent 2026 SOTA models, benchmark on Test, and save bundle."""

import json
from pathlib import Path
import time
import zipfile

from catboost import CatBoostClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from preprocessing import CleanTransformer, DomainFeatureTransformer, UncertaintyHybridEstimator, prepare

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


def build_models() -> list[dict]:
    xgb_clf = XGBClassifier(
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
    )
    lgbm_clf = LGBMClassifier(
        n_estimators=600,
        learning_rate=0.02,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    )
    cat_clf = CatBoostClassifier(
        iterations=600,
        learning_rate=0.03,
        depth=6,
        random_seed=SEED,
        verbose=0,
    )
    stack_clf = StackingClassifier(
        estimators=[
            ("xgb", XGBClassifier(
                n_estimators=400, learning_rate=0.03, max_depth=5, min_child_weight=5,
                subsample=0.8, colsample_bytree=0.6, eval_metric="aucpr",
                tree_method="hist", n_jobs=-1, random_state=SEED,
            )),
            ("lgbm", LGBMClassifier(
                n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                n_jobs=-1, random_state=SEED, verbose=-1,
            )),
            ("cat", CatBoostClassifier(
                iterations=400, learning_rate=0.04, depth=6, random_seed=SEED, verbose=0,
            )),
        ],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=3,
        n_jobs=1,
    )

    return [
        {
            "name": "Logistic Regression (Baseline)",
            "category": "Baseline",
            "pipe": ImbPipeline([("clean", CleanTransformer()), ("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]),
        },
        {
            "name": "Decision Tree (Baseline)",
            "category": "Baseline",
            "pipe": ImbPipeline([("clean", CleanTransformer()), ("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=100, class_weight="balanced", random_state=SEED))]),
        },
        {
            "name": "Random Forest (Baseline)",
            "category": "Baseline",
            "pipe": ImbPipeline([("clean", CleanTransformer()), ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=20, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))]),
        },
        {
            "name": "XGBoost (Tuned)",
            "category": "GBDT",
            "pipe": ImbPipeline([("clean", CleanTransformer()), ("clf", xgb_clf)]),
        },
        {
            "name": "LightGBM (2026 Benchmark)",
            "category": "2026 SOTA",
            "pipe": ImbPipeline([("clean", CleanTransformer()), ("clf", lgbm_clf)]),
        },
        {
            "name": "CatBoost (2026 Benchmark)",
            "category": "2026 SOTA",
            "pipe": ImbPipeline([("clean", CleanTransformer()), ("clf", cat_clf)]),
        },
        {
            "name": "Stacking Ensemble (XGB+LGBM+Cat)",
            "category": "2026 Hybrid",
            "pipe": ImbPipeline([("clean", CleanTransformer()), ("clf", stack_clf)]),
        },
        {
            "name": "CreditHybridNet (Custom Proposed)",
            "category": "Custom 2026+",
            "pipe": ImbPipeline([
                ("clean", CleanTransformer()),
                ("domain", DomainFeatureTransformer()),
                ("clf", UncertaintyHybridEstimator(random_state=SEED)),
            ]),
        },
    ]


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

    yv = y_val.to_numpy()
    yt = y_test.to_numpy()
    features = CleanTransformer().fit(X_train).transform(X_train.head(5)).columns.tolist()

    thresholds = np.linspace(0.005, 0.5, 200)
    model_bundles = {}
    comparison_rows = []

    for spec in build_models():
        name = spec["name"]
        pipe = spec["pipe"]
        t0 = time.time()
        pipe.fit(X_train, y_train)
        train_sec = round(time.time() - t0, 1)

        p_val_raw = pipe.predict_proba(X_val)[:, 1]
        val_pr_auc = float(average_precision_score(yv, p_val_raw))
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_val_raw, yv)
        p_val = iso.predict(p_val_raw)

        costs = np.array([total_cost(yv, p_val, t) for t in thresholds])
        t_approve = float(thresholds[costs.argmin()])
        t_reject = min(t_approve * REVIEW_BAND, 0.99)

        p_test_raw = pipe.predict_proba(X_test)[:, 1]
        p_test = iso.predict(p_test_raw)
        pred_reject = p_test >= t_approve
        tn, fp, fn, tp = confusion_matrix(yt, pred_reject).ravel()
        cost_test = int(total_cost(yt, p_test, t_approve))

        row = {
            "model": name,
            "category": spec["category"],
            "val_pr_auc": round(val_pr_auc, 4),
            "roc_auc": round(float(roc_auc_score(yt, p_test_raw)), 4),
            "pr_auc": round(float(average_precision_score(yt, p_test_raw)), 4),
            "ks": round(ks_stat(yt, p_test_raw), 4),
            "recall_at_20": round(recall_at_top(yt, p_test_raw, 0.2), 4),
            "recall_at_threshold": round(float(tp / (tp + fn)), 4),
            "precision_at_threshold": round(float(tp / (tp + fp)) if (tp + fp) else 0.0, 4),
            "cost": cost_test,
            "train_sec": train_sec,
            "t_approve": round(t_approve, 4),
            "t_reject": round(t_reject, 4),
        }
        comparison_rows.append(row)
        model_bundles[name] = {
            "pipeline": pipe,
            "calibrator": iso,
            "t_approve": t_approve,
            "t_reject": t_reject,
        }
        print(
            f"  {name:35s} | ROC-AUC={row['roc_auc']:.4f} | PR-AUC={row['pr_auc']:.4f} "
            f"| KS={row['ks']:.4f} | Cost={cost_test:,} ({train_sec}s)"
        )

    comparison_rows.sort(key=lambda r: r["pr_auc"], reverse=True)
    best_row = max(comparison_rows, key=lambda r: r["val_pr_auc"])
    best_name = best_row["model"]
    best_bundle = model_bundles[best_name]

    cost_approve_all = int(yt.sum()) * COST_FN
    cost_reject_all = int((yt == 0).sum()) * COST_FP

    summary = {
        "best_model": best_name,
        "test_metrics": {
            "ROC-AUC": best_row["roc_auc"],
            "PR-AUC": best_row["pr_auc"],
            "KS": best_row["ks"],
            "Recall@20%": best_row["recall_at_20"],
        },
        "threshold": {
            "t_approve": best_row["t_approve"],
            "t_reject": best_row["t_reject"],
        },
        "recall_at_threshold": best_row["recall_at_threshold"],
        "precision_at_threshold": best_row["precision_at_threshold"],
        "cost": {
            "model": best_row["cost"],
            "approve_all": cost_approve_all,
            "reject_all": cost_reject_all,
        },
    }

    comparison_payload = {
        "best_model": best_name,
        "baselines_cost": {
            "approve_all": cost_approve_all,
            "reject_all": cost_reject_all,
        },
        "references": [
            {
                "title": "Tabular Foundation Models for Credit Risk Prediction: A Dedicated Review and Empirical Comparison",
                "venue": "arXiv:2605.18147 (May 2026)",
                "note": "Đối chứng LightGBM, CatBoost, XGBoost và Tabular Foundation Models cho bài toán PD/LGD.",
            },
            {
                "title": "Advanced User Credit Risk Prediction Model using LightGBM, XGBoost and Tabnet with SMOTEENN",
                "venue": "arXiv:2408.03497",
                "note": "Kết hợp LightGBM, XGBoost và kiến trúc lai cho dữ liệu mất cân bằng tín dụng.",
            },
        ],
        "models": comparison_rows,
    }

    joblib.dump({
        "pipeline": best_bundle["pipeline"],
        "calibrator": best_bundle["calibrator"],
        "model_name": best_name,
        "t_approve": best_bundle["t_approve"],
        "t_reject": best_bundle["t_reject"],
        "features": features,
        "models": model_bundles,
    }, OUT_DIR / "credit_model.pkl", compress=3)

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "model_comparison.json").write_text(
        json.dumps(comparison_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nBest model (by Val PR-AUC): {best_name}")
    print("Saved outputs/credit_model.pkl, outputs/summary.json, outputs/model_comparison.json")


if __name__ == "__main__":
    main()
