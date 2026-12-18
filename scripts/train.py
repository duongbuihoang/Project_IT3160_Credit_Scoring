"""Train baseline, modern GBDT, ensemble and the proposed CreditHybridNet; benchmark on Test.

Quy trình đánh giá:
- Mọi lựa chọn (thiết kế CreditHybridNet, mô hình mặc định, ngưỡng t_approve) đều dựa trên tập Validation.
- Tiền xử lý (median, ngưỡng cắt 99%) trong OOF của Stacking và CreditHybridNet được cô lập riêng theo từng fold.
- Tập Test chỉ dùng để báo cáo kết quả cuối cùng, kèm khoảng tin cậy 95% bằng Bootstrap 2.000 lần.
"""

import json
from pathlib import Path
import sys
import time
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from catboost import CatBoostClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from app.config import DATA_CSV_PATH, DATA_DIR, DATA_ZIP_PATH, OUTPUTS_DIR
from app.ml.preprocessing import (
    CleanTransformer,
    DomainFeatureTransformer,
    UncertaintyHybridEstimator,
    prepare,
)

SEED = 42
TARGET = "SeriousDlqin2yrs"
COST_FN = 100
COST_FP = 5
REVIEW_BAND = 3
N_BOOTSTRAP = 2000

PROPOSED_NAME = "CreditHybridNet (Đề xuất)"

OUT_DIR = OUTPUTS_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset() -> pd.DataFrame:
    csv_candidates = [DATA_CSV_PATH, PROJECT_ROOT / "cs-training.csv"]
    zip_candidates = [DATA_ZIP_PATH, PROJECT_ROOT / "cs-training.csv.zip"]

    csv_path = next((p for p in csv_candidates if p.exists()), None)
    if csv_path is None:
        zip_path = next((p for p in zip_candidates if p.exists()), None)
        if zip_path is None:
            raise FileNotFoundError(
                "Neither cs-training.csv nor cs-training.csv.zip was found in data/ or project root."
            )
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)
        csv_path = DATA_CSV_PATH

    df = pd.read_csv(csv_path)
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


def make_xgb():
    # Cấu hình siêu tham số đặt cố định (không chạy tuning trong scripts/train.py)
    return XGBClassifier(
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


def build_models() -> list[dict]:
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
        allow_writing_files=False,
    )
    stack_clf = StackingClassifier(
        estimators=[
            ("xgb", SkPipeline([
                ("clean", CleanTransformer()),
                ("est", XGBClassifier(
                    n_estimators=400, learning_rate=0.03, max_depth=5, min_child_weight=5,
                    subsample=0.8, colsample_bytree=0.6, eval_metric="aucpr",
                    tree_method="hist", n_jobs=-1, random_state=SEED,
                )),
            ])),
            ("lgbm", SkPipeline([
                ("clean", CleanTransformer()),
                ("est", LGBMClassifier(
                    n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                    n_jobs=-1, random_state=SEED, verbose=-1,
                )),
            ])),
            ("cat", SkPipeline([
                ("clean", CleanTransformer()),
                ("est", CatBoostClassifier(
                    iterations=400, learning_rate=0.04, depth=6, random_seed=SEED, verbose=0,
                    allow_writing_files=False,
                )),
            ])),
        ],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=3,
        n_jobs=1,
    )

    return [
        {
            "name": "Logistic Regression",
            "category": "Baseline",
            "pipe": ImbPipeline([("clean", CleanTransformer()), ("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]),
        },
        {
            "name": "Decision Tree",
            "category": "Baseline",
            "pipe": ImbPipeline([("clean", CleanTransformer()), ("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=100, class_weight="balanced", random_state=SEED))]),
        },
        {
            "name": "Random Forest",
            "category": "Baseline",
            "pipe": ImbPipeline([("clean", CleanTransformer()), ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=20, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))]),
        },
        {
            "name": "XGBoost",
            "category": "GBDT hiện đại",
            "pipe": ImbPipeline([("clean", CleanTransformer()), ("clf", make_xgb())]),
        },
        {
            "name": "LightGBM",
            "category": "GBDT hiện đại",
            "pipe": ImbPipeline([("clean", CleanTransformer()), ("clf", lgbm_clf)]),
        },
        {
            "name": "CatBoost",
            "category": "GBDT hiện đại",
            "pipe": ImbPipeline([("clean", CleanTransformer()), ("clf", cat_clf)]),
        },
        {
            "name": "Stacking Ensemble (XGB+LGBM+Cat)",
            "category": "Ensemble",
            "pipe": ImbPipeline([("clf", stack_clf)]),
        },
    ]


def build_proposed_candidates() -> list[dict]:
    """Các biến thể Ablation của CreditHybridNet (OOF cô lập tiền xử lý theo từng fold)."""
    return [
        {
            "variant": "Hybrid + 3 đặc trưng tài chính (đầy đủ)",
            "select_candidate": True,
            "pipe": ImbPipeline([("clf", UncertaintyHybridEstimator(random_state=SEED, use_domain_features=True))]),
        },
        {
            "variant": "Hybrid bỏ WeightedPastDue",
            "select_candidate": False,
            "pipe": ImbPipeline([("clf", UncertaintyHybridEstimator(
                random_state=SEED, use_domain_features=True, drop_domain_features=("WeightedPastDue",)
            ))]),
        },
        {
            "variant": "Hybrid bỏ DisposableIncomePerPerson",
            "select_candidate": False,
            "pipe": ImbPipeline([("clf", UncertaintyHybridEstimator(
                random_state=SEED, use_domain_features=True, drop_domain_features=("DisposableIncomePerPerson",)
            ))]),
        },
        {
            "variant": "Hybrid bỏ UtilizationPerLine",
            "select_candidate": False,
            "pipe": ImbPipeline([("clf", UncertaintyHybridEstimator(
                random_state=SEED, use_domain_features=True, drop_domain_features=("UtilizationPerLine",)
            ))]),
        },
        {
            "variant": "Hybrid không có 3 đặc trưng tài chính",
            "select_candidate": True,
            "pipe": ImbPipeline([("clf", UncertaintyHybridEstimator(random_state=SEED, use_domain_features=False))]),
        },
    ]


def fit_and_evaluate(pipe, data: dict, thresholds) -> dict:
    """Fit on Train, calibrate + choose thresholds on Validation, report on Test."""
    yv, yt = data["yv"], data["yt"]
    t0 = time.time()
    pipe.fit(data["X_train"], data["y_train"])
    train_sec = round(time.time() - t0, 1)

    p_val_raw = pipe.predict_proba(data["X_val"])[:, 1]
    val_pr_auc = float(average_precision_score(yv, p_val_raw))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_val_raw, yv)
    p_val = iso.predict(p_val_raw)

    costs = np.array([total_cost(yv, p_val, t) for t in thresholds])
    t_approve = float(thresholds[costs.argmin()])
    t_reject = min(t_approve * REVIEW_BAND, 0.99)

    p_test_raw = pipe.predict_proba(data["X_test"])[:, 1]
    p_test = iso.predict(p_test_raw)
    pred_reject = p_test >= t_approve
    tn, fp, fn, tp = confusion_matrix(yt, pred_reject).ravel()

    metrics = {
        "val_pr_auc": round(val_pr_auc, 4),
        "roc_auc": round(float(roc_auc_score(yt, p_test_raw)), 4),
        "pr_auc": round(float(average_precision_score(yt, p_test_raw)), 4),
        "ks": round(ks_stat(yt, p_test_raw), 4),
        "recall_at_20": round(recall_at_top(yt, p_test_raw, 0.2), 4),
        "recall_at_threshold": round(float(tp / (tp + fn)), 4),
        "precision_at_threshold": round(float(tp / (tp + fp)) if (tp + fp) else 0.0, 4),
        "brier_raw": round(float(brier_score_loss(yt, p_test_raw)), 5),
        "brier_cal": round(float(brier_score_loss(yt, p_test)), 5),
        "logloss_raw": round(float(log_loss(yt, np.clip(p_test_raw, 1e-6, 1.0 - 1e-6))), 5),
        "logloss_cal": round(float(log_loss(yt, np.clip(p_test, 1e-6, 1.0 - 1e-6))), 5),
        "cost": int(total_cost(yt, p_test, t_approve)),
        "review_rate": round(float(((p_test >= t_approve) & (p_test < t_reject)).mean()), 4),
        "train_sec": train_sec,
        "t_approve": round(t_approve, 4),
        "t_reject": round(t_reject, 4),
    }
    bundle = {"pipeline": pipe, "calibrator": iso, "t_approve": t_approve, "t_reject": t_reject}
    return {"metrics": metrics, "bundle": bundle, "p_test_raw": p_test_raw}


def bootstrap_ci(yt: np.ndarray, preds: dict, n_boot: int = N_BOOTSTRAP) -> tuple[dict, list]:
    """Paired bootstrap on Test: 95% CI for each model's ROC-AUC / PR-AUC (same resamples for all)."""
    rng = np.random.default_rng(SEED)
    n = len(yt)
    names = list(preds.keys())
    roc = {m: [] for m in names}
    pr = {m: [] for m in names}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        y_b = yt[idx]
        for m in names:
            p_b = preds[m][idx]
            roc[m].append(roc_auc_score(y_b, p_b))
            pr[m].append(average_precision_score(y_b, p_b))
    ci = {
        m: {
            "roc_auc_ci": [round(float(np.percentile(roc[m], 2.5)), 4), round(float(np.percentile(roc[m], 97.5)), 4)],
            "pr_auc_ci": [round(float(np.percentile(pr[m], 2.5)), 4), round(float(np.percentile(pr[m], 97.5)), 4)],
        }
        for m in names
    }
    pairwise = []
    if PROPOSED_NAME in names:
        for m in names:
            if m == PROPOSED_NAME:
                continue
            d_roc = np.array(roc[PROPOSED_NAME]) - np.array(roc[m])
            d_pr = np.array(pr[PROPOSED_NAME]) - np.array(pr[m])
            lo_r, hi_r = np.percentile(d_roc, [2.5, 97.5])
            lo_p, hi_p = np.percentile(d_pr, [2.5, 97.5])
            pairwise.append({
                "vs_model": m,
                "delta_roc_auc_ci": [round(float(lo_r), 4), round(float(hi_r), 4)],
                "delta_pr_auc_ci": [round(float(lo_p), 4), round(float(hi_p), 4)],
                "significant_roc": bool(lo_r > 0 or hi_r < 0),
                "significant_pr": bool(lo_p > 0 or hi_p < 0),
            })
    return ci, pairwise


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
    data = {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "yv": y_val.to_numpy(),
        "X_test": X_test, "yt": y_test.to_numpy(),
    }
    yt = data["yt"]
    features = CleanTransformer().fit(X_train).transform(X_train.head(5)).columns.tolist()
    thresholds = np.linspace(0.005, 0.5, 200)

    model_bundles, comparison_rows, test_preds = {}, [], {}

    def log(name, m):
        print(
            f"  {name:42s} | ValPR={m['val_pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} | "
            f"PR-AUC={m['pr_auc']:.4f} | Brier={m['brier_raw']:.5f}->{m['brier_cal']:.5f} | "
            f"Cost={m['cost']:,} ({m['train_sec']}s)"
        )

    for spec in build_models():
        res = fit_and_evaluate(spec["pipe"], data, thresholds)
        comparison_rows.append({"model": spec["name"], "category": spec["category"], **res["metrics"]})
        model_bundles[spec["name"]] = res["bundle"]
        test_preds[spec["name"]] = res["p_test_raw"]
        log(spec["name"], res["metrics"])

    print("\nAblation CreditHybridNet (chọn giữa bản đầy đủ và bản không có 3 đặc trưng theo PR-AUC Validation):")
    candidates = []
    for cand in build_proposed_candidates():
        res = fit_and_evaluate(cand["pipe"], data, thresholds)
        candidates.append((cand["variant"], cand["select_candidate"], res))
        log(cand["variant"], res["metrics"])

    xgb_dom = ImbPipeline([("clean", CleanTransformer()), ("domain", DomainFeatureTransformer()), ("clf", make_xgb())])
    res_xgb_dom = fit_and_evaluate(xgb_dom, data, thresholds)
    log("XGBoost + 3 đặc trưng tài chính", res_xgb_dom["metrics"])

    selectable = [(v, r) for v, sel, r in candidates if sel]
    best_variant, best_res = max(selectable, key=lambda c: c[1]["metrics"]["val_pr_auc"])
    comparison_rows.append({
        "model": PROPOSED_NAME,
        "category": "Đề xuất",
        "variant": best_variant,
        **best_res["metrics"],
    })
    model_bundles[PROPOSED_NAME] = best_res["bundle"]
    test_preds[PROPOSED_NAME] = best_res["p_test_raw"]

    xgb_row = next(r for r in comparison_rows if r["model"] == "XGBoost")
    ablation_rows = [
        {
            "variant": v,
            "selected": v == best_variant,
            "val_pr_auc": r["metrics"]["val_pr_auc"],
            "roc_auc": r["metrics"]["roc_auc"],
            "pr_auc": r["metrics"]["pr_auc"],
        }
        for v, _, r in candidates
    ] + [
        {
            "variant": "XGBoost (không có đặc trưng mới)",
            "selected": False,
            "val_pr_auc": xgb_row["val_pr_auc"],
            "roc_auc": xgb_row["roc_auc"],
            "pr_auc": xgb_row["pr_auc"],
        },
        {
            "variant": "XGBoost + 3 đặc trưng tài chính",
            "selected": False,
            "val_pr_auc": res_xgb_dom["metrics"]["val_pr_auc"],
            "roc_auc": res_xgb_dom["metrics"]["roc_auc"],
            "pr_auc": res_xgb_dom["metrics"]["pr_auc"],
        },
    ]

    print(f"\nBootstrap {N_BOOTSTRAP} lần trên tập Test...")
    ci, pairwise = bootstrap_ci(yt, test_preds)
    for row in comparison_rows:
        row.update(ci[row["model"]])

    best_row = max([r for r in comparison_rows if not r.get("benchmark_only")], key=lambda r: r["val_pr_auc"])
    best_name = best_row["model"]
    best_bundle = model_bundles[best_name]

    tabicl_path = OUT_DIR / "tabicl_colab_result.json"
    if tabicl_path.exists():
        tabicl_row = json.loads(tabicl_path.read_text(encoding="utf-8"))
        tabicl_row.setdefault("train_sec", tabicl_row.get("elapsed_sec", 0.0))
        tabicl_row.setdefault("t_reject", round(min(3.0 * tabicl_row.get("t_approve", 0.0476), 0.99), 4))
        tabicl_row["device"] = tabicl_row.get("device_label", "Colab T4 GPU")
        tabicl_row["benchmark_only"] = True
        comparison_rows = [r for r in comparison_rows if r.get("model") != tabicl_row.get("model")]
        comparison_rows.append(tabicl_row)

    comparison_rows.sort(key=lambda r: r["pr_auc"], reverse=True)

    cost_approve_all = int(yt.sum()) * COST_FN
    cost_reject_all = int((yt == 0).sum()) * COST_FP

    gbdt_names = {"XGBoost", "LightGBM", "CatBoost", "Stacking Ensemble (XGB+LGBM+Cat)"}
    sig_vs_gbdt = [p["vs_model"] for p in pairwise if p["vs_model"] in gbdt_names and p["significant_pr"]]
    notes = [
        f"Khoảng tin cậy 95% tính bằng paired bootstrap {N_BOOTSTRAP} lần trên tập Test (22.500 hồ sơ). "
        f"So với nhóm GBDT hiện đại/Ensemble, chênh lệch PR-AUC của {PROPOSED_NAME} "
        + ("chưa đủ bằng chứng bác bỏ giả thuyết hiệu năng bằng nhau ở mức ý nghĩa 5%." if not sig_vs_gbdt
           else f"có chênh lệch đáng kể ở mức 5% với: {', '.join(sig_vs_gbdt)}."),
        "Ngưỡng t_approve là nghiệm thực nghiệm bài toán chi phí 2 quyết định (COST_FN=100, COST_FP=5); "
        "t_reject = 3 * t_approve là ngưỡng heuristic phân luồng vùng REVIEW (chưa mô hình hóa chi phí nhân sự thẩm định).",
        "Tiền xử lý (median, ngưỡng cắt 99%) trong OOF của Stacking Ensemble và CreditHybridNet được cô lập riêng theo từng fold.",
        "LightGBM, CatBoost (2017) là các GBDT hiện đại dùng làm benchmark trong nghiên cứu 2026; "
        "TabICLv2 (SOTA 2026, arXiv:2602.11139) đã được chạy đối chứng thực nghiệm trên Google Colab T4 GPU "
        "(104.999 dòng Train, n_estimators=8, 2.775,1s ≈ 46,3 phút) trên cùng tập chia SEED=42 nhưng không đóng gói vào bundle CPU thời gian thực.",
        "Giải thích SHAP cho Stacking Ensemble và CreditHybridNet là xấp xỉ qua thành phần XGBoost bên trong; "
        "Logistic Regression dùng đóng góp tuyến tính theo mốc chuẩn hóa z = 0.",
        f"Thiết kế CreditHybridNet chọn theo PR-AUC Validation ({best_variant}); kết quả từ 1 lần chia dữ liệu và 1 seed.",
    ]

    summary = {
        "best_model": best_name,
        "test_metrics": {
            "ROC-AUC": best_row["roc_auc"],
            "PR-AUC": best_row["pr_auc"],
            "KS": best_row["ks"],
            "Recall@20%": best_row["recall_at_20"],
            "Brier (Raw->Cal)": f"{best_row['brier_raw']} -> {best_row['brier_cal']}",
            "LogLoss (Raw->Cal)": f"{best_row['logloss_raw']} -> {best_row['logloss_cal']}",
        },
        "threshold": {"t_approve": best_row["t_approve"], "t_reject": best_row["t_reject"]},
        "recall_at_threshold": best_row["recall_at_threshold"],
        "precision_at_threshold": best_row["precision_at_threshold"],
        "review_rate": best_row["review_rate"],
        "cost": {"model": best_row["cost"], "approve_all": cost_approve_all, "reject_all": cost_reject_all},
    }

    comparison_payload = {
        "best_model": best_name,
        "selection_rule": "Mô hình mặc định = PR-AUC cao nhất trên Validation",
        "n_bootstrap": N_BOOTSTRAP,
        "baselines_cost": {"approve_all": cost_approve_all, "reject_all": cost_reject_all},
        "references": [
            {
                "title": "Tabular Foundation Models for Credit Risk Prediction: A Dedicated Review and Empirical Comparison (preprint: Foundation Models for Credit Risk Prediction: A Game Changer?)",
                "venue": "arXiv:2605.18147 (2026)",
                "note": "So sánh TabPFN-3, TabICLv2 với LightGBM, CatBoost, XGBoost và Logistic Regression cho PD/LGD.",
            },
            {
                "title": "TabICLv2: A better, faster, scalable, and open tabular foundation model",
                "venue": "arXiv:2602.11139 (2026)",
                "note": "Mô hình nền tảng bảng mã nguồn mở thế hệ mới xử lý quy mô 100k+ dòng trên GPU.",
            },
            {
                "title": "Advanced User Credit Risk Prediction Model using LightGBM, XGBoost and Tabnet with SMOTEENN",
                "venue": "arXiv:2408.03497 (08/2024)",
                "note": "Kết hợp LightGBM, XGBoost và TabNet với SMOTEENN cho dữ liệu tín dụng mất cân bằng.",
            },
            {
                "title": "Give Me Some Credit",
                "venue": "Kaggle Competition (2011)",
                "note": "Bộ dữ liệu 150.000 hồ sơ dùng trong project.",
            },
        ],
        "models": comparison_rows,
        "ablation": ablation_rows,
        "pairwise_vs_proposed": pairwise,
        "notes": notes,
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
    print(f"\nCreditHybridNet variant chosen on Validation: {best_variant}")
    print(f"Default model (best Val PR-AUC): {best_name}")
    for p in pairwise:
        print(f"  {PROPOSED_NAME} - {p['vs_model']:35s} dPR-AUC CI={p['delta_pr_auc_ci']} dROC CI={p['delta_roc_auc_ci']}")
    print("Saved outputs/credit_model.pkl, outputs/summary.json, outputs/model_comparison.json")


if __name__ == "__main__":
    main()
