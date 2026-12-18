"""Self-contained Google Colab GPU (T4) benchmark for TabICLv2 (2026, arXiv:2602.11139).

Chạy 1 ô duy nhất trên Google Colab (Runtime -> Change runtime type -> T4 GPU)
với đúng tập chia SEED=42 và tiền xử lý CleanTransformer của đồ án IT3160.
Sau khi chạy xong (~2-3 phút), copy khối JSON in ra ở cuối để cập nhật Bảng đối chứng.
"""

import inspect
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

try:
    import tabicl  # noqa: F401
except ImportError:
    print("Đang cài đặt thư viện tabicl...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tabicl"])

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from tabicl import TabICLClassifier
import torch

SEED = 42
TARGET = "SeriousDlqin2yrs"
COST_FN = 100
COST_FP = 5
N_BOOTSTRAP = 2000

LATE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]
CAP_COLS = [
    "RevolvingUtilizationOfUnsecuredLines",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberRealEstateLoansOrLines",
]


def load_dataset() -> pd.DataFrame:
    candidates = [
        Path("cs-training.csv"),
        Path("data/cs-training.csv"),
        Path("cs-training.csv.zip"),
        Path("data/cs-training.csv.zip"),
    ]
    found = next((p for p in candidates if p.exists()), None)
    if found is None:
        try:
            from google.colab import files  # type: ignore

            print("Vui lòng chọn file cs-training.csv.zip (hoặc cs-training.csv) từ máy:")
            uploaded = files.upload()
            found = Path(next(iter(uploaded.keys())))
        except Exception as exc:
            raise FileNotFoundError(
                "Không tìm thấy cs-training.csv hoặc cs-training.csv.zip."
            ) from exc

    if found.suffix == ".zip":
        with zipfile.ZipFile(found, "r") as zf:
            zf.extractall(".")
        found = Path("cs-training.csv")

    df = pd.read_csv(found)
    return df.loc[:, ~df.columns.str.startswith("Unnamed")]


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d = d[d["age"] >= 18]
    for c in LATE_COLS:
        d[c] = d[c].astype(float).mask(d[c] >= 90)
    d["MonthlyIncome_missing"] = d["MonthlyIncome"].isna().astype(int)
    d["Dependents_missing"] = d["NumberOfDependents"].isna().astype(int)
    return d


class CleanTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, cap_q: float = 0.99):
        self.cap_q = cap_q

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.caps_ = X[CAP_COLS].quantile(self.cap_q).to_dict()
        self.medians_ = X.median(numeric_only=True).to_dict()
        return self

    def transform(self, X):
        X = pd.DataFrame(X)[self.columns_].copy()
        for c, m in self.medians_.items():
            X[c] = X[c].fillna(m)
        for c, cap in self.caps_.items():
            X[c] = X[c].clip(upper=cap)
        X["TotalPastDue"] = X[LATE_COLS].sum(axis=1)
        return X


def build_tabicl_clf(n_estimators: int, batch_size: int) -> TabICLClassifier:
    sig = inspect.signature(TabICLClassifier.__init__).parameters
    kwargs = {}
    for k, v in {
        "n_estimators": n_estimators,
        "batch_size": batch_size,
        "kv_cache": False,
        "random_state": SEED,
        "verbose": False,
    }.items():
        if k in sig:
            kwargs[k] = v
    if "checkpoint_version" in sig:
        # Use latest v2 checkpoint if supported by installed tabicl version
        default_ckpt = sig["checkpoint_version"].default
        if isinstance(default_ckpt, str):
            kwargs["checkpoint_version"] = default_ckpt
    return TabICLClassifier(**kwargs)


def predict_proba_batched(clf: TabICLClassifier, X_df: pd.DataFrame, chunk_size: int = 4096) -> np.ndarray:
    probs = []
    for start in range(0, len(X_df), chunk_size):
        probs.append(clf.predict_proba(X_df.iloc[start : start + chunk_size])[:, 1])
    return np.concatenate(probs)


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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    if device == "cpu":
        print("CẢNH BÁO: Bạn đang chạy CPU! Hãy bật T4 GPU (Runtime -> Change runtime type -> T4 GPU) để chạy nhanh.")

    df = prepare(load_dataset())
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

    prep = CleanTransformer(cap_q=0.99).fit(X_train)
    X_tr = prep.transform(X_train)
    X_va = prep.transform(X_val)
    X_te = prep.transform(X_test)
    yv = y_val.to_numpy()
    yt = y_test.to_numpy()

    attempts = [
        (len(X_tr), 8, 2, 4096),
        (len(X_tr), 4, 1, 2048),
        (50000, 8, 2, 4096),
    ]

    p_val_raw = p_test_raw = None
    used_rows = len(X_tr)
    used_est = 8
    t0 = time.time()

    for n_rows, n_est, bs, chunk in attempts:
        try:
            if n_rows < len(X_tr):
                X_sub, _, y_sub, _ = train_test_split(
                    X_tr, y_train, train_size=n_rows, stratify=y_train, random_state=SEED
                )
            else:
                X_sub, y_sub = X_tr, y_train
            print(f"Đang chạy TabICL (train_context={len(X_sub):,}, n_estimators={n_est}, batch_size={bs})...")
            t0 = time.time()
            clf = build_tabicl_clf(n_estimators=n_est, batch_size=bs)
            clf.fit(X_sub, y_sub)
            p_val_raw = predict_proba_batched(clf, X_va, chunk_size=chunk)
            p_test_raw = predict_proba_batched(clf, X_te, chunk_size=chunk)
            used_rows, used_est = len(X_sub), n_est
            break
        except RuntimeError as err:
            if "out of memory" in str(err).lower():
                print(f"Tràn VRAM với cấu hình ({n_rows}, n_est={n_est}), thử cấu hình nhẹ hơn...")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            raise

    if p_val_raw is None or p_test_raw is None:
        raise RuntimeError("Không thể chạy TabICL do giới hạn VRAM.")

    elapsed = round(time.time() - t0, 1)
    val_pr_auc = float(average_precision_score(yv, p_val_raw))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_val_raw, yv)
    p_val = iso.predict(p_val_raw)

    thresholds = np.linspace(0.005, 0.5, 200)
    costs = np.array([total_cost(yv, p_val, t) for t in thresholds])
    t_approve = float(thresholds[costs.argmin()])
    p_test = iso.predict(p_test_raw)

    rng = np.random.default_rng(SEED)
    n = len(yt)
    rocs, prs = [], []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        yb = yt[idx]
        rocs.append(roc_auc_score(yb, p_test_raw[idx]))
        prs.append(average_precision_score(yb, p_test_raw[idx]))

    result = {
        "model": "TabICLv2 (SOTA 2026)",
        "category": "Foundation Model 2026",
        "context_rows": used_rows,
        "n_estimators": used_est,
        "val_pr_auc": round(val_pr_auc, 4),
        "roc_auc": round(float(roc_auc_score(yt, p_test_raw)), 4),
        "roc_auc_ci": [round(float(np.percentile(rocs, 2.5)), 4), round(float(np.percentile(rocs, 97.5)), 4)],
        "pr_auc": round(float(average_precision_score(yt, p_test_raw)), 4),
        "pr_auc_ci": [round(float(np.percentile(prs, 2.5)), 4), round(float(np.percentile(prs, 97.5)), 4)],
        "ks": round(ks_stat(yt, p_test_raw), 4),
        "recall_at_20": round(recall_at_top(yt, p_test_raw, 0.2), 4),
        "brier_raw": round(float(brier_score_loss(yt, p_test_raw)), 5),
        "brier_cal": round(float(brier_score_loss(yt, p_test)), 5),
        "logloss_raw": round(float(log_loss(yt, np.clip(p_test_raw, 1e-6, 1.0 - 1e-6))), 5),
        "logloss_cal": round(float(log_loss(yt, np.clip(p_test, 1e-6, 1.0 - 1e-6))), 5),
        "cost": int(total_cost(yt, p_test, t_approve)),
        "t_approve": round(t_approve, 4),
        "elapsed_sec": elapsed,
        "device": device,
    }
    print("\n=== KẾT QUẢ TABICLv2 (COPY GỬI LẠI ĐỂ CẬP NHẬT BÁO CÁO & SLIDE) ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
