"""Shared preprocessing transformers and custom CreditHybridNet estimator."""

import sys

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline as SkPipeline
from xgboost import XGBClassifier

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

API_TO_COL = {
    "revolvingUtilization": "RevolvingUtilizationOfUnsecuredLines",
    "age": "age",
    "times30to59DaysLate": "NumberOfTime30-59DaysPastDueNotWorse",
    "debtRatio": "DebtRatio",
    "monthlyIncome": "MonthlyIncome",
    "numberOfOpenCreditLines": "NumberOfOpenCreditLinesAndLoans",
    "times90DaysLate": "NumberOfTimes90DaysLate",
    "numberRealEstateLoans": "NumberRealEstateLoansOrLines",
    "times60to89DaysLate": "NumberOfTime60-89DaysPastDueNotWorse",
    "numberOfDependents": "NumberOfDependents",
}

LABELS_VI = {
    "RevolvingUtilizationOfUnsecuredLines": "Tỷ lệ sử dụng hạn mức thẻ",
    "age": "Tuổi",
    "NumberOfTime30-59DaysPastDueNotWorse": "Số lần trễ hạn 30-59 ngày",
    "NumberOfTime60-89DaysPastDueNotWorse": "Số lần trễ hạn 60-89 ngày",
    "NumberOfTimes90DaysLate": "Số lần trễ hạn từ 90 ngày",
    "DebtRatio": "Tỷ lệ nợ/thu nhập",
    "MonthlyIncome": "Thu nhập hàng tháng",
    "NumberOfOpenCreditLinesAndLoans": "Số khoản vay/hạn mức đang mở",
    "NumberRealEstateLoansOrLines": "Số khoản vay bất động sản",
    "NumberOfDependents": "Số người phụ thuộc",
    "TotalPastDue": "Tổng số lần trễ hạn",
    "MonthlyIncome_missing": "Không khai báo thu nhập",
    "Dependents_missing": "Không khai báo người phụ thuộc",
    "WeightedPastDue": "Điểm trễ hạn có trọng số",
    "AnyLate": "Có lịch sử trễ hạn",
    "SevereLateRatio": "Tỷ lệ trễ hạn nghiêm trọng (>=90 ngày)",
    "MonthlyDebt": "Ước tính tiền trả nợ hàng tháng",
    "DisposableIncomePerPerson": "Thu nhập khả dụng / người phụ thuộc",
    "UtilizationPerLine": "Mức sử dụng thẻ / số khoản vay",
    "RealEstateRatio": "Tỷ lệ khoản vay bất động sản",
    "Util_x_WeightedLate": "Tương tác hạn mức thẻ x trễ hạn",
    "LogMonthlyIncome": "Log thu nhập hàng tháng",
    "LogDebtRatio": "Log tỷ lệ nợ/thu nhập",
}


def prepare(
    d: pd.DataFrame,
    drop_bad_rows: bool = False,
    mask_error_codes: bool | None = None,
) -> pd.DataFrame:
    """Apply deterministic cleaning rules before splitting or inference."""
    d = d.copy()
    for col in API_TO_COL.values():
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce")

    if drop_bad_rows:
        d = d[d["age"] >= 18]

    if mask_error_codes is None:
        mask_error_codes = drop_bad_rows

    for c in LATE_COLS:
        d[c] = d[c].astype(float)
        if mask_error_codes:
            # 96 / 98 in raw training data are special bureau codes masked during training.
            d[c] = d[c].mask(d[c] >= 90)

    d["MonthlyIncome_missing"] = d["MonthlyIncome"].isna().astype(int)
    d["Dependents_missing"] = d["NumberOfDependents"].isna().astype(int)
    return d


class CleanTransformer(BaseEstimator, TransformerMixin):
    """Learn medians and 99th-percentile caps on train, then transform any split."""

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


class DomainFeatureTransformer(BaseEstimator, TransformerMixin):
    """Generate financial domain features from cleaned credit attributes."""

    def __init__(self, drop_features: tuple[str, ...] = ()):
        self.drop_features = drop_features

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        l30 = df["NumberOfTime30-59DaysPastDueNotWorse"]
        l60 = df["NumberOfTime60-89DaysPastDueNotWorse"]
        l90 = df["NumberOfTimes90DaysLate"]
        income = np.maximum(df["MonthlyIncome"], 0.0)
        debt_ratio = np.maximum(df["DebtRatio"], 0.0)
        util = np.maximum(df["RevolvingUtilizationOfUnsecuredLines"], 0.0)
        open_lines = np.maximum(df["NumberOfOpenCreditLinesAndLoans"], 0.0)
        deps = np.maximum(df["NumberOfDependents"], 0.0)

        df["WeightedPastDue"] = 1.0 * l30 + 3.0 * l60 + 6.0 * l90
        df["DisposableIncomePerPerson"] = (
            income * np.clip(1.0 - np.minimum(debt_ratio, 1.5), 0.0, 1.0)
        ) / (deps + 1.0)
        df["UtilizationPerLine"] = util / (open_lines + 1.0)
        if self.drop_features:
            df = df.drop(columns=list(self.drop_features), errors="ignore")
        return df


class UncertaintyHybridEstimator(BaseEstimator, ClassifierMixin):
    """Logit-space OOF Logistic Stacking combining XGBoost, LightGBM, and CatBoost with per-fold preprocessing."""

    def __init__(
        self,
        random_state: int = 42,
        use_domain_features: bool = False,
        drop_domain_features: tuple[str, ...] = (),
    ):
        self.random_state = random_state
        self.use_domain_features = use_domain_features
        self.drop_domain_features = drop_domain_features

    def _make_prep(self) -> SkPipeline:
        steps = [("clean", CleanTransformer())]
        if self.use_domain_features:
            steps.append(("domain", DomainFeatureTransformer(self.drop_domain_features)))
        return SkPipeline(steps)

    def _make_base_models(self):
        rs = self.random_state
        return [
            (
                "xgb",
                XGBClassifier(
                    n_estimators=650,
                    learning_rate=0.02,
                    max_depth=5,
                    min_child_weight=5,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    eval_metric="aucpr",
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=rs,
                ),
            ),
            (
                "lgbm",
                LGBMClassifier(
                    n_estimators=650,
                    learning_rate=0.02,
                    num_leaves=31,
                    min_child_samples=40,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.75,
                    n_jobs=-1,
                    random_state=rs,
                    verbose=-1,
                ),
            ),
            (
                "cat",
                CatBoostClassifier(
                    iterations=700,
                    learning_rate=0.03,
                    depth=6,
                    random_seed=rs,
                    verbose=0,
                    allow_writing_files=False,
                ),
            ),
        ]

    @staticmethod
    def _meta_features(probs_matrix: np.ndarray) -> np.ndarray:
        clipped = np.clip(probs_matrix, 1e-5, 1.0 - 1e-5)
        logits = logit(clipped)
        std_logit = logits.std(axis=1, keepdims=True)
        return np.hstack([logits, std_logit])

    def fit(self, X, y):
        X_df = pd.DataFrame(X)
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        base_specs = self._make_base_models()
        n_models = len(base_specs)
        oof_probs = np.zeros((len(X_df), n_models), dtype=float)

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        for tr_idx, va_idx in skf.split(X_df, y_arr):
            prep_fold = self._make_prep()
            X_tr = prep_fold.fit_transform(X_df.iloc[tr_idx], y_arr[tr_idx])
            X_va = prep_fold.transform(X_df.iloc[va_idx])
            y_tr = y_arr[tr_idx]
            for m_idx, (_, est) in enumerate(base_specs):
                cloned = clone(est)
                cloned.fit(X_tr, y_tr)
                oof_probs[va_idx, m_idx] = cloned.predict_proba(X_va)[:, 1]

        self.meta_ = LogisticRegression(C=1.0, max_iter=1000)
        self.meta_.fit(self._meta_features(oof_probs), y_arr)

        self.prep_ = self._make_prep().fit(X_df, y_arr)
        X_full = self.prep_.transform(X_df)
        self.estimators_ = {}
        for name, est in base_specs:
            fitted = clone(est)
            fitted.fit(X_full, y_arr)
            self.estimators_[name] = fitted

        self.named_estimators_ = self.estimators_
        return self

    def predict_proba(self, X):
        X_df = self.prep_.transform(pd.DataFrame(X))
        probs = np.column_stack([est.predict_proba(X_df)[:, 1] for est in self.estimators_.values()])
        return self.meta_.predict_proba(self._meta_features(probs))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def transform_only(pipe, X_raw: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Run pipeline preprocessing steps (excluding SMOTE and final estimator)."""
    clf = pipe.steps[-1][1]
    if hasattr(clf, "prep_"):
        return pd.DataFrame(clf.prep_.transform(X_raw))
    if hasattr(clf, "named_estimators_") and "xgb" in clf.named_estimators_:
        xgb_member = clf.named_estimators_["xgb"]
        if hasattr(xgb_member, "named_steps") and "clean" in xgb_member.named_steps:
            return pd.DataFrame(xgb_member.named_steps["clean"].transform(X_raw))
    Xt = X_raw
    for _, step in pipe.steps[:-1]:
        if hasattr(step, "transform"):
            Xt = step.transform(Xt)
    if isinstance(Xt, pd.DataFrame):
        return Xt
    return pd.DataFrame(np.asarray(Xt), columns=features)


# Backward-compatibility alias so existing credit_model.pkl serialized under 'preprocessing' loads seamlessly.
sys.modules.setdefault("preprocessing", sys.modules[__name__])
