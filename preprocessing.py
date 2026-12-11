"""Shared preprocessing logic for Credit Scoring training and inference."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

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
            # 96 / 98 in raw training data are data-entry error codes, not real counts.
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


def transform_only(pipe, X_raw: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Run pipeline preprocessing steps (excluding SMOTE and final estimator)."""
    Xt = X_raw
    for _, step in pipe.steps[:-1]:
        if hasattr(step, "transform"):
            Xt = step.transform(Xt)
    return pd.DataFrame(np.asarray(Xt), columns=features)
