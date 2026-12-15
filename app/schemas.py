"""Pydantic request and response schemas for Credit Scoring REST API."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class CreditApplication(BaseModel):
    """Input payload representing a consumer credit application."""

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
    """Scoring result including calibrated PD, 3-zone decision, and top SHAP reasons."""

    id: int
    modelName: str
    probabilityOfDefault: float
    decision: Literal["APPROVE", "REVIEW", "REJECT"]
    reviewStatus: str
    topReasons: list[str]
    explanationMethod: str


class ReviewDecisionRequest(BaseModel):
    """Human-in-the-loop credit officer decision for a PENDING_REVIEW application."""

    action: Literal["APPROVED_MANUAL", "REJECTED_MANUAL"]
    reviewedBy: str = Field("Cán bộ tín dụng", min_length=1, max_length=80)
    note: Optional[str] = Field("", max_length=300)
