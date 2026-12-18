"""Automated unit and integration tests for Credit Scoring ML service, SQLite DB, and FastAPI routes."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from app import config
from app.api import routes
from app.database import (
    delete_all_history,
    fetch_history,
    fetch_pending_reviews,
    init_db,
    update_review_decision,
)
from app.ml.service import CreditScoringService
from app.schemas import CreditApplication, ReviewDecisionRequest


class CreditScoringSystemTests(unittest.TestCase):
    """End-to-end verification of model loading, 8-model scoring, SHAP attributions, and REVIEW flow."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.service = CreditScoringService()
        cls.service.load(config.MODEL_PATH)
        cls._orig_db_path = config.HISTORY_DB_PATH
        cls._tmp_dir = tempfile.TemporaryDirectory()
        config.HISTORY_DB_PATH = Path(cls._tmp_dir.name) / "test_history.db"
        init_db(config.HISTORY_DB_PATH)

    @classmethod
    def tearDownClass(cls) -> None:
        config.HISTORY_DB_PATH = cls._orig_db_path
        cls.service.clear()
        cls._tmp_dir.cleanup()

    def _mock_request(self):
        req = MagicMock()
        req.app.state.scoring_service = self.service
        return req

    def test_01_bundle_loads_all_8_models(self) -> None:
        expected = {
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "XGBoost",
            "LightGBM",
            "CatBoost",
            "Stacking Ensemble (XGB+LGBM+Cat)",
            "CreditHybridNet (Đề xuất)",
        }
        self.assertEqual(set(self.service.available_models), expected)
        health_res = routes.health(self._mock_request())
        self.assertEqual(health_res["status"], "ok")
        self.assertEqual(len(health_res["availableModels"]), 8)

    def test_02_score_across_all_8_models_and_unscaled_display(self) -> None:
        sample = {
            "age": 38,
            "monthlyIncome": 4500.0,
            "debtRatio": 0.62,
            "revolvingUtilization": 0.88,
            "numberOfDependents": 2,
            "numberOfOpenCreditLines": 7,
            "numberRealEstateLoans": 1,
            "times30to59DaysLate": 2,
            "times60to89DaysLate": 1,
            "times90DaysLate": 1,
        }
        for model_name in self.service.available_models:
            res = self.service.score(sample, model_name=model_name)
            self.assertEqual(res["model_name"], model_name)
            self.assertGreaterEqual(res["probability_of_default"], 0.0)
            self.assertLessEqual(res["probability_of_default"], 1.0)
            self.assertIn(res["decision"], {"APPROVE", "REVIEW", "REJECT"})
            self.assertTrue(len(res["top_reasons"]) >= 1)
            self.assertTrue(len(res["explanation_method"]) > 10)
            # Ensure standardized negative z-scores never leak into Logistic Regression display text
            if model_name == "Logistic Regression":
                for reason in res["top_reasons"]:
                    self.assertNotIn(": -", reason)

    def test_03_extreme_late_counts_not_masked_in_web_inference(self) -> None:
        """Regression test: 999 late count during web inference must NOT be masked as error code 96/98."""
        extreme = {
            "age": 22,
            "monthlyIncome": 0.0,
            "debtRatio": 1.0,
            "revolvingUtilization": 0.95,
            "numberOfDependents": 2,
            "numberOfOpenCreditLines": 2,
            "numberRealEstateLoans": 0,
            "times30to59DaysLate": 999,
            "times60to89DaysLate": 999,
            "times90DaysLate": 999,
        }
        res = self.service.score(extreme)
        self.assertEqual(res["decision"], "REJECT")
        self.assertGreater(res["probability_of_default"], 0.30)

    def test_04_predict_and_human_review_workflow(self) -> None:
        delete_all_history(config.HISTORY_DB_PATH)
        req = self._mock_request()

        # Find or construct a borderline REVIEW profile
        borderline = CreditApplication(
            age=34,
            monthlyIncome=5200.0,
            debtRatio=0.42,
            revolvingUtilization=0.58,
            numberOfDependents=1,
            numberOfOpenCreditLines=6,
            numberRealEstateLoans=1,
            times30to59DaysLate=1,
            times60to89DaysLate=0,
            times90DaysLate=0,
        )
        pred = routes.predict(borderline, req)
        self.assertEqual(pred.decision, "REVIEW")
        self.assertEqual(pred.reviewStatus, "PENDING_REVIEW")

        pending = fetch_pending_reviews(config.HISTORY_DB_PATH)
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["id"], pred.id)

        updated = routes.submit_review(
            pred.id,
            ReviewDecisionRequest(
                action="APPROVED_MANUAL",
                reviewedBy="Nguyễn Văn A",
                note="Khách hàng có tài sản đảm bảo bổ sung",
            ),
        )
        self.assertEqual(updated["reviewStatus"], "APPROVED_MANUAL")
        self.assertEqual(updated["reviewedBy"], "Nguyễn Văn A")
        self.assertEqual(updated["reviewNote"], "Khách hàng có tài sản đảm bảo bổ sung")
        self.assertEqual(len(fetch_pending_reviews(config.HISTORY_DB_PATH)), 0)
        self.assertEqual(len(fetch_history(config.HISTORY_DB_PATH, limit=10)), 1)

    def test_05_benchmark_endpoints(self) -> None:
        summary_data = routes.summary()
        comp_data = routes.comparison()
        self.assertIn("best_model", summary_data)
        self.assertEqual(comp_data["n_bootstrap"], 2000)
        self.assertEqual(len(comp_data["models"]), 9)
        self.assertIn("TabICLv2 (SOTA 2026)", [m["model"] for m in comp_data["models"]])


if __name__ == "__main__":
    unittest.main()
