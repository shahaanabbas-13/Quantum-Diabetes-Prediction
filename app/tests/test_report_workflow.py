"""Streamlit end-to-end report workflow using synthetic report content only."""

from __future__ import annotations

from io import BytesIO
from dataclasses import asdict
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

from app.services.local_ocr_bridge import local_ocr_worker_python
from app.services.report_extraction import extract_candidates_from_lines
from app.services.random_forest_inference import FEATURES
from app.validate_ocr import synthetic_tc03_report_image


def _worker_available() -> bool:
    try:
        return local_ocr_worker_python().is_file()
    except RuntimeError:
        return False


@unittest.skipUnless(_worker_available(), "local OCR worker is not installed")
class ReportUploadWorkflowTests(unittest.TestCase):
    def test_tc03_candidate_values_prefill_all_eight_inputs_unconfirmed(self) -> None:
        lines = [
            ("Fasting glucose 145 mg/dL", 1, None),
            ("Age 42 years", 1, None),
            ("BMI 33.6 kg/m2", 1, None),
            ("Blood pressure 118/82 mmHg (systolic/diastolic)", 1, None),
            ("Pregnancies (dataset feature) 3", 1, None),
            ("Skin thickness (dataset feature) 32 mm", 1, None),
            ("Insulin (dataset feature) 160 μU/mL", 1, None),
            ("Diabetes pedigree function (dataset feature) 0.72", 1, None),
        ]
        candidates = extract_candidates_from_lines(lines)
        page_path = Path(__file__).resolve().parents[1] / "pages" / "report_upload.py"
        app = AppTest.from_file(str(page_path), default_timeout=30)
        app.session_state["report_candidates"] = [asdict(item) for item in candidates]
        app.run()

        expected = {
            "Pregnancies": 3,
            "Glucose": 145,
            "BloodPressure": 82,
            "SkinThickness": 32,
            "Insulin": 160,
            "BMI": 33.6,
            "DiabetesPedigreeFunction": 0.72,
            "Age": 42,
        }
        self.assertFalse(app.exception)
        for feature, value in expected.items():
            self.assertEqual(
                app.number_input(key=f"report_feature_{feature}").value,
                value,
            )
            self.assertFalse(app.checkbox(key=f"confirm_{feature}").value)

        # Clear must empty the candidate table and start a fresh set of form
        # widgets so values cached by the Streamlit form cannot reappear.
        app.button[0].click().run()
        self.assertNotIn("report_candidates", app.session_state)
        self.assertEqual(app.session_state["report_form_epoch"], 1)
        self.assertTrue(any("Upload a report to extract candidates" in item.value for item in app.info))
        for feature in FEATURES:
            self.assertIsNone(app.number_input(key=f"report_feature_{feature}_1").value)
            self.assertFalse(app.checkbox(key=f"confirm_{feature}_1").value)

    def test_upload_review_edit_confirm_and_predict_with_all_five_models(self) -> None:
        image_bytes = BytesIO()
        synthetic_tc03_report_image().save(image_bytes, format="PNG")
        page_path = Path(__file__).resolve().parents[1] / "pages" / "report_upload.py"
        app = AppTest.from_file(str(page_path), default_timeout=90).run()

        app.file_uploader[0].upload(
            "synthetic_e2e.png", image_bytes.getvalue(), "image/png"
        ).run(timeout=90)
        app.button[1].click().run(timeout=90)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["report_candidates"]), 8)

        current_values = {widget.key: widget.value for widget in app.number_input}
        expected_values = {
            "Pregnancies": 3,
            "Glucose": 145,
            "BloodPressure": 82,
            "SkinThickness": 32,
            "Insulin": 160,
            "BMI": 33.6,
            "DiabetesPedigreeFunction": 0.72,
            "Age": 42,
        }
        for feature, value in expected_values.items():
            self.assertEqual(current_values[f"report_feature_{feature}"], value)

        # Missing values remain blank; unchecked fields block prediction.
        app.button[-1].click().run(timeout=90)
        self.assertTrue(any("Values not confirmed" in item.value for item in app.error))
        self.assertNotIn("last_live_model_predictions", app.session_state)

        for feature in FEATURES:
            value = current_values[f"report_feature_{feature}"]
            app.number_input(key=f"report_feature_{feature}").set_value(value)
            app.checkbox(key=f"confirm_{feature}").set_value(True)

        # Simulate an edit during review before committing the confirmed form.
        app.number_input(key="report_feature_Age").set_value(43)
        app.multiselect(key="report_models_to_run").set_value(
            ["Random Forest", "Logistic Regression", "RBF-SVM", "Gradient Boosting", "QSVM"]
        )
        app.button[-1].click().run(timeout=90)

        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        predictions = app.session_state["last_live_model_predictions"]
        self.assertEqual(
            {item["model"] for item in predictions},
            {"Random Forest", "Logistic Regression", "RBF-SVM", "Gradient Boosting", "QSVM"},
        )
        self.assertTrue(all("predicted_label" in item for item in predictions))

        app.button[0].click().run(timeout=90)
        remaining_keys = list(app.session_state)
        self.assertNotIn("report_candidates", remaining_keys)
        self.assertNotIn("last_live_model_predictions", remaining_keys)
        for key in remaining_keys:
            if key.startswith("report_feature_"):
                self.assertIsNone(app.session_state[key])
            if key.startswith("confirm_"):
                self.assertFalse(app.session_state[key])


if __name__ == "__main__":
    unittest.main()
