# Synthetic test-case inference record

This record documents a software smoke test using `synthetic_test_cases_16.csv` from the external `diabetes_dashboard_synthetic_test_pack`. The pack describes all profiles as fabricated and intentionally omits a verified `Outcome` label. These outputs therefore show reproducible model behavior only; they do not measure accuracy and must not be described as medically correct or incorrect.

## How to reproduce

From the repository root, with the application environment active and all five trusted inference artifacts present:

```powershell
python -m app.verify_synthetic_test_cases "C:\path\to\synthetic_test_cases_16.csv"
```

The command runs each row independently through the saved Random Forest, Logistic Regression, RBF-SVM, Gradient Boosting, and QSVM inference services. It does not fit models or write/modify artifacts. The supplied test CSV is not copied into this repository.

The source CSV order is `Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age`. `BloodPressure` is the Pima dataset's diastolic pressure feature. Each classical entry below is `predicted class (positive-class probability estimate)`. The percentage is an uncalibrated model output, not medical risk. Each QSVM entry is `predicted class (decision score)`; the score is not a probability.

## Results from the saved artifacts

| Case | Random Forest | Logistic Regression | RBF-SVM | Gradient Boosting | QSVM |
| --- | --- | --- | --- | --- | --- |
| TC01 | 0 (0.6%) | 0 (3.8%) | 0 (5.1%) | 0 (1.1%) | 0 (-1.3675) |
| TC02 | 0 (12.2%) | 0 (14.7%) | 0 (13.1%) | 0 (8.9%) | 0 (-1.0569) |
| TC03 | 1 (80.4%) | 1 (73.5%) | 1 (84.6%) | 1 (72.6%) | 1 (+1.2324) |
| TC04 | 1 (86.7%) | 1 (96.2%) | 1 (64.8%) | 1 (96.0%) | 1 (+1.1717) |
| TC05 | 0 (5.8%) | 0 (4.2%) | 0 (9.3%) | 0 (1.8%) | 0 (-1.6475) |
| TC06 | 1 (86.1%) | 1 (81.8%) | 1 (81.3%) | 1 (78.1%) | 1 (+1.5198) |
| TC07 | 0 (20.5%) | 0 (12.5%) | 0 (11.4%) | 0 (11.2%) | 0 (-0.5609) |
| TC08 | 1 (69.9%) | 1 (87.2%) | 1 (64.8%) | 0 (44.9%) | 1 (+0.9463) |
| TC09 | 0 (12.9%) | 0 (17.1%) | 0 (16.8%) | 0 (5.6%) | 0 (-0.8449) |
| TC10 | 1 (68.1%) | 1 (80.0%) | 1 (71.8%) | 0 (24.4%) | 1 (+1.6609) |
| TC11 | 1 (71.7%) | 1 (99.0%) | 1 (40.0%) | 0 (45.3%) | 1 (+0.7160) |
| TC12 | 0 (3.1%) | 0 (2.0%) | 0 (12.6%) | 0 (0.7%) | 0 (-1.2690) |
| TC13 | 1 (62.4%) | 1 (80.0%) | 0 (34.1%) | 0 (44.0%) | 1 (+0.3535) |
| TC14 | 1 (69.8%) | 0 (37.6%) | 1 (44.5%) | 1 (51.0%) | 1 (+0.7842) |
| TC15 | 1 (61.8%) | 1 (57.0%) | 1 (58.3%) | 1 (58.5%) | 1 (+0.6759) |
| TC16 | 1 (54.0%) | 0 (43.7%) | 1 (58.6%) | 0 (39.0%) | 0 (-0.0887) |

## Review notes

- All 16 cases produced outputs from all five available inference pipelines using the saved artifacts.
- TC06 contains 120/90 mmHg in its report. The correct `BloodPressure` model input is the diastolic value **90**. Earlier classical scores reproduced with 120 came from mapping systolic pressure and are superseded by the row above.
- TC11 has four of five models predicting class 1. The RBF-SVM's class 1 prediction alongside a 40.0% positive-class probability is the saved model's separate `predict()` and `predict_proba()` outputs; the class is not inferred by thresholding the displayed probability.
- TC08, TC10, TC11, TC13, and TC16 show disagreement among model outputs. Agreement is not evidence of correctness, and the app does not produce a vote or consensus.
- TC14's CSV includes glucose 115, so the inference table uses that supplied numeric input. In the report-upload test, the unitless glucose candidate requires manual review and is not automatically confirmed or mapped.
- Report extraction and inference are different checks: confirm OCR values, units, context, and diastolic blood pressure in the review form before running a report-based prediction.

## Interpretation limit

These fabricated profiles have no verified outcomes. This check establishes that the application can pass the supplied feature values through the saved inference pipelines and reproduce their outputs. It cannot establish clinical accuracy, diagnosis, patient-level reliability, or which model is right.
