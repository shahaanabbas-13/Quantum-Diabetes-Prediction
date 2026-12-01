# Q-Diabetes application guide

This folder contains the Streamlit application, inference services, local OCR worker, model-artifact export scripts, and application tests. The repository-level [`README.md`](../README.md) is the project overview and full clone-to-demo guide; this file focuses on running and understanding the app.

## What the application provides

| Page | What it does |
| --- | --- |
| **New Prediction** | Accepts all eight Pima dataset features and runs the selected saved classical and/or QSVM pipelines independently. |
| **Report Upload** | Extracts candidate measurements from a PDF or image locally, displays source context and units, lets the user edit values, then requires explicit confirmation of all eight features before inference. |
| **Model Comparison** | Separates live predictions for the current session from archived held-out test-set metrics. It does not calculate a vote or consensus. |
| **Research Analytics** | Reads the existing tables and plots from `results/`; it does not recalculate or overwrite experimental results. |

Live inference is available for Logistic Regression, Random Forest, RBF-SVM, Gradient Boosting, and QSVM. VQC is not available for live inference because its original trained weights were not saved. Each available model uses its own saved training-time preprocessing. The app does not fit models during startup.

## Start the application

Use the setup steps in the repository [`README.md`](../README.md) to create the Python 3.15 app environment and provision all five model artifacts. Then, from the repository root with that environment active:

```powershell
python -m pip check
python -m streamlit run app\dashboard.py --server.address 127.0.0.1
```

Open the local URL printed in the terminal. The five artifacts must exist at:

```text
models/classical/logistic_regression_pipeline.joblib
models/classical/random_forest_pipeline.joblib
models/classical/rbf_svm_pipeline.joblib
models/classical/gradient_boosting_pipeline.joblib
models/quantum/qsvm_pipeline.joblib
```

If an artifact is missing, the relevant prediction reports that it cannot load. Artifacts are intentionally ignored by Git and should be obtained from a trusted project artifact store or reconstructed with the explicit commands documented in the root README.

### Windows Application Control blocks scikit-learn

Before starting Streamlit, check that the app environment can import scikit-learn's native extensions:

```powershell
python -c "from sklearn.impute import KNNImputer; from sklearn.ensemble import RandomForestClassifier; print('scikit-learn native imports OK')"
```

If Windows reports that `_argkmin`, `_cd_fast`, `_criterion`, or another `.pyd` file was blocked by an Application Control policy, model inference cannot run in that environment. This is a Windows device policy block, not an input-value or model-artifact error. Ask the device administrator to permit the installed Python environment and its scikit-learn dependencies, or run the app on a machine/environment where they are allowed. The app now displays a readable message for this failure instead of the full Streamlit traceback.

## Optional PDF and image extraction

The main app uses Python 3.15. The OCR worker runs in a separate Python 3.12 environment. From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv-documents
.\.venv-documents\Scripts\Activate.ps1
python -m pip install -r app\requirements-documents.txt
deactivate
.\venv\Scripts\Activate.ps1
```

Start the app after the worker is installed. The bridge uses `.venv-documents\Scripts\python.exe` by default. To select another worker executable:

```powershell
$env:QD_OCR_PYTHON = "C:\path\to\worker\Scripts\python.exe"
```

Report upload accepts PDF, PNG, JPG, and JPEG files up to 15 MB. Bytes are passed to the local worker over stdin; no report file or full extracted text is saved by the worker. The worker has a 90-second timeout. Candidate measurements and prediction outputs remain in the current Streamlit session until **Clear report and extracted values** is selected or the session ends.

OCR output is only a candidate. The user must confirm every feature, including values that were not extracted. Missing data is never guessed; conflicting candidate readings remain for review; random and fasting glucose are not interchangeable. OCR confidence is not a substitute for confirmation.

## Tests and validation

Run from the repository root in the application environment:

```powershell
# Application, inference, extraction rules, errors, and report workflow
python -m unittest discover -s app\tests -v

# Synthetic OCR fixtures (requires the Python 3.12 worker)
python -m app.validate_ocr

# Compare reconstructed QSVM held-out predictions with its saved artifact
python -m app.verify_qsvm

# Inspect QSVM metric orientation/calculations
python -m app.analyze_qsvm_metrics
```

OCR fixtures exercise resolution, rotation, alternate layout, multiple glucose readings, missing units, scanned PDFs, and safe rejection of corrupt or password-protected PDFs. They validate software behavior on synthetic data only; they do not establish general medical-report extraction accuracy.

To replay the 16 supplied synthetic manual-input cases through all five saved inference pipelines, provide the CSV from the external test pack:

```powershell
python -m app.verify_synthetic_test_cases "C:\path\to\synthetic_test_cases_16.csv"
```

This smoke test does not train models or calculate accuracy. Its results and the TC06 diastolic-pressure correction are recorded in [SYNTHETIC_TEST_CASES.md](SYNTHETIC_TEST_CASES.md).

## Output interpretation and privacy

- Binary outputs are labeled as diabetes class (1) or non-diabetes class (0), matching the research target. They are not diagnoses.
- Classical positive-class probabilities are uncalibrated model estimates, not clinical risk scores.
- QSVM decision scores are uncalibrated and are not probabilities.
- Historical research metrics describe the held-out study set; they are not confidence values for a new input.
- Model outputs remain separate. Agreement is not proof of correctness, and no unvalidated ensemble is used.
- The app is a local research prototype. The documented Windows configuration binds to loopback; remote deployment requires a separate security and privacy review.

## Dependencies

- `requirements.txt` at the repository root: general notebook/research dependencies.
- [`requirements.txt`](requirements.txt): pinned Streamlit and inference dependencies for the app.
- [`requirements-documents.txt`](requirements-documents.txt): OCR and PDF worker dependencies for Python 3.12.

The OCR native dependencies were validated on the target Windows machine in a repository-local `.venv-documents` environment. Windows Application Control blocked one attempted worker environment located under `%TEMP%`; if Windows rejects a native OCR dependency, install the worker in a permitted repository-local directory and rerun `python -m app.validate_ocr`.
