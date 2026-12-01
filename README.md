# Q-Diabetes

**A Reliability-Aware Hybrid Quantum–Classical Machine Learning Framework for Diabetes Prediction**

Q-Diabetes is a research project and local demonstration application built around the Pima Indians Diabetes dataset. The repository contains the completed analysis and experiments, their recorded outputs, and a Streamlit application that runs verified saved inference pipelines. The application is an educational research prototype, not a diagnostic tool.

## At a glance

- **Research:** seven Jupyter notebooks covering data exploration, preprocessing, classical models, feature selection, QSVM, VQC, and experimental analysis.
- **Dataset:** 768 rows, eight input features, and a binary outcome. The dataset is tracked in `dataset/diabetes.csv` in this repository.
- **Recorded results:** 19 CSV, PNG, and text outputs in `results/`. The application reads these files; it does not regenerate them.
- **Live inference:** Logistic Regression, Random Forest, RBF-SVM, Gradient Boosting, and QSVM, using each model's own saved preprocessing and fitted state.
- **Not available for live inference:** VQC. Its historical experiment is shown in research views, but the original trained weights needed for inference were not recovered.
- **Report extraction:** optional local OCR for PDF and image uploads, followed by user review and explicit confirmation of every feature.

## Research overview

The experiments evaluate four classical models and two quantum models. All six were evaluated on the same 154-sample held-out test set. Classical models used 614 training samples; quantum models used a stratified 250-sample training subset. The quantum circuits ran on a simulator, not quantum hardware. Since model families used different training sample counts and preprocessing, the comparison should be interpreted with those differences in mind.

The recorded held-out results include:

| Model | Accuracy | Recall | Specificity | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 73.38% | 70.37% | 75% | 0.813 |
| Random Forest | 75.97% | 62.96% | 83% | 0.824 |
| RBF-SVM | 72.73% | 72.22% | 73% | 0.814 |
| Gradient Boosting | 75.97% | 57.41% | 86% | 0.831 |
| QSVM | 72.08% | 74.07% | 71% | 0.798 |
| VQC | 62.34% | 35.19% | 77% | 0.654 |

These are the existing recorded experiment metrics, not estimates of an individual user's outcome. They do not establish quantum advantage, clinical validity, or prediction reliability for a particular person. More detail and the original figures are in `results/` and the notebooks.

## Application features

- **New Prediction:** enter the eight Pima features and get an individual prediction from a selected available model.
- **Medical Report Upload:** submit a PDF, PNG, JPG, or JPEG for local text extraction. Review candidate measurements, units, and source excerpts; edit values; then explicitly confirm every model input before running selected models.
- **Model Comparison:** view live individual outputs separately from historical held-out research metrics. Models are not combined into a consensus or ensemble.
- **Research Analytics:** browse the existing cross-validation, feature-selection, held-out, quantum reliability, and confusion-matrix outputs.
- **Scores:** display only the model output actually available. Classical positive-class estimates are uncalibrated probabilities; the QSVM output is an uncalibrated decision score, not a probability.
- **Data handling:** report bytes are sent to a local OCR worker over a process pipe; no report file or extracted full text is written by the worker. Candidate values and outputs remain in active Streamlit session memory until cleared or the session ends.

Every prediction is a model classification, not medical advice or a diagnosis. Model agreement does not prove correctness. Do not use the application for medical decisions.

## Architecture

```mermaid
flowchart LR
    U[User] --> S[Streamlit application]
    S --> M[Manual feature input]
    S --> R[Report upload and review]
    R --> W[Local Python 3.12 OCR worker]
    W --> R
    M --> V[Input validation and feature ordering]
    R --> V
    V --> C[Classical inference services]
    V --> Q[QSVM inference service]
    C --> A[Saved classical artifacts]
    Q --> B[Saved QSVM artifact]
    S --> H[Read-only research views]
    H --> O[Existing results/ files]
```

| Path | Responsibility |
| --- | --- |
| `app/dashboard.py` | Streamlit entry point and page navigation |
| `app/pages/` | Prediction, report upload, comparison, and research analytics pages |
| `app/services/` | Feature validation, classical and quantum inference, local OCR bridge, and report session state |
| `app/ocr_worker.py` | Isolated local document extraction worker |
| `app/tests/` | Inference, extraction, lifecycle, and Streamlit workflow tests |
| `app/export_*.py` | Explicit one-time reconstruction/export scripts for model artifacts |
| `notebooks/` | Seven completed research notebooks, in execution order |
| `results/` | Existing experimental result files, consumed read-only by the app |
| `models/` | Local inference artifacts; intentionally ignored by Git |

The Streamlit process does not train models or create artifacts at startup. The OCR worker uses a separate Python 3.12 environment because its document/OCR native dependencies are isolated from the application environment.

## Clone and run the demo

The commands below are for **Windows PowerShell**, matching the verified local setup. From a terminal, clone the repository and enter its directory:

```powershell
git clone <repository-url>
cd Quantum-Diabetes-Prediction
```

### 1. Create the application environment

The verified app environment uses Python 3.15:

```powershell
py -3.15 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r app\requirements.txt
```

### 2. Provision inference artifacts

The five fitted artifacts are stored under `models/`, which is intentionally excluded from Git. A fresh clone therefore has the code and research outputs, but **cannot run predictions until the artifacts are provisioned**.

Preferred: obtain the five already-approved artifacts from the project owner or a trusted artifact store and place them at these exact paths:

```text
models/classical/logistic_regression_pipeline.joblib
models/classical/random_forest_pipeline.joblib
models/classical/rbf_svm_pipeline.joblib
models/classical/gradient_boosting_pipeline.joblib
models/quantum/qsvm_pipeline.joblib
```

Alternatively, if you have the tracked dataset and research outputs and explicitly want to reconstruct the fitted inference artifacts, run the export modules from the repository root in the application environment:

```powershell
python -m app.export_logistic_regression
python -m app.export_random_forest
python -m app.export_rbf_svm
python -m app.export_gradient_boosting
python -m app.export_qsvm
```

These commands **fit models** and write new files only under `models/`. The QSVM export performs a quantum-kernel training calculation and may take several minutes. Each exporter refuses to overwrite an artifact already at its output path. Exporting is not required when trusted artifacts are available. No export command changes notebooks or `results/`.

### 3. Set up local report extraction (optional)

Manual prediction and research pages do not need the OCR environment. For PDF/image report uploads, create the separate Python 3.12 worker environment:

```powershell
deactivate
py -3.12 -m venv .venv-documents
.\.venv-documents\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r app\requirements-documents.txt
deactivate
.\venv\Scripts\Activate.ps1
```

The app uses `.venv-documents\Scripts\python.exe` by default. If the worker is installed elsewhere, set `QD_OCR_PYTHON` to its Python executable before starting Streamlit:

```powershell
$env:QD_OCR_PYTHON = "C:\path\to\worker\Scripts\python.exe"
```

### 4. Check setup and start the demo

From the repository root, with the application environment active:

```powershell
python -m pip check
python -m unittest discover -s app\tests -v
python -m streamlit run app\dashboard.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`). Binding to `127.0.0.1` keeps the demo on the local machine. OCR validation uses synthetic fixtures only and is optional if report upload is not being used:

```powershell
python -m app.validate_ocr
```

For a short path-only launch checklist and troubleshooting, see [`app/README.md`](app/README.md).

## Research notebook setup

The dashboard does not require rerunning the notebooks. The seven completed notebooks are:

1. `notebooks/01_EDA.ipynb`
2. `notebooks/02_Preprocessing.ipynb`
3. `notebooks/03_Classical_ML.ipynb`
4. `notebooks/04_Feature_Selection.ipynb`
5. `notebooks/05_Quantum_Kernel_SVM.ipynb`
6. `notebooks/06_VQC.ipynb`
7. `notebooks/07_Experimental_Analysis.ipynb`

`requirements.txt` at the repository root contains the general research/notebook dependencies. The dashboard has its own pinned environment in `app/requirements.txt`; document extraction has a separate dependency file in `app/requirements-documents.txt`. For research reproduction, follow the notebook cell instructions and inspect each notebook's environment assumptions. Quantum-kernel runs can be computationally expensive.

## Verification and reproducibility commands

Run these from the repository root in the application environment:

```powershell
# Full application and inference test suite
python -m unittest discover -s app\tests -v

# Synthetic OCR behavior checks (requires the OCR worker environment)
python -m app.validate_ocr

# QSVM predictions compared with the recorded Notebook 05 held-out behavior
python -m app.verify_qsvm

# Inspect the documented QSVM score orientation and metric calculations
python -m app.analyze_qsvm_metrics

# Replay all 16 supplied synthetic cases (CSV is from the external test pack)
python -m app.verify_synthetic_test_cases "C:\path\to\synthetic_test_cases_16.csv"
```

The verification and analytics commands do not retrain models or overwrite research outputs. The QSVM verifier requires the saved QSVM artifact. The OCR validation uses synthetic fixtures and does not establish general extraction accuracy across real medical reports.

The 16-case inference output is recorded in [`app/SYNTHETIC_TEST_CASES.md`](app/SYNTHETIC_TEST_CASES.md). The supplied profiles have no verified outcome labels; this is a reproducibility and application smoke test, not an accuracy evaluation. All model outputs remain individual, and QSVM decision scores are not probabilities.

## Limitations and responsible use

- Research dataset and model outputs are not a substitute for clinical evaluation.
- The app accepts the eight fields in the Pima dataset schema; medical reports may contain measurements that are not equivalent or usable in that schema.
- Missing measurements are never invented. Report-extracted candidates must be checked and explicitly confirmed by the user, regardless of OCR confidence.
- Glucose readings with different contexts (for example, random versus fasting) are not treated as interchangeable.
- Classical probability estimates are uncalibrated; QSVM decision scores are not probabilities. No individual medical risk score is produced.
- VQC has archived research metrics, but no live inference, because the original trained weights are unavailable.
- No quantum advantage, general OCR accuracy, or clinical diagnostic validity is claimed.
- The tested setup is a local Windows research prototype. Remote hosting requires a separate review of access control, artifact delivery, privacy, session isolation, and resource limits.

## License and dataset terms

Check the repository's applicable code license and the dataset's use/redistribution terms before redistributing either. Do not commit private report files, credentials, access tokens, or locally provisioned model artifacts.
