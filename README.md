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

Choose the instructions for your operating system. Replace `<repository-url>` with the Git clone URL for this project.

### Windows (PowerShell)

Prerequisites: Git and Python 3.15.

```powershell
git clone <repository-url>
cd Quantum-Diabetes-Prediction

py -3.15 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r app\requirements.txt
```

### Ubuntu or WSL2 (Bash)

The tested WSL2 setup uses Python 3.14.4. Keep the project in the Linux filesystem (such as `~/projects`) rather than under `/mnt/c`.

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip

mkdir -p ~/projects
cd ~/projects
git clone <repository-url> Quantum-Diabetes-Prediction
cd Quantum-Diabetes-Prediction

python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r app/requirements.txt
```

### Provision inference artifacts (required for predictions)

A fresh clone does not contain the fitted model artifacts because `models/` is excluded from Git. Obtain the approved artifacts from the project owner or trusted artifact storage and place them at these paths:

```text
models/classical/logistic_regression_pipeline.joblib
models/classical/random_forest_pipeline.joblib
models/classical/rbf_svm_pipeline.joblib
models/classical/gradient_boosting_pipeline.joblib
models/quantum/qsvm_pipeline.joblib
```

Without these files, the dashboard can start but cannot produce predictions. If approved copies are unavailable and you explicitly choose to fit and export replacement artifacts, run these commands from the repository root with the app environment active:

```bash
python -m app.export_logistic_regression
python -m app.export_random_forest
python -m app.export_rbf_svm
python -m app.export_gradient_boosting
python -m app.export_qsvm
```

These commands fit models and write artifacts only under `models/`. The QSVM export can take several minutes. Exporters refuse to overwrite existing artifacts. The dashboard itself does not train models. No export command changes notebooks or archived files in `results/`.

### Optional: enable PDF and image report extraction

Manual prediction does not require the OCR worker. For report upload, install its dependencies in a separate Python 3.12 environment.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv-documents
.\.venv-documents\Scripts\python.exe -m pip install --upgrade pip
.\.venv-documents\Scripts\python.exe -m pip install -r app\requirements-documents.txt
$env:QD_OCR_PYTHON = "$PWD\.venv-documents\Scripts\python.exe"
```

Ubuntu or WSL2 (Python 3.12 must be installed):

```bash
python3.12 -m venv .venv-documents
.venv-documents/bin/python -m pip install --upgrade pip
.venv-documents/bin/python -m pip install -r app/requirements-documents.txt
export QD_OCR_PYTHON="$PWD/.venv-documents/bin/python"
```

### Check setup and start the app

Run these commands from the repository root after activating the application environment. The test suite is optional; it does not alter research outputs.

Windows PowerShell:

```powershell
python -m pip check
python -m unittest discover -s app\tests -v
python -m streamlit run app\dashboard.py --server.address 127.0.0.1
```

Ubuntu or WSL2:

```bash
python -m pip check
python -m unittest discover -s app/tests -v
python -m streamlit run app/dashboard.py --server.address 127.0.0.1
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) in your browser. Stop Streamlit with **Ctrl+C** in the terminal. If Windows Application Control blocks a scikit-learn native `.pyd` file, run the app in Ubuntu/WSL2 or another permitted Python environment.

Optional OCR fixture validation (synthetic fixtures only):

```bash
python -m app.validate_ocr
```

For troubleshooting and app-specific details, see [`app/README.md`](app/README.md).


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
- The app is a local research prototype. Remote hosting requires a separate review of access control, artifact delivery, privacy, session isolation, and resource limits.

## License and dataset terms

Check the repository's applicable code license and the dataset's use/redistribution terms before redistributing either. Do not commit private report files, credentials, access tokens, or locally provisioned model artifacts.
