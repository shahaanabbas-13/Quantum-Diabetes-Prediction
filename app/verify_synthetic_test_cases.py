"""Run all rows in the supplied synthetic test-case CSV through saved artifacts.

This is an inference smoke test only. The synthetic CSV has no ground-truth
outcome column, so this command does not calculate accuracy or correctness.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from app.services.classical_inference import load_classical_model, predict_classical
from app.services.quantum_inference import load_qsvm, predict_qsvm
from app.services.random_forest_inference import FEATURES


CLASSICAL_MODELS = (
    "Random Forest",
    "Logistic Regression",
    "RBF-SVM",
    "Gradient Boosting",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Path to synthetic_test_cases_16.csv")
    args = parser.parse_args()

    cases = pd.read_csv(args.csv)
    required = {"Case_ID", *FEATURES}
    missing = sorted(required - set(cases.columns))
    if missing:
        raise SystemExit(f"CSV is missing required columns: {', '.join(missing)}")
    if "Outcome" in cases.columns:
        raise SystemExit("Refusing to treat a supplied Outcome column as verified ground truth.")

    classical_artifacts = {name: load_classical_model(name) for name in CLASSICAL_MODELS}
    qsvm_artifact = load_qsvm()

    print("Case_ID,Model,Predicted_class,Positive_class_probability_estimate,QSVM_decision_score")
    for _, case in cases.iterrows():
        values = case.loc[list(FEATURES)].to_dict()
        for name in CLASSICAL_MODELS:
            result = predict_classical(name, values, artifact=classical_artifacts[name])
            probability = result["positive_class_probability_estimate"]
            probability_text = "" if probability is None else f"{probability:.6f}"
            print(f"{case['Case_ID']},{name},{result['predicted_class']},{probability_text},")
        result = predict_qsvm(values, artifact=qsvm_artifact)
        print(
            f"{case['Case_ID']},QSVM,{result['predicted_class']},,"
            f"{result['quantum_decision_score']:.6f}"
        )

    print("NOTE: Synthetic profiles have no validated outcome labels; outputs are not accuracy results.")


if __name__ == "__main__":
    main()
