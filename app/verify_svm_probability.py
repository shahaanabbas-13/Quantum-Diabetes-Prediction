
from app.services.classical_inference import load_classical_model
from app.services.random_forest_inference import (
    FEATURE,
    _as_feature_frame,
)

# Load the existing saved RBF-SVM model
artifact = load_classical_model("RBF-SVM")
pipeline = artifact["pipeline"]

# Test cases from your synthetic test pack
test_cases = {
    "TC06 - Scanned report": {
        "Pregnancies": 7,
        "Glucose": 132,
        "BloodPressure": 90,
        "SkinThickness": 35,
        "Insulin": 185,
        "BMI": 36.2,
        "DiabetesPedigreeFunction": 0.95,
        "Age": 48,
    },
    "TC14 - Missing glucose unit": {
        "Pregnancies": 2,
        "Glucose": 115,
        "BloodPressure": 100,
        "SkinThickness": 34,
        "Insulin": 150,
        "BMI": 32.4,
        "DiabetesPedigreeFunction": 0.67,
        "Age": 39,
    },
}

for case_name, values in test_cases.items():

    frame = _as_feature_frame(values)

    predicted_class = pipeline.predict(frame)[0]

    probabilities = pipeline.predict_proba(frame)[0]

    decision_score = pipeline.decision_function(frame)[0]

    positive_index = list(pipeline.classes_).index(1)

    positive_probability = probabilities[positive_index]

    print("\n" + "=" * 50)
    print(case_name)
    print("=" * 50)

    print("Classes:", pipeline.classes_)
    print("Predicted class:", predicted_class)
    print("Probability estimates:", probabilities)
    print("Positive-class probability:", positive_probability)
    print("Decision function:", decision_score)
