"""Training, evaluation and inference for the diabetes risk model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

FEATURES = (
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
)
# In the source data a zero in these columns means "not measured", not a real value.
ZERO_MEANS_MISSING = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "diabetes.csv"
DEFAULT_MODEL_PATH = Path("models/diabetes_model.joblib")
RANDOM_STATE = 42
THRESHOLD = 0.5


@dataclass
class TrainResult:
    model: Pipeline
    cv_roc_auc: np.ndarray
    test_roc_auc: float
    test_accuracy: float
    report: str
    confusion: np.ndarray


def load_data(path: Path = DATA_PATH) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, :-1], data[:, -1].astype(int)


def zeros_to_nan(X: np.ndarray) -> np.ndarray:
    X = np.array(X, dtype=float)
    idx = [FEATURES.index(name) for name in ZERO_MEANS_MISSING]
    cols = X[:, idx]
    cols[cols == 0] = np.nan
    X[:, idx] = cols
    return X


def build_model() -> Pipeline:
    return make_pipeline(
        FunctionTransformer(zeros_to_nan),
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )


def train(test_size: float = 0.2) -> TrainResult:
    """Fit on a stratified train split and evaluate on the held-out test split."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )

    model = build_model()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_roc_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= THRESHOLD).astype(int)
    return TrainResult(
        model=model,
        cv_roc_auc=cv_roc_auc,
        test_roc_auc=roc_auc_score(y_test, proba),
        test_accuracy=accuracy_score(y_test, y_pred),
        report=classification_report(y_test, y_pred, target_names=["no diabetes", "diabetes"]),
        confusion=confusion_matrix(y_test, y_pred),
    )


def save(model: Pipeline, path: Path = DEFAULT_MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python -m diabetes_risk train` first.")
    return joblib.load(path)


def predict_risk(model: Pipeline, patient: dict[str, float | None]) -> float:
    """Return the predicted probability of diabetes for one patient.

    `patient` maps every name in FEATURES to a value; None means "not measured"
    and is imputed like the missing values in the training data.
    """
    if set(patient) != set(FEATURES):
        missing, extra = set(FEATURES) - set(patient), set(patient) - set(FEATURES)
        raise ValueError(f"Expected features {list(FEATURES)}; missing {sorted(missing)}, unknown {sorted(extra)}")

    row = []
    for name in FEATURES:
        value = patient[name]
        if value is None:
            row.append(np.nan)
            continue
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a non-negative number, got {value}")
        if value == 0 and name in ZERO_MEANS_MISSING:
            raise ValueError(f"{name} must be positive (zero means 'not measured' in this dataset)")
        row.append(float(value))

    return float(model.predict_proba(np.array([row]))[0, 1])
