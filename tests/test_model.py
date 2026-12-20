import numpy as np
import pytest

from diabetes_risk import model as m
from diabetes_risk.__main__ import main

HIGH_RISK = {
    "Pregnancies": 6, "Glucose": 180, "BloodPressure": 80, "SkinThickness": 35,
    "Insulin": 200, "BMI": 38.0, "DiabetesPedigreeFunction": 0.9, "Age": 50,
}  # fmt: skip
LOW_RISK = {
    "Pregnancies": 1, "Glucose": 85, "BloodPressure": 66, "SkinThickness": 29,
    "Insulin": 60, "BMI": 24.0, "DiabetesPedigreeFunction": 0.2, "Age": 25,
}  # fmt: skip


@pytest.fixture(scope="module")
def trained():
    return m.train()


def test_dataset_shape():
    X, y = m.load_data()
    assert X.shape == (768, len(m.FEATURES))
    assert y.sum() == 268


def test_zeros_become_missing_only_where_impossible():
    X = np.zeros((1, len(m.FEATURES)))
    out = m.zeros_to_nan(X)[0]
    for i, name in enumerate(m.FEATURES):
        assert np.isnan(out[i]) == (name in m.ZERO_MEANS_MISSING)


def test_model_quality(trained):
    assert trained.cv_roc_auc.mean() >= 0.8
    assert trained.test_roc_auc >= 0.78


def test_risk_ordering(trained):
    high = m.predict_risk(trained.model, HIGH_RISK)
    low = m.predict_risk(trained.model, LOW_RISK)
    assert 0 <= low < m.THRESHOLD <= high <= 1


def test_unmeasured_features_are_imputed(trained):
    risk = m.predict_risk(trained.model, {**LOW_RISK, "SkinThickness": None, "Insulin": None})
    assert 0 <= risk < m.THRESHOLD


@pytest.mark.parametrize(
    "patient",
    [
        {**LOW_RISK, "Age": -1},
        {**LOW_RISK, "BMI": float("nan")},
        {**LOW_RISK, "Glucose": 0},
        {k: v for k, v in LOW_RISK.items() if k != "Age"},
        {**LOW_RISK, "Weight": 70},
    ],
)
def test_rejects_invalid_input(trained, patient):
    with pytest.raises(ValueError):
        m.predict_risk(trained.model, patient)


def test_cli_train_then_predict(tmp_path, capsys):
    model_path = tmp_path / "model.joblib"
    assert main(["--model-path", str(model_path), "train"]) == 0
    assert model_path.exists()

    args = ["--pregnancies", "6", "--glucose", "180", "--blood-pressure", "80", "--bmi", "38", "--pedigree", "0.9", "--age", "50"]
    assert main(["--model-path", str(model_path), "predict", *args]) == 0
    assert "(high)" in capsys.readouterr().out


def test_cli_predict_without_model(tmp_path, capsys):
    args = ["--pregnancies", "1", "--glucose", "85", "--blood-pressure", "66", "--bmi", "24", "--pedigree", "0.2", "--age", "25"]
    assert main(["--model-path", str(tmp_path / "missing.joblib"), "predict", *args]) == 1
    assert "Run `python -m diabetes_risk train` first" in capsys.readouterr().err
