# Diabetes Risk Prediction

Estimates the probability that a patient has diabetes from eight routine medical measurements,
using the [Pima Indians Diabetes dataset](https://www.openml.org/d/37).

The model is a scikit-learn pipeline: zeros that mean "not measured" → median imputation →
`StandardScaler` → `LogisticRegression`.

> Educational project. The output is not a diagnosis and must not be used for medical decisions.

## Data

`data/diabetes.csv` holds 768 records of female patients of Pima Indian heritage, aged 21 or older.
268 of them (34.9%) have diabetes. The original owner of the data is the National Institute of
Diabetes and Digestive and Kidney Diseases. The file was converted from
[OpenML dataset 37](https://www.openml.org/d/37), licence "Public", which originally came from the
UCI Machine Learning Repository. The conversion renamed the columns and encoded the class as
`Outcome` (1 = diabetes).

| Column | Meaning |
|---|---|
| `Pregnancies` | number of pregnancies |
| `Glucose` | plasma glucose 2 h after an oral glucose tolerance test, mg/dL |
| `BloodPressure` | diastolic blood pressure, mm Hg |
| `SkinThickness` | triceps skinfold thickness, mm |
| `Insulin` | 2-hour serum insulin, μU/mL |
| `BMI` | body mass index, kg/m² |
| `DiabetesPedigreeFunction` | score of diabetes history in relatives |
| `Age` | age, years |
| `Outcome` | 1 = diabetes, 0 = no diabetes |

A zero in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` or `BMI` marks a missing
measurement. Insulin is missing in 374 rows and skin thickness in 227. The pipeline replaces these
zeros with the median of the training data.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Usage

Run the commands from the repository root.

Train the model (stratified 80/20 split, `random_state=42`) and print the metrics:

```bash
python -m diabetes_risk train
```

```
5-fold CV ROC AUC (train split): 0.843 ± 0.019
Test ROC AUC: 0.813
Test accuracy (threshold 0.5): 0.708
```

At the 0.5 threshold the model finds 50% of the diabetic patients in the test split, with 60%
precision. A screening tool would need a lower threshold, which trades precision for recall.

The model is saved to `models/diabetes_model.joblib`. To change the path, put `--model-path PATH`
before the subcommand.

Estimate the risk for one patient. `--skin-thickness` and `--insulin` are optional and are imputed
if left out:

```bash
python -m diabetes_risk predict --pregnancies 6 --glucose 148 --blood-pressure 72 \
    --bmi 33.6 --pedigree 0.627 --age 50
```

```
Diabetes risk: 70.2% (high)
```

## Tests

```bash
python -m pytest
```

## Project structure

```
data/diabetes.csv   # dataset
diabetes_risk/
  model.py          # data loading, training, evaluation, saving/loading, prediction
  __main__.py       # command-line interface
tests/
  test_model.py
```
