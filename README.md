<div align="center">

# 🩺 Diabetes Risk Prediction

**Estimate the probability of diabetes from eight routine medical measurements.**

[![Tests](https://github.com/ssivitskii/diabetes-risk-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/ssivitskii/diabetes-risk-prediction/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![Test ROC AUC](https://img.shields.io/badge/test%20ROC%20AUC-0.813-6C5CE7)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<img src="docs/overview.png" alt="Logistic regression coefficients per feature and the ROC curve on the test set" width="860">

</div>

> [!WARNING]
> This is an educational project. Its output is not a diagnosis and must not be used for medical decisions.

## ✨ Overview

Given glucose, BMI, age and a few other measurements, the model returns the patient's estimated
probability of diabetes and flags it as high or low.

- **Model:** scikit-learn pipeline: zeros that mean "not measured" → median imputation → `StandardScaler` → `LogisticRegression`
- **Data:** the [Pima Indians Diabetes dataset](https://www.openml.org/d/37): 768 patients, 268 of them with diabetes, shipped in `data/`
- **Evaluation:** stratified 80/20 train/test split, 5-fold cross-validated ROC AUC on the training part
- **Interface:** a small command-line tool with `train` and `predict` commands. Measurements that are often not taken can be left out

## 🚀 Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/ssivitskii/diabetes-risk-prediction.git
cd diabetes-risk-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m diabetes_risk train
python -m diabetes_risk predict --pregnancies 6 --glucose 148 --blood-pressure 72 \
    --bmi 33.6 --pedigree 0.627 --age 50
```

## 🛠 Usage

Run the commands from the repository root.

### Train

```bash
python -m diabetes_risk train
```

```text
5-fold CV ROC AUC (train split): 0.843 ± 0.019
Test ROC AUC: 0.813
Test accuracy (threshold 0.5): 0.708
...
Model saved to models/diabetes_model.joblib
```

The full output also includes a per-class report and the confusion matrix.

### Predict

```bash
python -m diabetes_risk predict --pregnancies 6 --glucose 148 --blood-pressure 72 \
    --bmi 33.6 --pedigree 0.627 --age 50
```

```text
Diabetes risk: 70.2% (high)
```

| Option | Measurement | Required |
|---|---|:---:|
| `--pregnancies` | number of pregnancies | ✓ |
| `--glucose` | plasma glucose 2 h after an oral glucose tolerance test, mg/dL | ✓ |
| `--blood-pressure` | diastolic blood pressure, mm Hg | ✓ |
| `--skin-thickness` | triceps skinfold thickness, mm | |
| `--insulin` | 2-hour serum insulin, μU/mL | |
| `--bmi` | body mass index, kg/m² | ✓ |
| `--pedigree` | diabetes pedigree function, a score of diabetes in relatives | ✓ |
| `--age` | age, years | ✓ |

A left-out optional measurement is filled in with the training median, the same way as the
missing values in the data. A risk of 50% or more is reported as *high*.

Use `--model-path PATH` before the command to store or load the model elsewhere,
for example `python -m diabetes_risk --model-path my_model.joblib train`.

## 📊 Results

Held-out test set of 154 patients (54 with diabetes), `random_state=42`:

| Class       | Precision | Recall | F1-score |
|-------------|:---------:|:------:|:--------:|
| no diabetes |   0.75    |  0.82  |   0.78   |
| diabetes    |   0.60    |  0.50  |   0.55   |
| **ROC AUC** | | | **0.813** |
| **Accuracy** | | | **0.708** |

Confusion matrix: of 54 patients with diabetes, 27 are flagged and 27 are missed. 18 of the 100
healthy patients are flagged by mistake.

Glucose has by far the largest effect on the risk, followed by BMI and the number of
pregnancies (see the plot above). At the 0.5 threshold the model finds only half of the patients
with diabetes. A screening tool would need a lower threshold, which catches more of them at the
cost of more false alarms.

## 📚 Data

`data/diabetes.csv` holds 768 records of female patients of Pima Indian heritage, aged 21 or
older. The original owner of the data is the National Institute of Diabetes and Digestive and
Kidney Diseases. The file was converted from [OpenML dataset 37](https://www.openml.org/d/37)
(licence "Public"), which originally came from the UCI Machine Learning Repository. The
conversion gave the columns readable names and encoded the class as `Outcome` (1 = diabetes).

A zero in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` or `BMI` means the value was not
measured. Insulin is missing in 374 rows and skin thickness in 227.

## 🧪 Tests

```bash
python -m pytest
```

The tests cover the dataset, model quality, the risk of typical patients, imputation of
missing measurements, input validation and the CLI end to end. They also run on every push
via GitHub Actions on Python 3.11–3.13.

## 📁 Project structure

```text
diabetes-risk-prediction/
├── data/
│   └── diabetes.csv    # Pima Indians Diabetes dataset
├── diabetes_risk/
│   ├── model.py        # data loading, training, evaluation, saving/loading, prediction
│   └── __main__.py     # command-line interface
├── tests/
│   └── test_model.py
├── docs/
│   └── overview.png
├── requirements.txt
├── requirements-dev.txt
└── LICENSE
```

## 📄 License

The code is released under the [MIT License](LICENSE). The dataset keeps its original terms (see [Data](#-data)).
