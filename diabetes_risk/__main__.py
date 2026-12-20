"""Command-line interface: `python -m diabetes_risk {train,predict}`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import model as m

# (feature, CLI option, help, required)
PREDICT_OPTIONS = (
    ("Pregnancies", "--pregnancies", "number of pregnancies", True),
    ("Glucose", "--glucose", "plasma glucose 2 h after an oral glucose tolerance test, mg/dL", True),
    ("BloodPressure", "--blood-pressure", "diastolic blood pressure, mm Hg", True),
    ("SkinThickness", "--skin-thickness", "triceps skinfold thickness, mm (optional)", False),
    ("Insulin", "--insulin", "2-hour serum insulin, μU/mL (optional)", False),
    ("BMI", "--bmi", "body mass index, kg/m²", True),
    ("DiabetesPedigreeFunction", "--pedigree", "diabetes pedigree function (family history score)", True),
    ("Age", "--age", "age, years", True),
)


def cmd_train(args: argparse.Namespace) -> int:
    result = m.train()
    m.save(result.model, args.model_path)

    print(f"5-fold CV ROC AUC (train split): {result.cv_roc_auc.mean():.3f} ± {result.cv_roc_auc.std():.3f}")
    print(f"Test ROC AUC: {result.test_roc_auc:.3f}")
    print(f"Test accuracy (threshold {m.THRESHOLD}): {result.test_accuracy:.3f}\n")
    print(result.report)
    print("Confusion matrix (rows = true, columns = predicted; no diabetes, diabetes):")
    print(result.confusion)
    print(f"\nModel saved to {args.model_path}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    patient = {feature: getattr(args, feature) for feature, *_ in PREDICT_OPTIONS}
    try:
        model = m.load(args.model_path)
        risk = m.predict_risk(model, patient)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    verdict = "high" if risk >= m.THRESHOLD else "low"
    print(f"Diabetes risk: {risk:.1%} ({verdict})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="diabetes_risk", description="Diabetes risk prediction (Pima Indians data)")
    parser.add_argument("--model-path", type=Path, default=m.DEFAULT_MODEL_PATH, help="where the model is stored")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("train", help="train the model and print evaluation metrics").set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="estimate the diabetes risk of one patient")
    for feature, option, help_text, required in PREDICT_OPTIONS:
        p.add_argument(option, dest=feature, type=float, required=required, default=None, help=help_text)
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
