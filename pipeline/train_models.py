"""Train two IT ticket classifiers and evaluate them on the fixed eval set."""
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "train.csv"
EVAL_PATH = ROOT / "eval" / "cases_v1.jsonl"
LABELS = ["network", "access", "hardware", "software"]
SEED = 42
MIN_F1 = 0.75


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit():
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def load_data():
    train = pd.read_csv(TRAIN_PATH)
    with EVAL_PATH.open(encoding="utf-8") as file:
        cases = [json.loads(line) for line in file if line.strip()]

    valid = [case for case in cases if case["kind"] != "invalid"]
    eval_data = pd.DataFrame([
        {
            "id": case["id"],
            "text": case["input"]["text"],
            "category": case["expected"]["category"],
        }
        for case in valid
    ])
    if set(train["category"]) != set(LABELS) or set(eval_data["category"]) != set(LABELS):
        raise ValueError("Train and eval must contain all four categories")
    if train["text"].isna().any() or eval_data["text"].isna().any():
        raise ValueError("Missing ticket text")
    if set(train["text"].str.strip().str.casefold()) & set(eval_data["text"].str.strip().str.casefold()):
        raise ValueError("Train/eval overlap detected")

    return train, eval_data


def build_models():
    return {
        "baseline": Pipeline([
            ("features", CountVectorizer()),
            ("classifier", MultinomialNB(alpha=1.0)),
        ]),
        "candidate": Pipeline([
            # Character n-grams handle Russian word endings and small typos.
            ("features", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ("classifier", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]),
    }


def evaluate(model, eval_data):
    predictions = model.predict(eval_data["text"])
    probabilities = model.predict_proba(eval_data["text"])
    scores = {
        "accuracy": float(accuracy_score(eval_data["category"], predictions)),
        "macro_f1": float(f1_score(
            eval_data["category"], predictions, labels=LABELS,
            average="macro", zero_division=0,
        )),
        "confusion_matrix": confusion_matrix(
            eval_data["category"], predictions, labels=LABELS
        ).tolist(),
        "per_class": classification_report(
            eval_data["category"], predictions, labels=LABELS,
            output_dict=True, zero_division=0,
        ),
    }
    details = eval_data.copy()
    details["prediction"] = predictions
    details["confidence"] = probabilities.max(axis=1)
    details["correct"] = details["category"] == details["prediction"]
    return scores, details


def main():
    train, eval_data = load_data()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_dir = ROOT / "artifacts" / "runtime" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "run_id": run_id,
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "dependencies": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "seed": SEED,
        "train_sha256": sha256(TRAIN_PATH),
        "eval_sha256": sha256(EVAL_PATH),
        "train_cases": len(train),
        "eval_valid_cases": len(eval_data),
        "labels": LABELS,
        "macro_f1_threshold": MIN_F1,
        "models": {},
    }
    print(f"Train: {len(train)}, valid eval: {len(eval_data)}")
    for name, model in build_models().items():
        model.fit(train["text"], train["category"])
        scores, details = evaluate(model, eval_data)

        model_path = run_dir / f"{name}.joblib"
        joblib.dump(model, model_path)
        details.to_csv(run_dir / f"{name}_predictions.csv", index=False, encoding="utf-8")
        report["models"][name] = {
            "metrics": scores,
            "model_file": model_path.name,
            "model_sha256": sha256(model_path),
            "features": type(model.named_steps["features"]).__name__,
            "classifier": type(model.named_steps["classifier"]).__name__,
            "macro_f1_pass": scores["macro_f1"] >= MIN_F1,
        }

        print(
            f"{name}: accuracy={scores['accuracy']:.4f}, "
            f"macro_f1={scores['macro_f1']:.4f}, "
            f"passes F1 threshold={scores['macro_f1'] >= MIN_F1}"
        )

    with (run_dir / "report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    print(f"Results: {run_dir.relative_to(ROOT)}")
    print("Only valid ML cases evaluated; invalid-input and full release checks come later.")


if __name__ == "__main__":
    main()
