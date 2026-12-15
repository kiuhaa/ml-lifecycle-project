"""Log the two classification experiments to the local MLflow tracking server."""
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import mlflow
import numpy as np
from mlflow.models import infer_signature
import mlflow.sklearn

from pipeline.train_models import (
    ROOT, TRAIN_PATH, EVAL_PATH, SEED, MIN_F1, LABELS,
    sha256, git_commit, load_data, build_models, evaluate,
)

EXPERIMENT = "it-ticket-classification"


def git_is_dirty():
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    return bool(result.stdout.strip())


def model_parameters(model):
    features = model.named_steps["features"]
    classifier = model.named_steps["classifier"]
    params = {
        "feature_type": type(features).__name__,
        "classifier": type(classifier).__name__,
        "analyzer": features.analyzer,
        "ngram_range": str(features.ngram_range),
        "lowercase": features.lowercase,
    }
    for key in ("alpha", "C", "max_iter", "random_state"):
        if key in classifier.get_params():
            params[key] = classifier.get_params()[key]
    return params


def log_experiment(name, model, train, eval_data, output_dir, lineage):
    """Fit one model, evaluate valid cases and save its MLflow run."""
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({
            "model_variant": name,
            "git_commit": lineage["git_commit"],
            "git_dirty": str(lineage["git_dirty"]),
            "train_sha256": lineage["train_sha256"],
            "eval_sha256": lineage["eval_sha256"],
            "eval_version": "v1",
            "command": lineage.get("command", "python -m pipeline.track_models"),
        })
        mlflow.log_params({
            **model_parameters(model),
            "seed": SEED,
            "train_count": len(train),
            "eval_count": len(eval_data),
            "macro_f1_threshold": MIN_F1,
        })

        model.fit(train["text"], train["category"])
        scores, predictions = evaluate(model, eval_data)
        mlflow.log_metrics({
            "accuracy": scores["accuracy"],
            "macro_f1": scores["macro_f1"],
        })

        model_dir = output_dir / name
        model_dir.mkdir()
        predictions.to_csv(model_dir / "predictions.csv", index=False, encoding="utf-8")
        with (model_dir / "evaluation.json").open("w", encoding="utf-8") as file:
            json.dump({"labels": LABELS, **scores}, file, ensure_ascii=False, indent=2)
        mlflow.log_artifacts(str(model_dir), artifact_path="evaluation")
        mlflow.log_dict(lineage, "lineage.json")
        mlflow.log_artifact(str(ROOT / "requirements.txt"), artifact_path="environment")
        mlflow.log_text(
            subprocess.check_output(
                [sys.executable, "-m", "pip", "freeze"], cwd=ROOT, text=True
            ),
            "environment/pip-freeze.txt",
        )
        # Save the model together with its text preprocessing.
        model_dependencies = [
            "mlflow", "scikit-learn", "numpy", "pandas", "joblib", "scipy",
            "cloudpickle", "threadpoolctl",
        ]
        example = np.array(["Не работает корпоративный VPN"], dtype=str)
        signature = infer_signature(example, model.predict(example).astype(str))
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=signature,
            input_example=example,
            pip_requirements=[f"{pkg}=={version(pkg)}" for pkg in model_dependencies],
        )
        run_id = run.info.run_id
        result = {
            "variant": name,
            "run_id": run_id,
            "model_uri": f"runs:/{run_id}/model",
            "accuracy": scores["accuracy"],
            "macro_f1": scores["macro_f1"],
            "f1_threshold_pass": scores["macro_f1"] >= MIN_F1,
        }
        print(f"{name}: accuracy={result['accuracy']:.4f}, macro_f1={result['macro_f1']:.4f}")
        print(f"MLflow run ID: {run_id}")
        return result


def main():
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    commit = git_commit()
    if not commit:
        raise RuntimeError("Make a Git commit before logging experiments.")
    dirty = git_is_dirty()
    if dirty:
        print("WARNING: Git working tree is not clean. Commit source changes before official runs.")

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(EXPERIMENT)
    train, eval_data = load_data()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output_dir = ROOT / "artifacts" / "runtime" / "tracking" / stamp
    output_dir.mkdir(parents=True, exist_ok=False)
    lineage = {
        "git_commit": commit,
        "git_dirty": dirty,
        "train_sha256": sha256(TRAIN_PATH),
        "eval_sha256": sha256(EVAL_PATH),
        "python": platform.python_version(),
        "versions": {
            name: version(name)
            for name in ("mlflow", "scikit-learn", "numpy", "pandas", "joblib", "SQLAlchemy")
        },
        "seed": SEED,
        "train_count": len(train),
        "eval_valid_count": len(eval_data),
    }
    results = [
        log_experiment(name, model, train, eval_data, output_dir, lineage)
        for name, model in build_models().items()
    ]
    summary = {
        "experiment_id": experiment.experiment_id,
        "experiment": EXPERIMENT,
        "lineage": lineage,
        "f1_threshold": MIN_F1,
        "runs": results,
        "note": "The F1 threshold alone is not the full release gate.",
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    print(f"Summary: {output_dir.relative_to(ROOT) / 'summary.json'}")


if __name__ == "__main__":
    main()
