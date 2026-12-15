"""Шаги воспроизводимого pipeline для запуска из CLI и Airflow."""
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from pipeline.train_models import (
    ROOT, TRAIN_PATH, EVAL_PATH, SEED, MIN_F1,
    build_models, git_commit, load_data, sha256,
)


def write_json(path, value):
    """Атомарная запись: незавершённый шаг не оставляет готовый отчёт."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def current_inputs():
    from pipeline.track_models import git_is_dirty
    commit = git_commit()
    if not commit or git_is_dirty():
        raise RuntimeError("Нужен чистый Git commit: сохраните изменения и выполните git commit.")
    return {
        "git_commit": commit,
        "git_dirty": False,
        "train_sha256": sha256(TRAIN_PATH),
        "eval_sha256": sha256(EVAL_PATH),
        "f1_threshold": MIN_F1,
    }


def check_inputs(prepared):
    if prepared["inputs"] != current_inputs():
        raise RuntimeError("Код или данные изменились во время pipeline; запустите новый DAG run.")


def prepare(run_dir, variant):
    train, eval_data = load_data()
    prepared = {
        "variant": variant,
        "inputs": current_inputs(),
        "train_count": len(train),
        "eval_valid_count": len(eval_data),
        "seed": SEED,
    }
    path = run_dir / "prepared.json"
    if path.exists() and read_json(path) != prepared:
        raise RuntimeError("Входы этого запуска уже зафиксированы.")
    write_json(path, prepared)
    print(f"Prepared: {path}")


def evaluate(run_dir):
    import os
    import mlflow
    from pipeline.track_models import EXPERIMENT, log_experiment

    prepared = read_json(run_dir / "prepared.json")
    check_inputs(prepared)
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        print(f"Reusing completed evaluation: {summary_path}")
        return
    train, eval_data = load_data()
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    experiment = mlflow.set_experiment(EXPERIMENT)
    lineage = {
        **prepared["inputs"],
        "python": platform.python_version(),
        "versions": {
            name: version(name)
            for name in ("mlflow", "scikit-learn", "numpy", "pandas", "joblib", "SQLAlchemy")
        },
        "seed": SEED,
        "train_count": len(train),
        "eval_valid_count": len(eval_data),
        "command": "python -m pipeline.workflow evaluate",
    }
    # Отдельная папка каждой попытки защищает результаты предыдущей.
    attempt_dir = run_dir / "evaluations" / uuid4().hex
    attempt_dir.mkdir(parents=True)
    runs = [
        log_experiment(name, model, train, eval_data, attempt_dir, lineage)
        for name, model in build_models().items()
    ]
    check_inputs(prepared)
    write_json(summary_path, {
        "experiment_id": experiment.experiment_id,
        "experiment": EXPERIMENT,
        "lineage": lineage,
        "f1_threshold": MIN_F1,
        "runs": runs,
    })
    print(f"Evaluation: {summary_path}")


def validate(run_dir):
    from pipeline.quality_gate import validate_run
    prepared = read_json(run_dir / "prepared.json")
    check_inputs(prepared)
    gate_path, report = validate_run(run_dir / "summary.json", prepared["variant"])
    # Сохраняем точный отчёт этого запуска, а не последний отчёт из каталога.
    write_json(run_dir / "validation.json", {"gate": str(gate_path), "passed": report["passed"]})
    if not report["passed"]:
        raise SystemExit(1)


def publish(run_dir):
    from pipeline.publish import publish as publish_model
    prepared = read_json(run_dir / "prepared.json")
    check_inputs(prepared)
    validation = read_json(run_dir / "validation.json")
    if not validation["passed"]:
        raise RuntimeError("Quality Gate заблокировал публикацию")
    gate_path = Path(validation["gate"])
    report = read_json(gate_path)
    summary = read_json(run_dir / "summary.json")
    expected = next(run for run in summary["runs"] if run["variant"] == prepared["variant"])
    if report["run_id"] != expected["run_id"]:
        raise RuntimeError("Отчёт не соответствует выбранному MLflow run")
    release = publish_model(gate_path)
    write_json(run_dir / "release.json", release)
    print(f"Release: {run_dir / 'release.json'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "evaluate", "validate", "publish"])
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--variant", choices=["baseline", "candidate"], default="candidate")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if args.step == "prepare":
        prepare(run_dir, args.variant)
    else:
        {"evaluate": evaluate, "validate": validate, "publish": publish}[args.step](run_dir)


if __name__ == "__main__":
    main()
