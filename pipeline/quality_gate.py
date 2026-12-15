"""Проверка качества конкретной модели перед регистрацией."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from app.main import create_app
from pipeline.train_models import ROOT, TRAIN_PATH, EVAL_PATH, MIN_F1, evaluate, load_data, sha256


class CountingModel:
    """Считаем вызовы inference, чтобы проверить невалидные запросы."""
    def __init__(self, model):
        self.model = model
        self.calls = 0

    def predict(self, texts):
        self.calls += 1
        return self.model.predict(texts)

    def predict_proba(self, texts):
        self.calls += 1
        return self.model.predict_proba(texts)


def validate(model):
    _, eval_data = load_data()
    scores, _ = evaluate(model, eval_data)
    with EVAL_PATH.open(encoding="utf-8") as file:
        invalid_cases = [
            case for line in file if line.strip()
            if (case := json.loads(line))["kind"] == "invalid"
        ]

    counted = CountingModel(model)
    app = create_app(counted, {"model_version": "validation", "run_id": "validation"})
    results = []
    with TestClient(app) as client:
        for case in invalid_cases:
            calls_before = counted.calls
            response = client.post("/predict", json=case["input"])
            results.append({
                "id": case["id"],
                "status": response.status_code,
                "inference_calls": counted.calls - calls_before,
                "passed": response.status_code == case["expected"]["status"] and counted.calls == calls_before,
            })
        # Дополнительно проверяем, что валидный запрос проходит через API.
        example = eval_data.iloc[0]["text"]
        response = client.post("/predict", json={"text": example})
        valid_api_pass = (
            response.status_code == 200
            and response.json().get("category") == str(model.predict([example])[0])
            and bool(response.json().get("request_id"))
        )

    f1_pass = scores["macro_f1"] >= MIN_F1
    invalid_pass = len(results) == 4 and all(item["passed"] for item in results)
    return {
        "accuracy": scores["accuracy"], "macro_f1": scores["macro_f1"],
        "threshold": MIN_F1, "f1_pass": f1_pass,
        "invalid_pass": invalid_pass, "invalid_cases": results,
        "valid_api_pass": valid_api_pass,
        "passed": f1_pass and invalid_pass and valid_api_pass,
    }


def select_summary(path=None):
    if path:
        return Path(path).resolve()
    summaries = sorted((ROOT / "artifacts" / "runtime" / "tracking").glob("*/summary.json"))
    if not summaries:
        raise FileNotFoundError("Нет результатов MLflow. Запустите python -m pipeline.track_models")
    return summaries[-1]


def validate_run(summary_path, variant):
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient

    summary_path = Path(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    item = next(run for run in summary["runs"] if run["variant"] == variant)
    lineage = summary["lineage"]
    if lineage["train_sha256"] != sha256(TRAIN_PATH) or lineage["eval_sha256"] != sha256(EVAL_PATH):
        raise ValueError("Версии данных изменились. Нужно повторить эксперименты.")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()
    run = client.get_run(item["run_id"])
    if run.info.status != "FINISHED":
        raise RuntimeError("Эксперимент не завершён")
    if (run.data.tags.get("train_sha256") != lineage["train_sha256"]
            or run.data.tags.get("eval_sha256") != lineage["eval_sha256"]):
        raise ValueError("Версии данных MLflow не совпадают")

    model = mlflow.sklearn.load_model(item["model_uri"])
    result = validate(model)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    gate_dir = summary_path.parent / "gates" / variant / stamp
    gate_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "gate_id": stamp, "variant": variant,
        "run_id": item["run_id"], "model_uri": item["model_uri"],
        "git_commit": lineage["git_commit"],
        "train_sha256": lineage["train_sha256"], "eval_sha256": lineage["eval_sha256"],
        **result,
    }
    output_path = gate_dir / "gate.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    client.log_artifact(item["run_id"], str(output_path), artifact_path=f"quality_gate/{stamp}")
    print(f"Macro F1: {report['macro_f1']:.4f} (threshold={MIN_F1})")
    print(f"Invalid input: {sum(c['passed'] for c in report['invalid_cases'])}/4")
    print(f"Valid API request: {report['valid_api_pass']}")
    print("Quality gate: " + ("PASS" if report["passed"] else "BLOCKED"))
    print(f"Report: {output_path.relative_to(ROOT)}")
    return output_path, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["baseline", "candidate"], required=True)
    parser.add_argument("--summary")
    args = parser.parse_args()
    _, report = validate_run(select_summary(args.summary), args.variant)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
