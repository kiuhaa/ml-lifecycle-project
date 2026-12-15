"""Регистрируем только прошедшую Quality Gate модель."""
import argparse
import json
import os
from pathlib import Path

from app.main import MODEL_NAME
from pipeline.train_models import TRAIN_PATH, EVAL_PATH, sha256
from pipeline.quality_gate import select_summary


def publish(gate_path):
    import mlflow
    from mlflow.tracking import MlflowClient

    report = json.loads(Path(gate_path).read_text(encoding="utf-8"))
    if not report["passed"]:
        raise RuntimeError("Выпуск заблокирован Quality Gate")
    if report["train_sha256"] != sha256(TRAIN_PATH) or report["eval_sha256"] != sha256(EVAL_PATH):
        raise RuntimeError("Данные изменились после проверки")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()
    run = client.get_run(report["run_id"])
    if run.info.status != "FINISHED":
        raise RuntimeError("Нельзя выпускать незавершенный эксперимент")
    if (run.data.tags.get("train_sha256") != report["train_sha256"]
            or run.data.tags.get("eval_sha256") != report["eval_sha256"]):
        raise RuntimeError("Версии данных не совпадают с run")

    # Повторный запуск для того же run не создаёт лишнюю версию.
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    existing = next((v for v in versions if v.run_id == report["run_id"]), None)
    if existing is None:
        registered = mlflow.register_model(report["model_uri"], MODEL_NAME)
    else:
        registered = existing

    version = str(registered.version)
    client.set_model_version_tag(MODEL_NAME, version, "quality_gate", "passed")
    client.set_model_version_tag(MODEL_NAME, version, "eval_sha256", report["eval_sha256"])
    client.set_model_version_tag(MODEL_NAME, version, "git_commit", report["git_commit"])
    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    result = {
        "model_name": MODEL_NAME, "model_version": version, "run_id": report["run_id"],
        "alias": "champion", "macro_f1": report["macro_f1"], "gate_id": report["gate_id"],
    }
    release_path = Path(gate_path).parent / "release.json"
    release_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Published: {MODEL_NAME} v{version}")
    print(f"Run ID: {result['run_id']}")
    print("Alias: champion")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["baseline", "candidate"], default="candidate")
    parser.add_argument("--gate", help="Явный путь к gate.json")
    args = parser.parse_args()
    if args.gate:
        gate_path = Path(args.gate)
    else:
        summary_path = select_summary()
        gates = sorted((summary_path.parent / "gates" / args.variant).glob("*/gate.json"))
        if not gates:
            raise FileNotFoundError("Сначала запустите Quality Gate")
        gate_path = gates[-1]
    publish(gate_path)


if __name__ == "__main__":
    main()
