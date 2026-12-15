"""Проверка выпущенной модели, сбор безопасных логов и метрик."""
import argparse
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import sleep
from uuid import uuid4

import httpx
import numpy as np
from sklearn.metrics import f1_score

from pipeline.train_models import ROOT, EVAL_PATH, LABELS, MIN_F1, sha256

# Учебный ориентир для проверки локального сервиса.
MAX_P95_MS = 250.0


def send_requests(url):
    with EVAL_PATH.open(encoding="utf-8") as file:
        cases = [json.loads(line) for line in file if line.strip()]
    results = []
    with httpx.Client(base_url=url.rstrip("/"), timeout=15, trust_env=False) as client:
        version = client.get("/version")
        version.raise_for_status()
        release = version.json()
        for case in cases:
            response = client.post("/predict", json=case["input"])
            try:
                body = response.json()
            except ValueError:
                body = {}
            results.append({
                "id": case["id"],
                "kind": case["kind"],
                "expected_status": case["expected"]["status"],
                "expected_category": case["expected"].get("category"),
                "status": response.status_code,
                "category": body.get("category"),
                "response_version": body.get("model_version"),
                "request_id": response.headers.get("X-Request-ID"),
            })
    return release, results


def docker_logs():
    result = subprocess.run(
        ["docker", "compose", "logs", "--no-color", "api"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        errors="replace", check=True,
    )
    return result.stdout + "\n" + result.stderr


def match_logs(log_text, results):
    """Берём только JSON-записи текущей проверки по request_id."""
    ids = {item["request_id"] for item in results if item["request_id"]}
    logs = {}
    for line in log_text.splitlines():
        # Docker/uvicorn добавляют к сообщению текстовый префикс.
        offset = line.find('{"request_id":')
        if offset == -1:
            continue
        try:
            event, _ = json.JSONDecoder().raw_decode(line[offset:])
        except ValueError:
            continue
        if event.get("request_id") in ids and event.get("path") == "/predict":
            logs[event["request_id"]] = event
    return logs


def summarize(release, results, logs):
    valid = [item for item in results if item["kind"] != "invalid"]
    invalid = [item for item in results if item["kind"] == "invalid"]
    wrong_status = sum(item["status"] != item["expected_status"] for item in results)
    status_counts = dict(Counter(str(item["status"]) for item in results))
    logged = [logs[item["request_id"]] for item in results if item["request_id"] in logs]
    latency = [event["latency_ms"] for event in logged]
    inference = [event["inference_ms"] for event in logged if event.get("inference_ms") is not None]
    valid_success = all(item["status"] == 200 and item["category"] in LABELS for item in valid)
    macro_f1 = (
        float(f1_score(
            [item["expected_category"] for item in valid],
            [item["category"] for item in valid],
            labels=LABELS, average="macro", zero_division=0,
        ))
        if valid and valid_success else None
    )
    p95 = round(float(np.percentile(latency, 95)), 3) if latency else None
    version_ok = (
        all(event["model_version"] == release["model_version"] for event in logged)
        and all(item["response_version"] == release["model_version"]
                for item in valid if item["status"] == 200)
    )
    invalid_no_inference = all(
        item["request_id"] in logs
        and logs[item["request_id"]].get("inference_ms") is None
        and "inference_ms" in logs[item["request_id"]]
        for item in invalid
    )
    logs_ok = len(logged) == len(results) and len(logs) == len(results)
    alerts = []
    if macro_f1 is None or macro_f1 < MIN_F1:
        alerts.append("quality_below_threshold")
    if wrong_status:
        alerts.append("unexpected_http_status")
    if p95 is None or p95 > MAX_P95_MS:
        alerts.append("latency_above_threshold_or_missing")
    if not logs_ok or not version_ok:
        alerts.append("request_log_or_model_version_mismatch")
    if not invalid_no_inference:
        alerts.append("invalid_input_inference_check_failed")
    return {
        "release": release,
        "eval_sha256": sha256(EVAL_PATH),
        "requests": len(results),
        "status_counts": status_counts,
        "expected_invalid": len(invalid),
        "unexpected_statuses": wrong_status,
        "unexpected_error_rate": wrong_status / len(results) if results else None,
        "correct_valid": sum(item["category"] == item["expected_category"] for item in valid),
        "valid_count": len(valid),
        "macro_f1": macro_f1,
        "macro_f1_threshold": MIN_F1,
        "latency_p50_ms": round(float(median(latency)), 3) if latency else None,
        "latency_p95_ms": p95,
        "p95_threshold_ms": MAX_P95_MS,
        "inference_p50_ms": round(float(median(inference)), 3) if inference else None,
        "matched_request_logs": len(logged),
        "version_consistent": version_ok,
        "invalid_no_inference": invalid_no_inference,
        "alerts": alerts,
        "passed": not alerts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--log-file", type=Path, help="Для проверки с локального uvicorn вместо Docker.")
    args = parser.parse_args()
    release, results = send_requests(args.url)
    # Docker может записать последнюю строку с небольшой задержкой.
    for attempt in range(3):
        text = args.log_file.read_text(encoding="utf-8") if args.log_file else docker_logs()
        logs = match_logs(text, results)
        if len(logs) == len(results):
            break
        if attempt < 2:
            sleep(0.5)
    report = summarize(release, results, logs)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    directory = ROOT / "artifacts" / "runtime" / "monitoring" / stamp
    directory.mkdir(parents=True)
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (directory / "requests.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (directory / "requests.jsonl").write_text(
        "\n".join(json.dumps(log, ensure_ascii=False) for log in logs.values()) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Monitoring: " + ("PASS" if report["passed"] else "ALERT"))
    print(f"Reports: {directory.relative_to(ROOT)}")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
