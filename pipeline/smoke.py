"""Smoke-test уже работающего FastAPI, в том числе в Docker."""
import argparse
import json

import httpx


def smoke(url, expected_version=None):
    with httpx.Client(base_url=url.rstrip("/"), timeout=15, trust_env=False) as client:
        health = client.get("/health")
        health.raise_for_status()
        assert health.json()["status"] == "ok", "Сервис не готов"

        version = client.get("/version")
        version.raise_for_status()
        metadata = version.json()
        assert metadata["model_version"], "Не указана версия модели"
        if expected_version is not None:
            assert metadata["model_version"] == expected_version, "Загружена не та версия"

        prediction = client.post("/predict", json={"text": "Не могу подключиться к корпоративному VPN"})
        prediction.raise_for_status()
        result = prediction.json()
        assert prediction.status_code == 200 and result["category"] == "network"
        assert 0 <= result["confidence"] <= 1
        assert result["model_version"] == metadata["model_version"]
        assert result["request_id"] == prediction.headers["X-Request-ID"]

        invalid = client.post("/predict", json={"text": ""})
        assert invalid.status_code == 422, "Пустой запрос должен быть отклонён"
        assert invalid.json()["request_id"] == invalid.headers["X-Request-ID"]

        return {
            "health": health.status_code,
            "version": metadata,
            "prediction": result,
            "invalid_status": invalid.status_code,
            "passed": True,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--version")
    args = parser.parse_args()
    report = smoke(args.url, args.version)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Smoke test: PASS")


if __name__ == "__main__":
    main()
