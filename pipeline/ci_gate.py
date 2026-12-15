"""Quality Gate для CI: реальные обучение и eval, без сервера MLflow."""
import argparse
import json

from pipeline.train_models import build_models, load_data
from pipeline.quality_gate import validate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["baseline", "candidate"], default="candidate")
    args = parser.parse_args()
    train, _ = load_data()
    model = build_models()[args.variant]
    model.fit(train["text"], train["category"])
    report = validate(model)
    print(json.dumps({"variant": args.variant, **report}, ensure_ascii=False, indent=2))
    print("Quality gate: " + ("PASS" if report["passed"] else "BLOCKED"))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
