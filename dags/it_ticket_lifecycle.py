"""Airflow DAG: обучение, quality gate и выпуск классификатора IT-заявок."""
import hashlib
import subprocess

import pendulum
from airflow.decorators import dag, task
from airflow.operators.python import get_current_context

PROJECT_DIR = "/workspace"
PROJECT_PYTHON = "/home/airflow/project-venv/bin/python"


def run_step(step, run_dir, variant="candidate"):
    subprocess.run(
        [PROJECT_PYTHON, "-m", "pipeline.workflow", step,
         "--run-dir", run_dir, "--variant", variant],
        cwd=PROJECT_DIR,
        check=True,
    )


@dag(
    dag_id="it_ticket_lifecycle",
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    params={"variant": "candidate"},
    tags=["ml", "it-tickets"],
)
def it_ticket_lifecycle():
    @task
    def prepare():
        context = get_current_context()
        run = context["dag_run"]
        variant = run.conf.get("variant", "candidate")
        if variant not in ("baseline", "candidate"):
            raise ValueError("variant должен быть baseline или candidate")
        key = hashlib.sha256(run.run_id.encode()).hexdigest()[:20]
        run_dir = f"{PROJECT_DIR}/artifacts/runtime/dag_runs/{key}"
        run_step("prepare", run_dir, variant)
        return run_dir

    @task
    def evaluate(run_dir):
        run_step("evaluate", run_dir)
        return run_dir

    @task
    def validate(run_dir):
        run_step("validate", run_dir)
        return run_dir

    @task
    def publish(run_dir):
        run_step("publish", run_dir)

    publish(validate(evaluate(prepare())))


it_ticket_lifecycle()
