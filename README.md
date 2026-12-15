# Классификация IT-заявок

Индивидуальный проект по дисциплине «Жизненный цикл ML и LLM моделей».
Вариант В — небольшая ML-модель, работающая на CPU.

## Задача

Пользователь — оператор первой линии IT-поддержки. Сервис получает текст
заявки на русском языке, возвращает категорию и оценку уверенности.
Оператор подтверждает или исправляет предложенную маршрутизацию.

| Категория | Что относится к ней |
| --- | --- |
| network | Интернет, VPN, DNS, подключение к сети |
| access | Пароли, MFA, разрешения, учётные записи |
| hardware | Физические неисправности оборудования |
| software | Установка, обновление, настройки и ошибки ПО |

Административные действия сервис не выполняет. Проект не требует GPU,
платного API или облачного сервера.

## Данные и качество

- `data/train.csv`: 200 синтетических заявок, по 50 на класс;
- `eval/cases_v1.jsonl`: фиксированный набор из 16 валидных и 4 невалидных случаев;
- `eval/README.md`: правила разметки и критерии оценки.

Данные подготовлены для учебного проекта с помощью ChatGPT. Реальных
персональных данных и заявок организации нет. Eval отделён от обучения.
Хеши обоих файлов и параметры каждого обучения сохраняются в MLflow.

| Модель | Признаки | Accuracy | Macro F1 | Выпуск |
| --- | --- | ---: | ---: | --- |
| Baseline: MultinomialNB | CountVectorizer, слова | 0.7500 | 0.7476 | BLOCKED |
| Candidate: LogisticRegression | TF-IDF, символьные 3–5-граммы | 0.9375 | 0.9365 | PASS |

Порог объявлен до сравнения: Macro F1 >= 0.75. Кроме того, все четыре
невалидных случая должны возвращать HTTP 422 без inference, а валидный
запрос — успешно обрабатываться API. Решение принимается по неокруглённой
метрике. Подробности и ошибки — в [паспорте](project_passport.md).

## Архитектура

```mermaid
flowchart LR
    A["Git + train/eval"] --> B["Airflow: prepare"]
    B --> C["evaluate: обучение и MLflow"]
    C --> D["validate: Quality Gate"]
    D -->|PASS| E["publish: MLflow Registry"]
    D -->|BLOCKED| F["Выпуск запрещён"]
    E --> G["FastAPI: модель из Registry"]
    G --> H["Логи и мониторинг"]
```

Компоненты проекта:

- `pipeline/train_models.py` — обучение и метрики;
- `pipeline/track_models.py` — эксперименты MLflow и lineage;
- `pipeline/quality_gate.py`, `pipeline/publish.py` — проверка и регистрация;
- `pipeline/workflow.py`, `dags/it_ticket_lifecycle.py` — шаги pipeline и DAG;
- `app/main.py` — FastAPI и структурированные логи;
- `tests/`, `pipeline/ci_gate.py`, `.github/workflows/ci.yml` — тесты и CI;
- `pipeline/smoke.py`, `pipeline/monitor.py` — эксплуатационные проверки;
- `artifacts/evidence/` — небольшие фактические отчёты учебных запусков.

## Запуск после клонирования

Команды ниже приведены для PowerShell в корне репозитория.
Требуются Git, Docker Desktop с Docker Compose и Python 3.12 для локальных
команд. В учебной конфигурации Airflow 2.10.5 работает в отдельном контейнере
с изолированным окружением. API ограничен двумя CPU и 1 ГБ памяти.
Желательно выделить Docker Desktop несколько ГБ памяти. GPU не нужен.

```powershell
conda create -n ml-lifecycle python=3.12 -y
conda activate ml-lifecycle
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

Вместо conda можно использовать обычную установку Python 3.12 и venv.
Основные зависимости закреплены в requirements.txt, тестовые — в
requirements-dev.txt. Фактическое окружение каждого эксперимента сохранено
в MLflow (lineage.json и environment/pip-freeze.txt).

До официального запуска рабочее дерево Git должно быть чистым:
```powershell
git status
```

### 1. Воспроизвести базовое сравнение и Quality Gate без серверов

```powershell
python -m pipeline.train_models
python -m pipeline.ci_gate --variant candidate
python -m pipeline.ci_gate --variant baseline
```

Candidate завершится с кодом 0, baseline — с кодом 1. Это ожидаемая блокировка,
а не авария. Можно отдельно проверить `$LASTEXITCODE` после каждой команды.

### 2. Запустить MLflow и Airflow

```powershell
docker compose up -d --build mlflow airflow
docker compose ps
docker compose exec airflow cat /opt/airflow/standalone_admin_password.txt
```

- MLflow: http://127.0.0.1:5001.
- Airflow: http://127.0.0.1:8080, пользователь admin, пароль из последней команды.
  Пароль не публикуется в репозитории и на скриншотах.
- Внутри Docker-сети адрес MLflow — http://mlflow:5000.
  Внешний порт 5001 не конфликтует с отдельным локальным сервером MLflow на 5000.

В Airflow выбрать `it_ticket_lifecycle` и нажать Trigger DAG. Для успешного
запуска указать variant=candidate. Повторить запуск с candidate, затем
запустить baseline. Ожидаемые состояния:

| Сценарий | prepare | evaluate | validate | publish |
| --- | --- | --- | --- | --- |
| Candidate | success | success | success | success |
| Candidate повторно | success | success | success | success |
| Baseline | success | success | failed | upstream_failed |

В каждом запуске есть отдельный каталог artifacts/runtime/dag_runs.
`prepared.json` фиксирует входы, `summary.json` — точные run ID и метрики,
`gates/**/gate.json` — результат проверки. `release.json` появляется только
после успешной проверки. Повтор той же задачи evaluate использует готовый
summary; повтор publish для того же run ID не создаёт лишнюю версию.
Новый DAG run может создать новый MLflow run и новую версию с теми же
параметрами, сохраняя прежние записи. Baseline в Registry не публикуется.

Airflow использует SQLite/SequentialExecutor в учебном режиме, поэтому
предупреждения об ограничениях промышленной эксплуатации ожидаемы.
Состояние MLflow и Airflow хранится в Docker volumes.

### 3. Запуск pipeline из CLI без Airflow (альтернативный способ)

После старта MLflow в Docker и при чистом Git:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5001"
$run = "artifacts/runtime/manual-demo"
python -m pipeline.workflow prepare --run-dir $run --variant candidate
python -m pipeline.workflow evaluate --run-dir $run
python -m pipeline.workflow validate --run-dir $run
python -m pipeline.workflow publish --run-dir $run
```

Эта серия тоже создаёт реальный эксперимент и выпускает модель. Для нового
независимого запуска выберите другую папку. При провале validate команда
publish запрещена. Не используйте для Windows CLI абсолютные пути из
контейнерных отчётов. Для запуска только локальных экспериментов можно
использовать `python -m pipeline.track_models`, `python -m pipeline.quality_gate
--variant candidate` и `python -m pipeline.publish --variant candidate`.

### 4. Docker и API

После успешного DAG run:

```powershell
docker compose --profile api up -d api
docker compose ps
python -m pipeline.smoke
```

Тег образа: `it-ticket-service:0.1.0`.
Swagger: http://127.0.0.1:8001/docs.

| Метод | Маршрут | Назначение |
| --- | --- | --- |
| GET | /health | Доступность модели |
| GET | /version | Имя модели, версия, run_id |
| POST | /predict | Категория, confidence, model_version, request_id |

Пример запроса в Swagger:

```json
{"text": "Не могу подключиться к корпоративному VPN"}
```

Ожидается HTTP 200 и категория network. Версия и request_id зависят от
текущего выпуска. `{"text": ""}` возвращает HTTP 422.

Переменные окружения описаны в .env.example; .env не коммитится. Для запуска
API вне контейнера задайте MLFLOW_TRACKING_URI и выполните:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Если код API изменился, пересоберите общий образ и перезапустите API:
```powershell
docker compose build mlflow
docker compose --profile api up -d --force-recreate --no-deps api
```

### 5. CI

GitHub Actions (`.github/workflows/ci.yml`) запускается при push,
pull_request и вручную. Он устанавливает зависимости, выполняет Pytest,
Quality Gate кандидата и собирает Docker-образ. Проверки не требуют сервера
MLflow, внешней модели, ключей или GPU. Тестируется фактическое обучение.
Локальный прогон — 8 тестов. Результат удалённого CI проверяется во вкладке
Actions репозитория. Сборка Docker в CI не претендует на внешний деплой.

### 6. Мониторинг

```powershell
python -m pipeline.monitor
docker compose logs --tail 30 api
docker stats --no-stream (docker compose ps -q api)
```

Скрипт отправляет 20 фиксированных учебных случаев, собирает ответы и
связывает их с JSON-логами Docker по request_id. Отчёт включает Macro F1,
HTTP-статусы, ожидаемые 422, неожиданные ошибки, P50/P95 задержки, время
inference и соответствие версии. Отчёты сохраняются в
`artifacts/runtime/monitoring/`.

Учебные пороги: Macro F1 не ниже 0.75; P95 не более 250 мс; неожиданных
HTTP-статусов — 0. Отклонённые намеренно невалидные заявки не являются
неожиданными ошибками. При ALERT проверяем входные данные, логи, версии
и ошибки; при подтверждённой деградации возвращаем рабочую версию.
Порог задержки — ориентир для демонстрации, а не промышленный SLA.

При эксплуатации на реальных данных нужно сохранять подтверждённую
оператором категорию отдельно от прогноза по разрешённому идентификатору.
По мере накопления разметки сравнивать Macro F1 по отложенным примерам,
контролировать дисбаланс классов и долю ручных исправлений. Без истинных
категорий нельзя корректно вычислить качество реальных запросов.
Проверка на фиксированном eval — регрессионный тест, не оценка дрейфа.

Не логируем исходный текст, email, пароли и тела некорректных запросов.
Фиксируются request_id, безопасное имя маршрута, статус, версия, время,
длина валидного ввода, категория, уверенность и время inference.
Вход строго строковый, до 500 символов, пустые строки не принимаются.
Стандартный access log Uvicorn в контейнере отключён.
Пример риска: слишком длинный текст или число вместо строки — 422,
модель не вызывается. Сервис не выполняет команды из текста заявки.

### 7. Rollback

После двух успешных DAG runs в новой базе Registry имеются версии 1 и 2,
champion указывает на последнюю. Версии получены повторным обучением
одной конфигурации кандидата; демонстрируется механизм отката, не
утверждается различие качества между ними.

В PowerShell вернуться на версию 1:

```powershell
$env:MODEL_VERSION = "1"
docker compose --profile api up -d --force-recreate --no-deps api
# Дождитесь доступности /health.
python -m pipeline.smoke --version 1
```

Переменная фиксирует конкретную модель для API. Registry alias при этом
не меняется. Чтобы вернуться к champion (в демонстрационной базе — v2):

```powershell
Remove-Item Env:MODEL_VERSION -ErrorAction SilentlyContinue
docker compose --profile api up -d --force-recreate --no-deps api
# Дождитесь доступности /health.
python -m pipeline.smoke --version 2
```

В другой базе номера версий могут отличаться. Проверяйте Registry и
`GET /version`. Если модель недоступна, проверяйте `docker compose logs api`.
Не удаляйте volumes при обычной остановке — там хранятся эксперименты и
история Registry. Остановка всех контейнеров: `docker compose down`.

## Ограничения

Наборы небольшие и синтетические; 16 валидных примеров недостаточно для
промышленной оценки точности. Уверенность — максимальная вероятность
класса, она не калибрована и не гарантирует правильность. В спорных случаях
необходима ручная проверка оператором. Эксперименты воспроизводятся на
закреплённых основных зависимостях, но базовый тег Docker Python и
транзитивные пакеты не фиксируются по digest; для воспроизведения точного
окружения сохранён pip-freeze. Airflow/SQLite — локальная учебная
конфигурация, без production-аутентификации, SLA или высокой доступности.
