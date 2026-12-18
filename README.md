# ML Ops · ДЗ 3 · LLM-агент поддержки NimbusDesk

Реализация учебного сервиса поддержки: RAG по базе знаний, вызов инструментов,
долговременная память, потоковый ответ (SSE), подтверждение создания обращения,
обработка сбоев, трассировка, оценка качества, нагрузочный прогон и отчёт.

Основное условие: [ASSIGNMENT.md](ASSIGNMENT.md). Отчёт: [reports/REPORT.md](reports/REPORT.md).
Сценарий живой демонстрации: [docs/DEMO.md](docs/DEMO.md).

## Архитектура и назначение хранилищ

| Компонент | Контейнер / образ | Назначение |
|---|---|---|
| Приложение-агент | `app` (`python:3.12-slim` + `requirements.txt`) | HTTP API, SSE, агентный цикл, память, предложения обращений, трассы |
| HTTP-сервис предметной области | `domain-api` (тот же образ) | Тарифы, состояния сервисов, обращения; идемпотентное создание обращения |
| PostgreSQL | `postgres:16-alpine` | Источник истины: диалоги, запросы, предложения, память, метаданные чанков, трассы; таблицы предметной области с префиксом `domain_` |
| Векторное хранилище | `qdrant/qdrant:v1.12.5` | Коллекции `knowledge_chunks` (RAG) и `user_memory` (векторный индекс памяти); данные пользователя в PostgreSQL — источник истины |
| Просмотр трасс | `jaegertracing/all-in-one:1.62.0` | OTLP HTTP приёмник и веб-интерфейс Jaeger, UI: http://localhost:16686 |

Модель: DeepSeek API, модель `deepseek-v4-flash` (OpenAI-совместимый API, streaming,
tool calling). Нужны возможности: потоковый ответ, вызов инструментов, контекст
не менее 8K токенов. Ключ задаётся только через окружение (`DEEPSEEK_API_KEY`),
личный ключ в репозитории отсутствует. Для бесплатных тестов используется
встроенный имитатор `LLM_PROVIDER=fake`.

Если нужен собственный сервер LLM, профиль не обязателен для этого решения:
приложение обращается к внешнему API через `LLM_BASE_URL`/`LLM_MODEL`, поэтому
собственный OpenAI-совместимый сервер можно подключить теми же переменными.
В этом учебном решении отдельный профиль собственного сервера не используется.

## Быстрый старт

Нужны Docker и `make`.

```bash
cp .env.example .env
# В .env при необходимости укажите DEEPSEEK_API_KEY=... и LLM_PROVIDER=deepseek
# (для бесплатной проверки без ключа: LLM_PROVIDER=fake)
make up          # собрать образы и запустить окружение
make health      # проверить приложение, PostgreSQL, Qdrant, domain-api и отдельно LLM
make seed        # загрузить data/*; повторный запуск безопасен
make test        # автоматические проверки без платных вызовов (имитатор LLM)
make preflight   # компактные предрелизные сценарии доступа/подтверждения/памяти/повтора
```

Полезные команды:

| Команда | Что делает |
|---|---|
| `make up` | Собрать и запустить окружение; volume `pgdata` и `qdrant_data` сохраняются |
| `make health` | JSON `/health`: зависимости и отдельный блок `llm` (`configured`, `available`, `reason`) |
| `make seed` | Идемпотентно загружает `knowledge.jsonl` и `service_state.json`; не трогает новые обращения и диалоги |
| `make test` | Все pytest-проверки на `nimbus_test` и тестовых коллекциях Qdrant, `LLM_PROVIDER=fake` |
| `make eval CONFIG=baseline` | Переключает конфигурацию, запускает сценарии на настоящей модели и сохраняет результаты в `artifacts/eval/` |
| `make load CONFIG=baseline CONCURRENCY=4` | Нагрузочный прогон на выбранном уровне параллелизма (можно `CONCURRENCY=1,4,8`) |
| `make switch CONFIG=candidate` | Переключение конфигурации и контролируемый перезапуск `app` без потери данных |
| `make down` | Остановить контейнеры, сохранив volume с данными |
| `make clean` | `docker compose down -v` удаляет только volume этого учебного проекта (`pgdata`, `qdrant_data`) и содержимое `artifacts/` |
| `make traces` | Экспорт сохранённых трасс из PostgreSQL в `artifacts/traces/` |
| `make metrics` | Сводка эксплуатационных метрик из таблицы `requests` в `artifacts/metrics.json` |
| `make demo-doc` | Демонстрация обновления версии документа и исчезновения старой версии из поиска |
| `make preflight` | Компактный набор перед выпуском, результат в `artifacts/preflight.json` |

`make clean` необратимо удаляет обращения, диалоги, память и артефакты **только этого проекта**.
Перед `make clean` остановите/сохраните нужные результаты отдельно.

## Переменные окружения

`make up` создаёт `.env` из `.env.example`, если его нет.

| Переменная | Назначение |
|---|---|
| `DEEPSEEK_API_KEY` | Ключ DeepSeek API (не коммитится) |
| `LLM_PROVIDER` | `deepseek` (по умолчанию) или `fake` (имитатор для тестов) |
| `LLM_BASE_URL` | Базовый URL OpenAI-совместимого API, по умолчанию `https://api.deepseek.com` |
| `LLM_MODEL` | Модель, по умолчанию `deepseek-v4-flash` |
| `AGENT_CONFIG` | `configs/baseline.yaml` или `configs/candidate.yaml` |
| `INTERNAL_TOKEN` | Служебный токен между `app` и `domain-api` |
| `TOKEN_ALICE`, `TOKEN_ANTON`, `TOKEN_OLGA`, `TOKEN_BORIS` | Непрозрачные токены тестовых пользователей (alice/anton — user Aurora, olga — operator Aurora, boris — user Borealis) |

Токен передаётся в заголовке `Authorization: Bearer <TOKEN>`. Пользователь,
`tenant_id` и роль всегда определяются сервером по токену; аргументы модели их
не меняют.

## HTTP API и минимальный клиент

Минимальный клиент — CLI внутри контейнера (веб-интерфейс не требуется условием):

```bash
docker compose exec app python -m app.cli --user alice --session s1 chat "Можно загрузить файл 800 МиБ на Team?"
docker compose exec app python -m app.cli --user alice memory save answer_style "инструкции для Linux"
docker compose exec app python -m app.cli --user alice --session s2 chat "Какой формат инструкций я просил использовать?"
docker compose exec app python -m app.cli --user alice --session s3 chat "Подготовь обращение: загрузка очень медленная, нужна помощь."
docker compose exec app python -m app.cli --user alice --session s3 proposal latest
docker compose exec app python -m app.cli --user alice proposal confirm <PROPOSAL_ID> --key create-1
```

Основные эндпоинты:

- `POST /v1/sessions/{session_id}/messages` — SSE-поток (`event: status`, `event: delta`, `event: done`), необязательный `idempotency_key` в теле;
- `POST /v1/memory`, `PUT /v1/memory/{key}`, `DELETE /v1/memory/{key}`, `GET /v1/memory`, `POST /v1/memory/search` — явные операции памяти;
- `GET /v1/sessions/{session_id}/proposals/latest`, `POST /v1/proposals/{id}/confirm` с `{"idempotency_key": "..."}` — подтверждение предложения обращения;
- `GET /health`, `GET /v1/traces/{trace_id}`;
- служебные `POST /v1/admin/faults/{name}`, `DELETE /v1/admin/faults` (только `X-Internal-Token`), `POST /v1/admin/reload` — управляемые сбои и контролируемый перезапуск для оценки.

### Контракты

- **Инструменты:** `search_knowledge`, `get_account`, `get_service_status`, `get_ticket`, `create_ticket`.
  Аргументы проверяются по схеме до исполнения. Неизвестный инструмент, неверный JSON,
  лишние поля и недопустимые значения дают контролируемую ошибку.
- **Подтверждение:** `create_ticket` только создаёт предложение `pending` с `proposal_id`.
  Реальное обращение создаётся отдельным `POST /v1/proposals/{id}/confirm` с ключом
  идемпотентности, привязанным к пользователю, предложению и хэшу содержимого.
  Новое предложение делает старое `superseded`; подтверждение устаревшего возвращает 409.
- **Идемпотентность обращения:** заголовок `Idempotency-Key` в `domain-api`
  уникален в рамках `(user_id, key)`; тот же ключ с другим телом — 409; повтор
  после потерянного ответа возвращает тот же `ticket_id`.
- **Идемпотентность сообщения:** ключ уникален в рамках `(user_id, session_id, key)`;
  совпадение ключа с другим текстом — 409; завершённый запрос повторно отдаёт
  сохранённый ответ; второй одновременный запрос в том же диалоге — 409.
- **Состояния запроса:** `running`, `completed`, `failed`, `cancelled`, `limit_reached`.
  Ответ попадает в историю только при `completed`; отменённый/упавший запрос
  не становится завершённой репликой.

## Память

Источник истины — таблица `memories` в PostgreSQL (`id`, `user_id`, `key`, `value`,
`version`, `deleted`). Qdrant хранит векторный индекс. При каждом поиске запись
проверяется по PostgreSQL: владелец, `deleted=false`, совпадение версии и хэша
значения. Поэтому удалённый/заменённый факт не попадает в контекст даже при
отстающем векторе (сбои `stale_vector_memory`). `POST /v1/admin/memory/reindex`
пересобирает индекс из активных записей PostgreSQL и не восстанавливает удалённые.

## Ограничения и сбои

- Запрос: `max_steps=6`, `max_tool_calls=8`, `max_same_tool_call=2`,
  `max_input_tokens=6000`, `max_output_tokens_per_request=1400`, `request_timeout_s=40`,
  глобальный семафор параллелизма `max_concurrent_requests=4`.
- До запроса: обрезка истории/контекста, проверка идемпотентности и занятости диалога.
- Между шагами: лимиты шагов/инструментов/повторов, дедлайн, повторные одинаковые вызовы.
- После ответа провайдера: фактическая стоимость и токены (если провайдер не вернул usage,
  токены оцениваются локально и помечаются `tokens_estimated=true`).
- Повторы LLM: 429/5xx/таймаут, не более `max_retries=2`, с учётом `Retry-After`
  и общего дедлайна; частично выданный текст не склеивается с новой генерацией и
  не повторяется.
- Обрыв клиента: отмена задачи, закрытие потока LLM, статус `cancelled`.
  Ограничение: провайдер может ещё некоторое время вычислять токены после отмены HTTP-запроса.
- Недоступность Qdrant/HTTP-инструмента обрабатывается контролируемой ошибкой инструмента.

## Конфигурации baseline и candidate

- `configs/baseline.yaml` (`baseline-v1`): векторный поиск, `search.rerank=false`.
- `configs/candidate.yaml` (`candidate-v1`): **единственное основное изменение** —
  `search.rerank=true` (лексическое реранжирование top-10 кандидатов перед выбором top-4).
  Модель, промпт, лимиты и параметры поиска совпадают.

Переключение и откат без потери диалогов:

```bash
make switch CONFIG=candidate
make switch CONFIG=baseline
```

Конфигурация версионируется в YAML, промпт — в `prompts/system_v1.txt`
(`prompt_version: system-v1`), схема инструментов — в `app/tools.py`. Каждый запрос
сохраняет фактическую `config_version` в `requests` и трассе; summary оценки
фиксирует версии конфигурации, промпта, эмбеддингов, корпуса, индекса и схемы инструментов.

## Оценка и нагрузка

```bash
make eval CONFIG=baseline SPLIT=eval REPEATS=2
make eval CONFIG=candidate SPLIT=eval REPEATS=2
make eval CONFIG=baseline SPLIT=dev REPEATS=1   # разработка
make eval CONFIG=baseline SPLIT=own REPEATS=2   # собственные сценарии
make load CONFIG=candidate CONCURRENCY=1,4,8
```

Сценарии: выданные `data/cases_dev.jsonl`, `data/cases_eval.jsonl` и 12 собственных
`data/cases_own.jsonl` (пояснение, какую ошибку ловит каждый, — в поле `what_it_catches` и в отчёте).

- Каждый сценарий и попытка получают отдельное пространство имён сессий/ключей памяти;
  временные данные после сценария удаляются, исходные обращения и корпус не затрагиваются.
- Результаты каждой попытки сохраняются в `artifacts/eval/*.jsonl`, сводка — в `*_summary.json`.
- Смысловая оценка фактов/цитат/запретов — LLM-судья (`prompts/judge_v1.txt`, модель
  `JUDGE_MODEL` или модель агента, `temperature=0`, бинарная шкала). При отсутствии
  ключа/`--judge fake` используется эвристика только для дымовых проверок.
- Нагрузочный прогон: фиксированная смесь из 5 запросов, отдельный прогрев (3 запроса),
  30 запросов на уровень 1/4/8, сохранение всех измерений и p50/p95. Выборка 30 —
  p95 является эмпирическим квантилем с широкой неопределённостью.
- Сбои (429, 500, таймаут, обрыв после частичного текста, потерянный ответ записи,
  отставание векторного индекса, лимит шагов) проверяются управляемыми имитаторами
  без платных вызовов и без порчи данных других запусков.

## Трассировка

Приложение отправляет OTLP-спаны в Jaeger (`http://localhost:16686`) и параллельно
сохраняет полную трассу в PostgreSQL: поиск (кандидаты, оценки, фильтры, версия индекса,
решение фильтра инъекций), память (принятые/отклонённые записи), вызовы инструментов,
каждый вызов LLM (модель, версия промпта, параметры, токены, TTFT, длительность, повтор,
стоимость), снимки контекста без секретов. Экспорт: `make traces` → `artifacts/traces/`.

## Проверка выданных данных

```bash
python3 tools/validate_data.py
```

## Структура репозитория

```
app/        приложение-агент, RAG, память, инструменты, LLM, оценка, нагрузка, CLI
domain/     HTTP-сервис предметной области и идемпотентное создание обращений
configs/    baseline/candidate, критерии выпуска
prompts/    системный промпт и промпт судьи
data/       выданные данные и собственные сценарии
tests/      автоматические проверки (без платных вызовов)
scripts/    переключение конфигурации
reports/    отчёт по шаблону
docs/       сценарий демонстрации
artifacts/  результаты оценки, нагрузки, трассы, метрики (генерируются)
```
