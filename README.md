# Gateway Bench Ultra

Интерактивный инструмент нагрузочного тестирования OpenAI-совместимых LLM API и AI-шлюзов на базе **NVIDIA AIPerf** (`ai-dynamo/aiperf`, Apache-2.0).

Объединяет асинхронный HTTP-движок, пул соединений, SSE-парсер, генерацию синтетического трафика и нормализацию `usage` из **NVIDIA AIPerf** с простым интерактивным CLI в духе Speedtest, научным подтверждением `reasoning_effort`, строгим учётом токенов и замкнутым адаптивным контроллером нагрузки.

## Быстрый старт (однострочник)

### Установка и немедленный запуск (Termux ARM64 / Linux / macOS / WSL)

```bash
curl -fsSL https://raw.githubusercontent.com/amp-gh/LLM-Tester/main/install.sh | bash
```

Локальная установка из уже скачанной копии репозитория:

```bash
bash install.sh --local .
```

Обновление и удаление:

```bash
# Обновление (с проверкой SHA-256 контрольных сумм и upstream UPSTREAM_REF)
curl -fsSL https://raw.githubusercontent.com/amp-gh/LLM-Tester/main/install.sh | bash -s -- --update

# Удаление
curl -fsSL https://raw.githubusercontent.com/amp-gh/LLM-Tester/main/install.sh | bash -s -- --uninstall
```

На **Termux (Android ARM64)** root **не требуется**: установщик сам проверит `python`, `git`, `curl`, поставит только недостающие пакеты через `pkg`, создаст изолированное окружение `~/.gateway-bench-ultra/.venv`, установит облегчённый набор зависимостей + `upstream/aiperf` (`--no-deps`) и пропишет команды `gateway-bench-ultra` и `gbu` в `$PREFIX/bin`.

---

## Пользовательский сценарий

После запуска `gateway-bench-ultra` (или `gbu`) мастер автоматически проводит по всем шагам без ручного редактирования конфигов:

1. Запрашивает **API Endpoint** (можно нажать Enter, если заданы `GBU_ENDPOINT` / `OPENAI_BASE_URL`).
2. Запрашивает **API Key** (скрытый ввод; в логи, чекпоинты и отчёты **не сохраняется**).
3. Получает список моделей через `/models`.
4. Проверяет реальную доступность выбранных моделей коротким запросом.
5. Раздельно выводит рабочие (`✓`) и недоступные (`✗`) модели.
6. Позволяет выбрать модель стрелками (`↑`/`↓`) и подтвердить клавишей `Enter` или стрелкой `→`.
7. Автоматически определяет поддерживаемые параметры (`stream`, `stream_options.include_usage`, `max_completion_tokens` vs `max_tokens`) и проводит **научную проверку `reasoning_effort`**.
8. Предлагает выбрать профиль нагрузки стрелками (`QUICK`, `BALANCED`, `ULTRA`, `ENDURANCE`).
9. Запускает адаптивный стресс-тест.
10. Отображает минималистичный TUI с живой статистикой и управлением `[P] Pause`, `[R] Resume`, `[Q] Stop`.

---

## Профили нагрузки

| Профиль | Назначение | Бюджет / длительность | Особенности |
|---|---|---|---|
| **QUICK** | Быстрая диагностика доступности и базовой скорости | 60s / 50 запросов | Низкая стартовая параллельность, синтетика + математика + код |
| **BALANCED** | Сбалансированная проверка шлюза | 10M токенов / 5 мин | Микс всех 7 типов нагрузки, автоподбор параллельности и контекста |
| **ULTRA** | Поиск максимальной устойчивой пропускной способности | 50M токенов / 30 мин | Уникальные длинные контексты (4K–16K), длинная генерация, максимальный подтверждённый `reasoning_effort`, автошаг контекста при 400 |
| **ENDURANCE** | Длительное ночное тестирование | **100M токенов** (1M–1B), **до 8 часов** | Обязательное подтверждение перед запуском, авточекпоинты, восстановление после перезапуска, ограниченные повторы при 502/503/504/сети |

---

## Как работает адаптивный контроллер

Контроллер не использует произвольное фиксированное число воркеров:
1. Начинает с малого `concurrency` (`WARMUP`) и фиксирует базовый `TTFT P95` и `ITL P95`.
2. Плавно повышает параллельность (`RAMP_UP`), оценивая градиент пропускной способности (`ΔTPS / Δconcurrency`), `input/output/reasoning TPS`, `TTFT`, межтокенную задержку `ITL`, `P50/P95/P99 latency`, `success rate` и ошибки API.
3. При выходе на плато или росте хвостовых задержек фиксирует оптимальное «колено» насыщения (`SUSTAIN`).
4. При `429`, заголовках `Retry-After` / `x-ratelimit-*` или деградации снижает нагрузку (`BACKOFF`), выдерживает паузу строго по `Retry-After` и ограничивает внутренний `RPM/TPM` bucket, **не устраивая retry-штормов** и не обходя лимиты провайдера.

---

## Генерация нагрузки и проверка `reasoning_effort`

Поддерживаются 7 типов нагрузки:
1. Синтетические контексты NVIDIA AIPerf (`PromptGenerator` + корпус `shakespeare.txt`).
2. Уникальные длинные контексты (трассировки и инцидент-логи с уникальными span ID).
3. Сложные параметризованные математические задачи (системы сравнений, матрицы, рекурренты).
4. Задачи на программирование (на базе шаблонов `coding_content` из AIPerf).
5. Анализ больших документов (аудит несогласованностей в RFC/спецификациях).
6. Многоходовые диалоги (`multi_turn`, 3–4 связанных хода).
7. Reasoning-intensive задачи (задачи планирования и удовлетворения ограничений).

**Проверка `reasoning_effort`**:
HTTP `200 OK` не считается доказательством применения `reasoning_effort`. Пробник сравнивает прогон с `low` и `high` (и проверяет `medium`, `xhigh`, `max`):
- `verified_applied` — только если наблюдаются реальные `reasoning_tokens` / `reasoning_content` и измеримый рост/активность при повышении effort.
- `accepted_unverified` — шлюз принял поле без ошибки, но не показал доказательств рассуждений.
- `unsupported` — параметр отклонён API (4xx).

---

## Учёт токенов

- Используется фактическое поле `usage` из API через `aiperf.common.models.usage_models.Usage`.
- Раздельно считаются: `input_tokens`, `output_tokens`, `cached_tokens`, `reasoning_tokens`, `total_tokens`.
- Исключён двойной учёт `reasoning_tokens`, когда они уже включены в `completion_tokens` (OpenAI/vLLM/DeepSeek `completion_tokens_details`), при корректной поддержке раздельных форматов (например, Gemini `thoughtsTokenCount`).
- Если API не возвращает `usage`, локально рассчитанные значения явно помечаются как `(approx)`.

---

## Архитектура и совместимость с Termux ARM64

```text
upstream/aiperf/             # Оригинальный NVIDIA AIPerf (Apache-2.0, без модификаций)
src/gateway_bench_ultra/
  compat/termux.py           # Минимальный адаптер совместимости для Android ARM64 / Termux
  engine/aiperf_adapter.py   # Тонкая обёртка над AioHttpTransport, ChatEndpoint, Usage
  discovery/                 # /models, live probe и проверка reasoning_effort
  workloads/                 # 7 генераторов нагрузки на базе AIPerf Turn & PromptGenerator
  accounting/                # Точный учёт токенов и контроль бюджета 1M–1B
  controller/                # Адаптивный контроллер и RPM/TPM rate limiter
  runner/                    # Асинхронный раннер, чекпоинты state.json, отчёт report.json
  security/                  # Маскирование API-ключей (на базе aiperf.common.redact)
  ui/ & cli/                 # Минималистичный TUI и интерактивный CLI-мастер
```

На Termux ARM64 тяжёлые/несовместимые опциональные пакеты upstream AIPerf (`pyarrow`, `datasets`, `kaleido`, `pyzmq`, `uvloop`, `nvidia-ml-py`, `scipy`, `matplotlib`) **не требуются**. Если на устройстве отсутствуют `orjson`, `tiktoken`, `numpy`, `psutil` или `msgspec`, активируется прозрачный адаптер `compat/termux.py` с явным статусом в `--check-compat`.

Проверить состояние совместимости:

```bash
gateway-bench-ultra --check-compat
```

Обновление upstream NVIDIA AIPerf:

```bash
bash scripts/sync_upstream.sh
```

---

## Проверка и разработка

```bash
python -m pytest -v
```

Локальный имитатор OpenAI API находится в [`tests/mock_openai_server.py`](tests/mock_openai_server.py).

## Лицензия и авторство

Лицензия проекта — **Apache License 2.0** ([`LICENSE`](LICENSE)).
Использует компоненты **NVIDIA AIPerf** (`https://github.com/ai-dynamo/aiperf`), Copyright NVIDIA CORPORATION & AFFILIATES (см. [`NOTICE`](NOTICE) и [`ATTRIBUTIONS.md`](ATTRIBUTIONS.md)).
