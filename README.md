# Gateway Bench Ultra

**Languages / Языки:** [English](#lang-en) · [Русский](#lang-ru)

---

<a id="lang-en"></a>
## English

Interactive load-testing tool for OpenAI-compatible LLM APIs and AI gateways, powered by **NVIDIA AIPerf** (`ai-dynamo/aiperf`, Apache-2.0).

Combines the async HTTP transport engine, connection pool, SSE parser, synthetic traffic generation, and `usage` normalization from **NVIDIA AIPerf** with a Speedtest-style interactive CLI, empirical `reasoning_effort` verification, strict token accounting, and a closed-loop adaptive load controller.

### Quick Start (One-Liner)

#### Install and launch immediately (Termux ARM64 / Linux / macOS / WSL)

Requires **Python 3.11+** (including **3.14+**), `git`, and `curl`:

```bash
curl -fsSL https://raw.githubusercontent.com/amp-gh/LLM-Tester/main/install.sh | bash
```

Local installation from an already cloned repository:

```bash
bash install.sh --local .
```

Update and uninstall:

```bash
# Update (verifies SHA-256 checksums and upstream UPSTREAM_REF)
curl -fsSL https://raw.githubusercontent.com/amp-gh/LLM-Tester/main/install.sh | bash -s -- --update

# Uninstall
curl -fsSL https://raw.githubusercontent.com/amp-gh/LLM-Tester/main/install.sh | bash -s -- --uninstall
```

On **Termux (Android ARM64)**, root is **not required**: the installer checks `python`, `git`, and `curl`, installs only missing packages via `pkg`, creates an isolated environment at `~/.gateway-bench-ultra/.venv`, installs the slim core dependencies plus `upstream/aiperf` (`--no-deps --ignore-requires-python`), and symlinks `gateway-bench-ultra` and `gbu` into `$PREFIX/bin` (or `~/.local/bin` on Linux/macOS/WSL).

### Interactive Workflow

After running `gateway-bench-ultra` (or `gbu`), the wizard guides you through every step with no manual config editing:

1. Prompts for **API Endpoint** (press Enter to accept `GBU_ENDPOINT` / `OPENAI_BASE_URL` if set).
2. Prompts for **API Key** (hidden input; **never saved** to logs, checkpoints, or reports).
3. Fetches the model list via `/models`.
4. Probes live availability of discovered models with a short request.
5. Displays working (`✓`) and unavailable (`✗`) models separately.
6. Lets you pick a model with arrow keys (`↑`/`↓`) and confirm with `Enter` or `→`.
7. Auto-detects supported parameters (`stream`, `stream_options.include_usage`, `max_completion_tokens` vs `max_tokens`) and runs **empirical `reasoning_effort` verification**.
8. Lets you select a load profile with arrow keys (`QUICK`, `BALANCED`, `ULTRA`, `ENDURANCE`).
9. Launches the adaptive stress test.
10. Displays a minimalist TUI with live metrics and controls `[P] Pause`, `[R] Resume`, `[Q] Stop`.

### Load Profiles

| Profile | Purpose | Budget / Duration | Highlights |
|---|---|---|---|
| **QUICK** | Fast availability & baseline speed check | 60s / 50 requests | Low starting concurrency, synthetic + math + coding |
| **BALANCED** | Balanced gateway evaluation | 10M tokens / 5 min | Mix of all 7 workload types, auto-tuned concurrency & context |
| **ULTRA** | Finding maximum sustainable throughput | 50M tokens / 30 min | Unique long contexts (4K–16K), long generation, highest verified `reasoning_effort`, auto context step-down on 400 |
| **ENDURANCE** | Long-running overnight soak test | **100M tokens** (1M–1B), **up to 8 hours** | Explicit confirmation before start, auto-checkpoints, resume after restart, bounded retries on 502/503/504/network errors |

### How the Adaptive Controller Works

The controller never relies on an arbitrary fixed worker count:

1. Starts at low `concurrency` (`WARMUP`) and records baseline `TTFT P95` and `ITL P95`.
2. Smoothly ramps concurrency (`RAMP_UP`), tracking throughput gradient (`ΔTPS / Δconcurrency`), `input/output/reasoning TPS`, `TTFT`, inter-token latency `ITL`, `P50/P95/P99 latency`, `success rate`, and API errors.
3. Locks onto the optimal saturation knee (`SUSTAIN`) when throughput plateaus or tail latency climbs.
4. On `429`, `Retry-After` / `x-ratelimit-*` headers, or degradation, reduces load (`BACKOFF`), respects `Retry-After` strictly, and throttles its internal `RPM/TPM` bucket—**avoiding retry storms** and never bypassing provider limits.

### Workload Generation and `reasoning_effort` Verification

Seven workload types are supported:

1. NVIDIA AIPerf synthetic contexts (`PromptGenerator` + `shakespeare.txt` corpus).
2. Unique long contexts (traces and incident logs with unique span IDs).
3. Parameterized math problems (congruence systems, matrices, recurrences).
4. Coding tasks (built on AIPerf `coding_content` templates).
5. Large document analysis (auditing inconsistencies in RFCs/specs).
6. Multi-turn conversations (`multi_turn`, 3–4 linked turns).
7. Reasoning-intensive tasks (planning and constraint satisfaction).

**`reasoning_effort` verification**:
HTTP `200 OK` is not treated as proof that `reasoning_effort` took effect. The probe compares `low` vs `high` runs (and checks `medium`, `xhigh`, `max`):

- `verified_applied` — only when real `reasoning_tokens` / `reasoning_content` and measurable scaling appear as effort increases.
- `accepted_unverified` — the gateway accepted the field without error, but showed no evidence of reasoning.
- `unsupported` — the parameter was rejected by the API (4xx).

### Token Accounting

- Uses actual API `usage` via `aiperf.common.models.usage_models.Usage`.
- Tracks separately: `input_tokens`, `output_tokens`, `cached_tokens`, `reasoning_tokens`, `total_tokens`.
- Prevents double counting `reasoning_tokens` when already included inside `completion_tokens` (OpenAI/vLLM/DeepSeek `completion_tokens_details`), while supporting disjoint formats (e.g., Gemini `thoughtsTokenCount`).
- When an API omits `usage`, locally estimated counts are explicitly marked `(approx)`.

### Architecture and Termux ARM64 Compatibility

```text
upstream/aiperf/             # Unmodified NVIDIA AIPerf (Apache-2.0)
src/gateway_bench_ultra/
  compat/termux.py           # Minimal compatibility adapter for Android ARM64 / Termux
  engine/aiperf_adapter.py   # Thin wrapper over AioHttpTransport, ChatEndpoint, Usage
  discovery/                 # /models, live probe, and reasoning_effort verification
  workloads/                 # 7 workload generators built on AIPerf Turn & PromptGenerator
  accounting/                # Strict token accounting and 1M–1B budget enforcement
  controller/                # Adaptive saturation controller and RPM/TPM rate limiter
  runner/                    # Async runner, state.json checkpoints, report.json output
  security/                  # API key redaction (built on aiperf.common.redact)
  ui/ & cli/                 # Minimalist TUI and interactive CLI wizard
```

On Termux ARM64 and Python 3.14+ environments, heavy/optional upstream AIPerf packages (`pyarrow`, `datasets`, `kaleido`, `pyzmq`, `uvloop`, `nvidia-ml-py`, `scipy`, `matplotlib`) are **not required**. Whenever `orjson`, `tiktoken`, `numpy`, `psutil`, or `msgspec` wheels are unavailable, the transparent `compat/termux.py` adapter activates automatically and reports its status in `--check-compat`.

Check compatibility status:

```bash
gateway-bench-ultra --check-compat
```

Sync upstream NVIDIA AIPerf:

```bash
bash scripts/sync_upstream.sh
```

### Testing and Development

```bash
python -m pytest -v
```

A local OpenAI API mock server for tests is located at [`tests/mock_openai_server.py`](tests/mock_openai_server.py).

### License and Attribution

Licensed under **Apache License 2.0** ([`LICENSE`](LICENSE)).
Uses components from **NVIDIA AIPerf** (`https://github.com/ai-dynamo/aiperf`), Copyright NVIDIA CORPORATION & AFFILIATES (see [`NOTICE`](NOTICE) and [`ATTRIBUTIONS.md`](ATTRIBUTIONS.md)).

---

[↑ Languages](#gateway-bench-ultra) · [English](#lang-en)

<a id="lang-ru"></a>
## Русский

Интерактивный инструмент нагрузочного тестирования OpenAI-совместимых LLM API и AI-шлюзов на базе **NVIDIA AIPerf** (`ai-dynamo/aiperf`, Apache-2.0).

Объединяет асинхронный HTTP-движок, пул соединений, SSE-парсер, генерацию синтетического трафика и нормализацию `usage` из **NVIDIA AIPerf** с простым интерактивным CLI в духе Speedtest, научным подтверждением `reasoning_effort`, строгим учётом токенов и замкнутым адаптивным контроллером нагрузки.

### Быстрый старт (однострочник)

#### Установка и немедленный запуск (Termux ARM64 / Linux / macOS / WSL)

Требуются **Python 3.11+** (включая **3.14+**), `git` и `curl`:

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

На **Termux (Android ARM64)** root **не требуется**: установщик сам проверит `python`, `git`, `curl`, поставит только недостающие пакеты через `pkg`, создаст изолированное окружение `~/.gateway-bench-ultra/.venv`, установит облегчённый набор зависимостей + `upstream/aiperf` (`--no-deps --ignore-requires-python`) и пропишет команды `gateway-bench-ultra` и `gbu` в `$PREFIX/bin` (или `~/.local/bin` на Linux/macOS/WSL).

### Пользовательский сценарий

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

### Профили нагрузки

| Профиль | Назначение | Бюджет / длительность | Особенности |
|---|---|---|---|
| **QUICK** | Быстрая диагностика доступности и базовой скорости | 60s / 50 запросов | Низкая стартовая параллельность, синтетика + математика + код |
| **BALANCED** | Сбалансированная проверка шлюза | 10M токенов / 5 мин | Микс всех 7 типов нагрузки, автоподбор параллельности и контекста |
| **ULTRA** | Поиск максимальной устойчивой пропускной способности | 50M токенов / 30 мин | Уникальные длинные контексты (4K–16K), длинная генерация, максимальный подтверждённый `reasoning_effort`, автошаг контекста при 400 |
| **ENDURANCE** | Длительное ночное тестирование | **100M токенов** (1M–1B), **до 8 часов** | Обязательное подтверждение перед запуском, авточекпоинты, восстановление после перезапуска, ограниченные повторы при 502/503/504/сети |

### Как работает адаптивный контроллер

Контроллер не использует произвольное фиксированное число воркеров:

1. Начинает с малого `concurrency` (`WARMUP`) и фиксирует базовый `TTFT P95` и `ITL P95`.
2. Плавно повышает параллельность (`RAMP_UP`), оценивая градиент пропускной способности (`ΔTPS / Δconcurrency`), `input/output/reasoning TPS`, `TTFT`, межтокенную задержку `ITL`, `P50/P95/P99 latency`, `success rate` и ошибки API.
3. При выходе на плато или росте хвостовых задержек фиксирует оптимальное «колено» насыщения (`SUSTAIN`).
4. При `429`, заголовках `Retry-After` / `x-ratelimit-*` или деградации снижает нагрузку (`BACKOFF`), выдерживает паузу строго по `Retry-After` и ограничивает внутренний `RPM/TPM` bucket, **не устраивая retry-штормов** и не обходя лимиты провайдера.

### Генерация нагрузки и проверка `reasoning_effort`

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

### Учёт токенов

- Используется фактическое поле `usage` из API через `aiperf.common.models.usage_models.Usage`.
- Раздельно считаются: `input_tokens`, `output_tokens`, `cached_tokens`, `reasoning_tokens`, `total_tokens`.
- Исключён двойной учёт `reasoning_tokens`, когда они уже включены в `completion_tokens` (OpenAI/vLLM/DeepSeek `completion_tokens_details`), при корректной поддержке раздельных форматов (например, Gemini `thoughtsTokenCount`).
- Если API не возвращает `usage`, локально рассчитанные значения явно помечаются как `(approx)`.

### Архитектура и совместимость с Termux ARM64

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

На Termux ARM64 и в окружениях с Python 3.14+ тяжёлые/несовместимые опциональные пакеты upstream AIPerf (`pyarrow`, `datasets`, `kaleido`, `pyzmq`, `uvloop`, `nvidia-ml-py`, `scipy`, `matplotlib`) **не требуются**. Если на устройстве отсутствуют бинарные колёса для `orjson`, `tiktoken`, `numpy`, `psutil` или `msgspec`, активируется прозрачный адаптер `compat/termux.py` с явным статусом в `--check-compat`.

Проверить состояние совместимости:

```bash
gateway-bench-ultra --check-compat
```

Обновление upstream NVIDIA AIPerf:

```bash
bash scripts/sync_upstream.sh
```

### Проверка и разработка

```bash
python -m pytest -v
```

Локальный имитатор OpenAI API находится в [`tests/mock_openai_server.py`](tests/mock_openai_server.py).

### Лицензия и авторство

Лицензия проекта — **Apache License 2.0** ([`LICENSE`](LICENSE)).
Использует компоненты **NVIDIA AIPerf** (`https://github.com/ai-dynamo/aiperf`), Copyright NVIDIA CORPORATION & AFFILIATES (см. [`NOTICE`](NOTICE) и [`ATTRIBUTIONS.md`](ATTRIBUTIONS.md)).
