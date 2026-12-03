# Как работаем

## Ветки и pull requests

1. Берём issue с ответственным, reviewer и DoD. Одна задача — один небольшой PR.
2. Создаём ветку от актуального `main`: `feat/14-market-integration`,
   `fix/8-option-settlement`, `docs/3-literature`, `test/5-bs-limits`
   или `chore/uv-update`. Для рефакторинга — `refactor/...`.
3. Рано открываем draft PR, если изменение затрагивает общий интерфейс.
   В описании указываем `Refs #N`, результат и способ проверки. Используем
   `Closes #N`, когда PR выполняет весь DoD задачи и его merge служит приёмкой.
4. Перед review запускаем локальные проверки ниже. Для изменения поведения
   добавляем тест на содержательный сценарий или инвариант.
5. Снимаем draft и запрашиваем review у участника, указанного в issue.
   Для слияния в `main` нужны зелёные обязательные проверки и актуальная ветка.
   Предметное review помогает проверить изменения перед слиянием.
6. Мержим через **Squash and merge**, удаляем рабочую ветку. В `main` напрямую
   не пушим, защиту ради merge не отключаем. Issue закрывается после выполнения DoD.

Комментарии к коду и результатам обязательны, когда reviewer нашёл проблему;
сам по себе зелёный CI не подтверждает корректность финансовой модели.

## Ответственные и review

| Область / планируемый модуль | Ответственный | Основной reviewer | Резервный reviewer |
| --- | --- | --- | --- |
| `crates/market-sim/`, архитектура и контракты рынка | Даня (@bani2016up) | Федя (@Perf0rator4) | Тим (@incRED1bl) |
| `strategies/classical/` | Федя (@Perf0rator4) | Тим (@incRED1bl) | Даня (@bani2016up) |
| `metrics/`, `statistics/` | Федя (@Perf0rator4) | Лев (@Levonidor) | Тим (@incRED1bl) |
| `strategies/neural/`, `training/` | Тим (@incRED1bl) | Федя (@Perf0rator4) | Лев (@Levonidor) |
| `data/`, `calibration/` | Лев (@Levonidor) | Федя (@Perf0rator4) | Тим (@incRED1bl) |
| `experiments/`, runner | Лев (@Levonidor) | Даня (@bani2016up) | Федя (@Perf0rator4) |
| Общие интерфейсы | Даня (@bani2016up) | Тим (@incRED1bl) | Федя (@Perf0rator4) |
| Kaggle и контракт передачи данных | Лев (@Levonidor), Тим (@incRED1bl) | Другой из Тима и Льва | — |
| CI, зависимости и правила репозитория | Тим (@incRED1bl) | Даня (@bani2016up) | Тим — если PR другого автора |

Пути Python-модулей относительны к `src/finmath/`; тесты в `tests/`
повторяют эту структуру. В Rust исходники лежат в `crates/market-sim/src/`,
интеграционные тесты — в `crates/market-sim/tests/`.
Тим — владелец с `admin`. Даня, Федя и Лев — collaborators с `write`.
Каждый участник с правом `write` может сам выполнить squash merge своего PR
после обязательных проверок. Approve и разрешение обсуждений добровольны.
Для предметной проверки выбираем reviewer по таблице и issue.

## Python и зависимости

Используем Python из `.python-version` и uv **0.13.9**. Установка uv:
[официальная инструкция](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv python install
uv sync --locked
uv run ruff format .
uv run ruff check .
uv run pytest
```

Для новой runtime-зависимости: `uv add <package>`. Для инструментов:
`uv add --dev <package>`; для отдельного сценария — именованная dependency group.
Коммитим **и `pyproject.toml`, и `uv.lock`**. Обновляем только нужные зависимости,
причину обновления указываем в PR. CI ставит lockfile через `uv sync --locked`.

Kaggle CLI подключается явно: `uv sync --locked --group kaggle`. PyTorch и
GPU-зависимости добавляются вместе с задачей обучения в отдельную группу;
тяжёлое обучение в стандартный CI не входит.

## Continuous integration

Python, Rust and fixture integration checks run on pull requests. Run these commands from the repository root with the pinned Python environment and the repository's Rust toolchain.

| Check | Local command | What it verifies |
| --- | --- | --- |
| `lint` | `uv run --locked ruff format --check .` and `uv run --locked ruff check .` | Python formatting and lint rules |
| `test` | `uv run --locked pytest` | CPU unit and fixture tests |
| `neural-training-cpu` | `uv run --locked --group training bash scripts/check_neural_training.sh` | Fits the synthetic checkpoint on CPU, checks replay and risk gradients, and verifies the shared checkpoint/order fixture. |
| `rust-checks` | `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings` and `cargo test --workspace --locked` | Formatting, Clippy lints and simulator tests. CI also measures line and function coverage. |
| `research-smoke` | `uv run --locked python scripts/run_research_demo.py` | Runs the Rust simulator on synthetic fixtures, checks the registry and computes study statistics in fixture mode. |

To reproduce the published hedge figures, follow the [figure check](docs/research/hedge-diagnostics.md#reproduce-both-figures). Keep routine checks on small fixtures with fixed seeds. Add a test for the financial invariant, boundary or interface affected by a change.

PR workflows use read-only repository permissions and actions pinned by commit SHA. The fixture jobs run without Kaggle credentials. Request a substantive review for workflow changes. The [repository settings](docs/repository-settings.md) describe the merge rules.

## Данные и эксперименты

Следуем [контракту данных и Kaggle](docs/data-and-kaggle.md). В Git храним код,
конфиги, небольшие синтетические fixtures и metadata с hashes. Исходные данные,
сгенерированные массивы, checkpoints, логи обучения и выгрузки Kaggle — вне Git.
`.env`, `kaggle.json`, API-токены и пароли не коммитим и не вставляем в PR.

Лев готовит воспроизводимый train/validation release; Тим подключает его к
обучению по зафиксированным version и SHA256. Финальные test seeds не участвуют
в выборе модели. В результатах сохраняем commit, config, seeds и версии данных.
Изменения гипотез, метрик, границ split и порядка событий отдельно описываем
в PR; уже полученные результаты не служат основанием переписать гипотезы.

Native issue dependencies задают порядок окончательной приёмки. Готовить
прототип можно при открытых блокерах. При закрытии блокера проверяем связи
и вручную обновляем `ready` и `blocked` у зависимых задач.

Заимствованный код и AI-assisted фрагменты отмечаем у места использования;
даём источник и описываем, что проверили. Автор PR отвечает за результат.

## DoD для любого PR

- Задача и ожидаемое поведение описаны, пункты DoD issue выполнены.
- Тесты проверяют затронутое поведение, все обязательные проверки проходят.
- Интерфейсы, конфиги и инструкции обновлены, если изменились.
- Данные/веса воспроизводимы по metadata; secrets и большие файлы отсутствуют.
- Предметные замечания разобраны, если было review.
