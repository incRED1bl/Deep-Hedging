# От четырёх обучений до передачи модели в рынок

Работайте из корня репозитория в одном checkout с проверенными версиями trainer, classical policies и market adapter. Команды рассчитаны на Bash или Zsh, Python 3.12 и закреплённый uv. Каталог `artifacts/` исключён из Git.

## Подготовить четыре job офлайн

Создайте общий конфиг из примера. Заполните в нём свой Kaggle username, полный `source_commit`, внешний pin Льва, локальный путь к распакованному release и mount на Kaggle. Для исходного slug подойдёт `finmath-train`. Проверьте digest образа, версии библиотек и допустимую длительность удалённого запуска в `kernel.run_timeout_seconds`. Поле `wait_seconds` управляет ожиданием клиента. Описание каждого поля и восстановления receipt есть в [инструкции для одного job](kaggle-training-workflow.md).

```bash
work=artifacts/validation-16
mkdir -p "$work"
cp kaggle/templates/training-job.json.example "$work/training-job.json"
git rev-parse HEAD
```

После заполнения конфига задайте пути к локальному релизу и независимому JSON pin. Переменную `market_commit` установите в полный SHA той версии симулятора, которую команда собирается запускать. Здесь и далее используются функции оболочки для одинакового набора зависимостей.

```bash
release=/absolute/path/to/verified-release
pin=/absolute/path/to/external-dataset-pin.json
market_commit=$(git rev-parse HEAD)
jobs="$work/jobs"
pyr() { uv run --locked --group release python "$@"; }
job_remote() { uv run --locked --group release --group kaggle python scripts/kaggle_job.py "$@"; }

(
  pyr -m finmath.validation_jobs plan --template "$work/training-job.json" --output-dir "$jobs" || exit $?
  pyr -m finmath.validation_jobs validate-plan --plan "$jobs/plan.json" || exit $?
  for cfg in "$jobs"/w*/training-job.json; do
    pyr scripts/kaggle_job.py --config "$cfg" prepare || exit $?
    pyr scripts/kaggle_job.py --config "$cfg" validate || exit $?
  done
)
```

Генерация создаёт четыре каталога для ширин 32/64 и learning rates 0.0003/0.001. В каждом job закреплены seed 40000, 100 эпох и 20 контрольных точек. Стадии `prepare` и `validate` сверяют локальный выпуск с внешним pin. На этом шаге отправок в Kaggle нет.

## Получить четыре результата

Следующий блок предназначен для ручного запуска после выдачи доступа к опубликованному train/validation release #21. Он отправляет по одному job и скачивает результат точной kernel version. При ошибке цикл останавливается. Для продолжения выберите единственный нужный конфиг из плана. Если отправка уже произошла, восстановите receipt через `recover --version N` либо продолжите `download` с существующим receipt. Повторный запуск всего цикла для восстановления не нужен.

```bash
(
  for cfg in "$jobs"/w*/training-job.json; do
    job_remote --config "$cfg" submit || exit $?
    job_remote --config "$cfg" download || exit $?
    pyr scripts/kaggle_job.py --config "$cfg" verify || exit $?
  done
)
```

Терминальный сбой можно зарегистрировать через read-only API по оригинальному receipt, например командой `uv run --locked --group release --group kaggle python -m finmath.validation_jobs record-failure --plan "$jobs/plan.json" --job w32-lr-0003`. Сохраните исходный снимок ответа Kaggle с receipt. При независимой приёмке его происхождение можно проверить по той же версии в Kaggle. У неприсланных результатов статус `unreported`. Для повторного сбора после поступления данных выберите новое имя файла реестра.

## Выбрать checkpoint и band

```bash
pyr -m finmath.validation_jobs collect --plan "$jobs/plan.json" --output "$work/registry.json"
pyr -m finmath.validation_replay classical --release "$release" --pin "$pin" --output "$work/classical.json"
pyr -m finmath.validation_replay select --registry "$work/registry.json" \
  --classical "$work/classical.json" --output "$work/selection.json"
```

Реестр восстанавливает каждый кандидат через verifier #61 и оригинальный receipt. Classical replay использует тот же premium, позицию после исполнения, следующую цену закрытия, непрерывные доли акций, комиссии и funding, что и обучение. Селектор сравнивает среднее пяти энтропийных рисков MLP на одних и тех же validation episodes, выбирает band для каждой комиссии и записывает BS и Leland как ориентиры. Отчёт и SHA256 сохраняются рядом. Код возврата при неполном наборе ненулевой, в отчёте остаются покрытие и причины. [Критерий и tie-break](validation-selection.md)

The selection report and CLI summary expose `comparison_status`. It is `complete` when BS and Leland both have finite P&L for every validation episode at all five fees. A missing or failed baseline makes it `incomplete`, sets the overall status to `blocked`, and returns exit code 1. The report retains the checkpoint and band choices and lists the affected baseline fees in `blockers`.

## Передать выбранную политику

Для принятого `selection.json` сохраните независимо проверенные SHA отчёта и конфигурации рынка. В примере SHA отчёта читается из sidecar, конфигурация берётся из сверенного ранее release. `prepare` сам находит исходный job по ключу победителя и перепроверяет receipt, версию kernel, эпоху и веса.

```bash
market_config="$release/simulation-config.json"
selection_sha=$(cat "$work/selection.json.sha256")
config_sha=$(shasum -a 256 "$market_config" | cut -d ' ' -f 1)
pyr -m finmath.market_handoff prepare --registry "$work/registry.json" \
  --classical "$work/classical.json" --classical-sha256 "$(cat "$work/classical.json.sha256")" \
  --selection "$work/selection.json" --selection-sha256 "$selection_sha" \
  --release "$release" --market-config "$market_config" \
  --market-config-sha256 "$config_sha" --market-commit "$market_commit" \
  --output "$work/handoff"
```

В `handoff/candidate` лежат точные веса и versioned metadata. В `handoff/market-plan.json` находятся 1000 запланированных ячеек для 50 validation seeds, четырёх политик и пяти комиссий. За выполнение матрицы, реальные исполнения и графики отвечает команда рынка. Для следующего шага сохраните выведенный `handoff_sha256`. Требования к источнику рыночных данных, команде `finalize` и существующему freeze validator описаны в [контракте передачи](market-handoff.md).

Для одной ячейки из плана можно получить точный конфиг и аргументы Rust без ручного переноса полуширины или имени checkpoint. Команда сохраняет `config.json`, печатает JSON-массив аргументов для `run_scenario` и оставляет выполнение симулятору #15. Подставьте значение `handoff_sha`, полученное на предыдущем шаге.

```bash
pyr scripts/prepare_market_cell.py --handoff "$work/handoff" --handoff-sha256 "$handoff_sha" \
  --scenario-id validation-30017-band-10bps --output-dir "$work/cell-30017-band-10bps"
```

After running the generated command, use the [cell evidence exporter](market-handoff.md#export-a-completed-validation-cell)
to check the original actions, executions, contract outcomes and daily equity.

## Отдельно воспроизвести обучающий smoke

```bash
uv run --locked --group training python -m finmath.training.mlp_fixture "$work/synthetic-smoke"
uv run --locked --group training python -m finmath.training.fixture_audit "$work/synthetic-smoke" \
  > "$work/synthetic-selection.json"
```

Smoke обучает одну MLP на CPU, использует 64 синтетических train paths и 16 отдельных validation paths. Аудит заново вычисляет train-нормализацию и P&L на пяти комиссиях после загрузки весов. В отчёте `split=fixture` один кандидат имеет статус `eligible`, а итоговый статус `blocked` отражает неполную сетку. Исследовательский pipeline ожидает исходные Kaggle receipts и protocol release.
