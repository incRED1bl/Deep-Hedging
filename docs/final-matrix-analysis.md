# От итоговой матрицы #18 к анализу #19 и выпуску #20

## Приёмка матрицы

Открывайте манифест итоговых seeds только после приёмки заморозки #17 и
[утверждения выпуска в протоколе](metrics-and-statistics.md#run-the-final-analysis)
с `final_test_seed_manifest.used_for_runs=true`. До запуска #18 дождитесь
слияния изменений #124 и протокола в `main`. Запускайте эксперимент на чистом
коммите `main` **после squash**. Его полный SHA попадёт в `experiment_commit`
и должен остаться предком коммита выпуска. При squash в историю `main` попадает
новый коммит с другим SHA. Поле `source_commit` отдельно фиксирует версию
исходного кода симулятора.

1. После завершения матрицы повторите [команду #18](market-handoff.md#run-the-final-test-matrix)
   на том же коммите с теми же входами и `FINAL_WORK`, без `--limit`.
   Дождитесь успешной сверки журналов и опубликованных файлов. В итоговой
   сводке должны быть `completed=1000`, `resumed=1000` и `failed={}`.
2. После сверки владелец запуска командой
   `shasum -a 256 "$FINAL_WORK/matrix/provenance.json"` вычисляет SHA256
   и передаёт его независимо от файлов. Используйте этот хеш как `PROVENANCE_SHA256`.
   Значение `market_source_sha256` в сводке относится к индексу источников.
3. Сохраните исходный каталог для аудита. Для анализа нужны
   `matrix/provenance.json`, `matrix/metrics.json` и
   `matrix/source/market-source.json`. Возьмите `FREEZE`, независимо
   подтверждённый `FREEZE_SHA256`, `RELEASE` и `FINAL_SEEDS` из запуска #18.

## Анализ и иллюстрации

Выполните команды из корня репозитория в окружении проекта с группой `release`.
Используйте тот же утверждённый протокол, что и в #18. Выберите новые каталоги
вне входных данных.

```sh
STAGED=artifacts/final-19
EXHIBITS=artifacts/exhibits-19
python scripts/analyze_final_matrix.py \
  --matrix "$FINAL_WORK/matrix" --provenance-sha256 "$PROVENANCE_SHA256" \
  --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA256" \
  --release "$RELEASE" --seed-manifest "$FINAL_SEEDS" --output "$STAGED"
```

В `STAGED` появятся четыре файла. Сохраните их без ручных правок.

| Файл | Что сверить |
| --- | --- |
| `analysis.json` | Режим `final`, `n_seeds=50`, SHA256 протокола и исходного манифеста seeds. |
| `results.csv` | Три строки H1–H3 с поправкой Холма в полной точности. |
| `scenario.json` | Базовая конфигурация из принятой заморозки. |
| `provenance.json` | `experiment_commit`, SHA256 анализа и сценария, публичные идентификаторы и хеши данных и модели. |

В этом `provenance.json` поля `dataset.id`, `dataset.version` и `dataset.sha256`
берутся из `release_id`, строкового представления `dataset_version` и
`manifest_sha256`. Для `model.id` используется `mlp`, для `model.version`
и `model.sha256` — SHA256 байтов замороженного checkpoint.

Сформируйте таблицы и SVG через #122 и повторите команду с `--check`
для побайтной сверки. Обе команды читают готовый анализ.

```sh
python -m finmath.statistics.exhibits --mode final \
  --analysis "$STAGED/analysis.json" --output "$EXHIBITS"
python -m finmath.statistics.exhibits --mode final \
  --analysis "$STAGED/analysis.json" --output "$EXHIBITS" --check
```

## Проверка выпуска

Попросите второго участника независимо воспроизвести контрольный запуск и
анализ. Добавьте проверенные `report.pdf` и `slides.pdf` в `STAGED`.
Для локальной проверки #119 выберите новый каталог. Понадобится Rust для
проверки сценария.

```sh
python scripts/package_research_release.py --source "$STAGED" --output dist/submission-check
```

В комплект войдут два PDF, CSV, сценарий и созданный упаковщиком `manifest.json`.
Для [PR выпуска](research-release.md) перенесите в `research/submission/`
только шесть проверенных файлов из `STAGED` после завершения оценки.
Оставьте исходную матрицу, журналы, веса и приватные входы вне Git.

По [§7.1 протокола](protocol.md#71-пространства-seeds) после оценки отдельно
опубликуйте исходный манифест seeds с сохранением точных байтов и сверьте
его SHA256 с протоколом. Манифест явно передают анализатору через
`--seed-manifest`. Команды иллюстраций и упаковки его не открывают
и автоматически не публикуют.
