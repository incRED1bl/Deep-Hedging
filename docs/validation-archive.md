# Подготовка архива #16 к проверке #17

В [архиве #16](https://github.com/incRED1bl/Deep-Hedging/issues/16#issuecomment-7562052457)
файл `review-evidence/actions.json` содержит только массив `records`. Для
[формата #17](freeze-fixture.md#исследовательский-комплект-v1) нужны ещё
`schema_version=1` и `split=validation`. Скрипт создаёт отдельную копию отчёта
и действий. Он сохраняет записи в исходном порядке, копирует графики без изменений
и обновляет только SHA256 действий внутри отчёта. Исходный архив оставьте без изменений.

## Подготовка копии

Возьмите SHA256 исходного отчёта из [публикации #15](https://github.com/incRED1bl/Deep-Hedging/issues/15#issuecomment-7548950633).
Укажите корень распакованного архива в `ARCHIVE` и новый каталог за его пределами в `PREPARED`.

```bash
uv run --locked --group release python scripts/prepare_validation_archive.py \
  --evidence "$ARCHIVE/review-evidence" \
  --evidence-sha256 a60f2af852c64ebf8fd6536fec7f9bbbed59be71cd896dbc0f5dc11c481ef530 \
  --output "$PREPARED"
```

Команда сверяет хеши всех вложений и проверяет, что отчёт содержит завершённые
validation-ячейки и действия для всех DL-сценариев. Она отклоняет уже дополненные
файлы действий. Сохраните JSON-вывод с исходными `original_evidence_sha256`,
`original_actions_sha256` и новыми `evidence_sha256`, `actions_sha256`.
Передайте новый хеш отчёта проверяющему отдельно от подготовленной копии.

## Обязательная проверка перед использованием

Подготовка копии не подтверждает корректность модели и рыночных результатов.
После командной приёмки выполните штатный [`finalize`](market-handoff.md#приёмка-и-freeze).
В `EVIDENCE_SHA256` укажите новый `evidence_sha256`. Используйте
[исходный handoff](https://github.com/incRED1bl/Deep-Hedging/issues/16#issuecomment-7493635331),
его train/validation release и [исходный индекс рынка](https://github.com/incRED1bl/Deep-Hedging/issues/15#issuecomment-7548950633).
Рядом с `market-source.json` должен находиться полный каталог `market-source-cells/`.

```bash
uv run --locked --group release python -m finmath.market_handoff finalize \
  --handoff "$HANDOFF" \
  --handoff-sha256 1bd625a2507579ea51a7a856306b8879d1990d5958a20c578d6b05258969370e \
  --release "$RELEASE" \
  --evidence "$PREPARED" --evidence-sha256 "$EVIDENCE_SHA256" \
  --market-source "$MARKET_SOURCE_FILE" \
  --market-source-sha256 4350b5e15bc9915b89c9c4bf447dec2d33237094e502c4cb15ab0fb4e0e6ba3c \
  --output "$FREEZE"
```

При любой ошибке остановите передачу. После успешной проверки сохраните
`manifest_sha256` вместе с историей исходных и новых контрольных сумм.
