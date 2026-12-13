# Воспроизведение материалов валидации

[Вернуться к материалам защиты](README.md)

## Сборка отчёта и слайдов

Для просмотра достаточно [отчёта](study.pdf) и [слайдов](slides.pdf).
Для повторной вёрстки использованы Python 3.12, ReportLab 4.4.9 и шрифты
Arial в начертаниях Regular, Bold, Italic и Bold Italic. Скрипты читают
`Arial.ttf`, `Arial Bold.ttf`, `Arial Italic.ttf` и `Arial Bold Italic.ttf`
из одного каталога. ReportLab нужен только при работе с вёрсткой.

Запустите команды из корня репозитория в окружении с ReportLab.
Задайте `FONTS` как путь к каталогу со шрифтами. [Исходный текст](https://github.com/incRED1bl/Deep-Hedging/blob/da6bc61f4af3564d419902b17fdea2663b31e88a/docs/report/study.md)
и ссылки в PDF закреплены на одной версии материала. Если коммита нет
в локальной истории, сохраните исходный Markdown по ссылке в
`$out/study.md` вместо вызова `git show`.

```bash
out="$(mktemp -d)"
git show da6bc61f4af3564d419902b17fdea2663b31e88a:docs/report/study.md > "$out/study.md"
python docs/defense/study.py "$out/study.md" --fonts "${FONTS:?}" --output "$out/study.pdf"
python docs/defense/slides.py "$FONTS" "$out/slides.pdf"
```

[Скрипт отчёта](study.py) разбирает заголовки и таблицы этой версии текста.
[Скрипт слайдов](slides.py) содержит данные рисунков и ссылки на источники.
При обновлении результатов проверьте оба документа, включая переносы страниц.
Получившиеся PDF находятся в `$out`.

## Проверка чисел и графиков

1. [Для таблиц в отчёте](https://github.com/incRED1bl/Deep-Hedging/blob/da6bc61f4af3564d419902b17fdea2663b31e88a/docs/report/finalization.md) нужны метрики, исходные записи 1 000 ячеек и подтверждённая контрольная сумма индекса.
2. [Для пяти рисунков](https://github.com/incRED1bl/Deep-Hedging/blob/6723b98e937742e02b7c46359d00f1dc99608839/docs/report/validation-diagnostics.md#как-воспроизвести-пример) нужны журналы сценария 30000. На каждом рисунке показаны позиция хеджера №160 на закрытии 500 и фактические сделки на шагах 501–520.
3. [Для расчёта потока сделок](https://github.com/incRED1bl/Deep-Hedging/blob/7435900c06794a29d312ef3314c1a123b58b6b48/docs/hedge-flow.md) нужны полные журналы всех ячеек. В [таблицах](hedge-flow.md) показатели усреднены по 50 сценариям для каждой стратегии и ставки.

Колонку «Подано» рассчитывают отдельно по `matrix/source/market-source-cells/`.
В каждой ячейке берут `ledger_totals.hedger_requested_lots`, умножают на
0,01 акции в лоте и делят на 2 000 дней наблюдения. Для второй таблицы
сначала вычитают показатель Black–Scholes из показателя сети при одинаковых
сценарии и ставке, затем усредняют разности.

## Сверка целевой позиции в Python и Rust

[Проверка выбранной модели](validation_reference.py) использует 769 сохранённых
решений из 250 ячеек нейросети на валидации. Для каждого решения скрипт
восстанавливает входы для Rust из признаков, проверяет долю по записи в архиве
и переводит прогноз Python в акции. Размер контракта равен одной акции.

Для этого шага нужны локальный кандидат модели с `checkpoint.json`
и `market-config.json`, а также [проверенная копия архива](https://github.com/incRED1bl/Deep-Hedging/blob/3d0049276d7bfef76e210cbd9dd5b5c987480289/docs/validation-archive.md).
Укажите их каталоги в `FREEZE` и `PREPARED`. Понадобятся окружение проекта
и Rust. Эталон содержит построчные данные валидации и остаётся локальным.

```bash
export NEURAL_CHECKPOINT="${FREEZE:?}/checkpoint.json"
export ACTIONS="${PREPARED:?}/actions.json"
out="$(mktemp -d)"
export NEURAL_REFERENCE="$out/reference.json"
PYTHONPATH=src python -B docs/defense/validation_reference.py &&
cargo test --locked -p market-sim --test policy_batch \
  external_portable_checkpoint_matches_python_targets -- --ignored --nocapture
```

На [проверенной версии модели](https://github.com/incRED1bl/Deep-Hedging/pull/129#pullrequestreview-6315591027) наибольшее абсолютное расхождение составило
0 акций при допуске 10⁻¹². Отдельно проверены
[35 граничных примеров](../architecture/strategy-integration.md#compare-the-exported-checkpoint-with-python).
