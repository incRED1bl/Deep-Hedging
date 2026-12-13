# Как проверить итоговый отчёт и слайды

[Отчёт](report.pdf) · [Текст](../report/final-study.md) · [Слайды](final-slides.pdf) ·
[План на 10 минут](../report/rehearsal.md) · [Результаты](../report/final-results/README.md)

## Данные

- В таблице 1 использована [проверка калибровки](../report/data-and-calibration.md).
  Параметры в таблице 1а соответствуют [базовому сценарию](../../research/calibration/bs-reference-2026-12-06/simulation-config.json).
- Таблицы 2–3 и пример исполнения на слайде 5 относятся к [валидации](reproduction.md).
- Для таблиц 4–9 и слайдов 6–8 нужны [публичные агрегаты](../report/final-results/).
  Графики берутся из того же каталога. Таблица 6 использует диапазоны LOO
  из конца [диагностики](../report/final-results/index.md). В строках H1 и H3
  умножаем доли на 100 для перехода к процентным пунктам.
- Для сверки полных контрактов и частичных исполнений используйте закрытую
  матрицу после [проверки её хешей](../final-matrix-analysis.md). Просуммируйте
  длины `contract_outcomes` и поля `ledger_totals.partial_fill_orders`
  в записях `source_rows` из `finmath.market_source`. Проверка охватывает
  1 000 ячеек. Суммы равны 3 962 000 и 190 279 соответственно.

## Сборка без доступа к закрытым данным

Запускайте из корня проекта в Python 3.12. Для PDF использованы ReportLab 4.4.9,
`resvg-py` из группы `release` и шрифты Arial, Arial Bold, Arial Italic и
Arial Bold Italic в формате TTF. Укажите каталог шрифтов в `FONTS`.
Сборка читает только публичные таблицы, текст и два SVG. Для контроля
округлений таблиц 4, 5, 7, 8 и 9 достаточно стандартного окружения тестов.

```sh
uv run --locked pytest tests/test_final_report.py
out="$(mktemp -d)"
uv run --locked --group release --with reportlab==4.4.9 python docs/defense/final_study.py \
  --fonts "${FONTS:?}" --output "$out/report.pdf"
uv run --locked --group release --with reportlab==4.4.9 python docs/defense/final_slides.py \
  "$FONTS" "$out/slides.pdf"
```

[Комплект сдачи](../research-release.md) проверяют отдельно на выбранном
коммите после независимой сверки результатов. Лист вкладов с подписями
участников хранится отдельно от репозитория.
