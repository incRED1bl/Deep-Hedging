# Диагностика позиций и сделок DL

<!-- AI assistance: OpenAI Codex, 2026-11-28 (workflow and fixture documentation). -->

Скрипт читает журнал рынка версии 1 из #29. Для выбранного хеджера он
восстанавливает позицию от проводки `opening` и на каждом шаге прибавляет
купленные лоты и вычитает проданные. В верхней панели показана позиция
после клиринга. В нижней читаются отдельно суммарный объём покупок
и суммарный объём продаж. Обе оси Y используют акции, а общий шаг X
соответствует файлу журнала. Масштаб Y определяется отдельно для каждого
графика. Окно включительно. Для расчёта входящей позиции нужны также все
файлы с нулевого шага до начала окна.

## Фиксированные сценарии

Используем журнал симулятора из коммита
`de3a66adeb7031296a51e3e1901e0249634eeca8` (#29) и его прототип MLP.
Общие параметры для обоих примеров взяты из `integrated-scenario.json`
при 200 агентах, 10 шагах burn-in и 40 наблюдаемых шагах. Комиссия 10 б.п.
за сторону, размер лота 0,01 акции. Seed принадлежит fixture-диапазону #1.

| Seed | Агент | Шаги | График |
| --- | --- | --- | --- |
| 1701 | 160 | 6–35 | [Позиция и сделки](hedge-diagnostics/seed-1701.svg) |
| 1702 | 160 | 6–35 | [Позиция и сделки](hedge-diagnostics/seed-1702.svg) |

На шаге 8 сценария 1702 исполнены девять продаж объёмом 0,20 акции
в сумме. Позиция уменьшается с 0,61 до 0,41 акции. На предыдущем шаге
у агента не было исполнений, что видно по горизонтальному участку
позиции и отсутствию столбика. Сами по себе эти наблюдения описывают
исполнение прототипа. Для интерпретации решений обученной сети нужно
сопоставить фактическую позицию с целевой позицией политики, принятыми
заявками, доступной ликвидностью и условиями по опциону. Журнал версии 1
публикует сделки. Причину расхождения с целевой позицией по нему одному
установить нельзя.

Для #16 и #17 фиксируем идентификаторы запусков, модели, seed, политику,
комиссию, ID хеджера и окно до просмотра результатов validation. На
одном seed стратегии получают общие экзогенные шоки, а траектория цены
может отличаться из-за поданных заявок. Fixture-графики показывают
работу диагностики на синтетических весах. Интерпретация обученной
сети для #19 зависит от результатов #18.

## Воспроизведение

Команды запускаются из корня репозитория на Python 3.12 и установленном
Rust. Версия движка взята из #29, веса из её тестового примера.
Графики и журналы сохраняются во временную папку.

```sh
work=$(mktemp -d)
mkdir "$work/engine"
git archive de3a66adeb7031296a51e3e1901e0249634eeca8 | tar -x -C "$work/engine"
exe_manifest="$work/engine/Cargo.toml"
fixtures="$work/engine/crates/market-sim/tests/fixtures"

for seed in 1701 1702; do
  python3.12 - "$fixtures/integrated-scenario.json" "$work/scenario-$seed.json" "$seed" <<'PY'
import json
import sys
from pathlib import Path

source, output, seed = sys.argv[1:]
config = json.loads(Path(source).read_text(encoding="utf-8"))
config.update(seed=int(seed), burn_in_days=10, observed_days=40)
Path(output).write_text(json.dumps(config), encoding="utf-8")
PY
  cargo run --locked --manifest-path "$exe_manifest" -p market-sim --example run_scenario -- \
    "$work/scenario-$seed.json" neural "$work/journal-$seed" "$fixtures/prototype-model.json"
  PYTHONPATH=src python3.12 -m finmath.hedge_diagnostics "$work/journal-$seed" \
    --agent 160 --start 6 --end 35 --label 'Fixture neural' --output "$work/seed-$seed.svg"
  cmp "$work/seed-$seed.svg" "docs/research/hedge-diagnostics/seed-$seed.svg"
done
```
