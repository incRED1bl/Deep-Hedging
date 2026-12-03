# Финансовый эталон: issue #5

Независимая реализация в `src/finmath/finance/`, без новых runtime dependencies.
Источник модели: [Black & Scholes (1973)](https://doi.org/10.1086/260062).
Код и примеры подготовлены с помощью ChatGPT и проверены аналитическими
пределами, ручными денежными потоками и численными производными.

## Цена, единицы и греки

`european_call(spot, strike, years, volatility, rate=0)` — European call без
дивидендов. spot/strike в одной валюте, years — торговые дни / 252,
volatility — годовая sigma в долях. rate — **непрерывная** годовая ставка.
Цена и греки возвращаются на одну акцию базового актива:

- delta = dC/dS; short-call хеджер держит `size_shares * delta` акций;
- gamma = d²C/dS²;
- vega = dC/dsigma, на единицу sigma; для движения на 1 процентный пункт
  умножить на 0.01.

При T=0 цена равна payoff. На детерминированном kink принята delta=0.5,
gamma=None, поскольку обычной второй производной там нет. При sigma=0
возвращается дисконтированный intrinsic; vega на ATM — правая производная.
Допуск для «почти ATM» не применяется: две разные представимые цены
не сливаются в одну границу. Для ledger funding используйте отдельный
`funded_european_call(spot, strike, remaining_days, volatility,
annual_simple_rate=0, days_per_year=252)`. Он сохраняет целое число дней
и точное сокращённое отношение дневного множителя. Дисконтированный
страйк округляется один раз в binary64 в исходных единицах цены; сторона
определяется сравнением цены с этим порогом, а не вычитанием логарифмов.
Короткие рациональные степени считаются точно. Для больших степеней
используется возведение в степень двоичным алгоритмом с нижней и верхней
десятичными границами; точность увеличивается, пока обе границы не округлятся
в один binary64. Поэтому ограничение размера целых чисел не переключает
расчёт на приближённую экспоненту, в том числе на горизонте uint32.

Побитовое совпадение delta на границе с Rust не гарантируется. Python
сравнивает исходный `S` с округлённым `K * discount`, используя десятичное
представление `K` для точной рациональной арифметики. Rust `CallPricing::terms`
получает уже округлённое отношение целых тиков `S_ticks / K_ticks` и сравнивает
его с безразмерным порогом discount. Разный порядок нормализации и округления
может выбрать разные стороны границы при sigma=0 или очень малой sigma.
Например, при `S=90.522271907`, `K=100.04159`, 504 днях, `D=252`,
`r_simple=0.05`, `sigma=0` Python даёт delta=0.5. В Rust отношение цен
равно `0.9048463934549621`, порог — `0.9048463934549622`, поэтому delta=0.
Это ограничение сравнения двух API, а не основание вводить ATM-допуск в эталон.

Обычный `european_call` принимает непрерывную ставку: из одного её float
восстановить исходные funding и число дней невозможно.
Ordinary inputs use the binary64 path in `black_scholes.py`, with `erf` at
zero log-forward moneyness and an OTM value plus intrinsic for ITM calls.
Tiny total volatility, extreme price/time scales, and normal tails use the
bounded standard-library Decimal path in `_extended_black_scholes.py`.
It keeps products and Greek denominators unrounded until the final conversion.
Positive sigma and time therefore remain stochastic even when their binary64
product `sigma * sqrt(T)` underflows. Exact rational drift arithmetic preserves
cancellation when `r + sigma**2/2` is zero despite huge individual terms.

For OTM prices, `R(x) = Phi(-x) / phi(x)` factors out the shared density.
A central normal integral and Laplace's continued fraction evaluate `R`.
Close arguments use one local derivative expansion for their difference,
avoiding cancellation and discontinuities between those two evaluations.
Very large standardized arguments saturate before exponentiation. Decimal
precision depends on finite-input volatility digits, never on a huge exponent.
Delta-only queries retain the ordinary CDF path whenever total volatility is
normal and bounded, without evaluating price or Greek products.
The independent fixtures in `tests/fixtures/black-scholes-finite-extremes.json`
use an integral of vega, verified at 80 and 130 decimal digits.

From the repository root, recompute price, delta, gamma and vega for every
fixture case with the standalone oracle.

```bash
uv run --no-project --with mpmath==1.3.0 python scripts/regenerate_option_reference.py
```

The command checks agreement after binary64 rounding and compares the
regenerated JSON with the checked-in fixture. Append `--write` to update it
after the precision check passes. The temporary environment leaves the
project and its test dependencies untouched.

Искусственного sigma floor нет. Неопределённая gamma не подменяется нулём.
При некорректных входах или непредставимых цене/греках возвращается ValueError,
включая переполнение правой vega при sigma=0. В момент экспирации vega=0.
Это скалярный численный эталон, не дифференцируемый PyTorch training layer.

## Ставка: устранение разницы между pricing и ledger

Соглашение #2: cash accrues по простой дневной ставке `r_simple / D`.
Чтобы pricing использовал тот же денежный счёт до округления, выбираем:

```text
r_cont = D * log(1 + r_simple / D)
exp(-r_cont * days / D) = (1 + r_simple / D) ** (-days)
```

Для дискретного pricing использовать `funded_european_call` с исходными
`remaining_days`, `r_simple` и `D`. `funding_to_continuous_rate(r_simple, D)`
остаётся преобразованием для непрерывных вычислений, но его результат
не содержит provenance дневного множителя. Входная ставка
квантуется до 1e-9, как FundingRate Rust. Дневной множитель должен быть
положительным. Его знак проверяется по целым `principal = D * 10⁹` и
`funded = principal + rate_units`. При `funded < principal/2` используется
`D * log(funded/principal)`, чтобы не терять малый положительный множитель
при дневной ставке около −1; иначе применяется `log1p`. При r=0 оба соглашения совпадают; базовый протокол не меняется.
Для K=$100, sigma=0, срока в один день, D=1 и r_simple=0.25
дисконтированный страйк равен $80. Следующие значения записаны в
`funding_pricing_cases` [общего JSON fixture](../tests/fixtures/finance-reference.json).

| Проверка | Spot | Цена за акцию | Delta |
| --- | ---: | ---: | ---: |
| Премия при выдаче | $100 | $20 | 1 |
| Текущая оценка живого call | $120 | $40 | 1 |
| Spot ниже дисконтированного страйка | $79 | $0 | 0 |

Python проверяет эти цены в целых денежных единицах с точностью из fixture.
Те же входы подходят для сверки выдачи, оценки и BS-цели в #14.
В прототипе #29 (`de3a66a`) эти три проверки дают $22.12, $42.12 и delta=1
при $79, поскольку pricing напрямую использует ставку из конфигурации.
Округление дневных процентов в cash ledger проводится отдельно.

## Фактические сделки и P&L

`Instrument` фиксирует integer cash precision, tick value в cash units и lot
size в microshares (1 share = 1 000 000). Суммы и количества — целые числа.
Rates квантуются как в Rust: сначала binary64 произведение rate × 10⁹,
затем округление половин от нуля. Десятичная строка не участвует: для
0.0005000005 произведение чуть ниже 500000.5, результат — 500000.
Cash округляется к ближайшему unit,
половины — от нуля. Сначала округляется notional, потом fee.
`price_units` переводит неотрицательную модельную цену в booked cash units.
Округление её десятичной записи не зависит от точности Decimal у вызывающего кода.

`HedgeAccount` — неизменяемое состояние одного продавца call. `Fill` содержит
фактическое signed количество lots, не target и не размер заявки.
`advance_day` выполняет:

1. Fills: `cash -= signed_notional + one_way_fee`; меняются только исполненные lots.
2. Funding на cash в начале интервала, до fills текущего дня.
3. Cash settlement call по новой цене закрытия, если наступила экспирация.
4. Возвращает новое состояние. Новый call можно выпустить `issue` в этом close.

Старая stock позиция и cash сохраняются при roll. Call погашается один раз.
Отрицательный cash не обнуляется и не исключается. Ошибка не изменяет исходный
account; повторная попытка начинается с того же состояния. Это кредитное
допущение, а не модель дефолта и принудительной ликвидации.

```text
equity_t = cash_t + stock_mark_t - live_call_mark_t * size
net_P&L = equity_end - equity_start
```

Комиссии, premium, funding и payoff уже в cash и повторно не вычитаются.
При живом call требуется явный per-share mark; без него ошибка, не нулевая
стоимость обязательства. Все политики используют общую BS mark-функцию с
наблюдаемой sigma, не собственный Leland/DL pricing. Для observed P&L
baseline — equity после close 500, с его живыми call, а не исходный депозит.

Нормированная signed ошибка полного контракта:
`epsilon = -net_P&L / (issue_spot * size_shares)` после перевода P&L из cash
units в валюту. Положительная ошибка — shortfall.
Функция `normalized_shortfall(pnl_units, issue_spot_units, size_shares)` считает
тот же показатель непосредственно в одинаковых cash units.
Оставшийся stock оценивается
по expiry close без выдуманной принудительной сделки. При разнесённых roll
контрактный subledger и передача stock между ним и новым контрактом относятся
к #8/#13; агрегатный hedge P&L нельзя объявлять ошибкой одного контракта.

## Ручной пример и общий fixture

Начало: $200 cash + 2 акции по $100, equity=$400. Продан call на 2 акции,
K=$100, premium=$2.50/акция, expiry на втором шаге. На первом шаге из заявки
купить 3 акции исполнена **1** по $100; close этого аукциона тоже $100.
Fee=$0.10, funding на opening cash $205 при r_simple=0.252,D=252 равен $0.21.
Cash после первого шага — $105.11. На втором шаге хеджер не торгует; другие
участники формируют expiry close $110/$100/$90. Funding второго шага на
$105.11 округляется до $0.11; выплата использует close второго аукциона.

| Expiry close | Payoff | Итоговый cash | Stock | Net P&L |
| --- | ---: | ---: | ---: | ---: |
| $110 | $20 | $85.22 | $330 | $15.22 |
| $100 | $0 | $105.22 | $300 | $5.22 |
| $90 | $0 | $105.22 | $270 | -$24.78 |

Числа записаны в [общий JSON fixture](../tests/fixtures/finance-reference.json).
Python проверяет его через независимый account; Rust integration test использует
его с настоящим аукционом, частичным fill и domain cash/funding/payoff функциями.
Дополнительная сверка на #29 (`de3a66a`) дала те же cash и P&L во всех трёх
сценариях через реальные аукционы, `Ledger` и replay проводок. Booked DL replay
в #47 (`aeadeca`) вызывает `HedgeAccount` и сверяет частичные покупки и продажи
с заданными независимо fills на пяти комиссиях.

Старый cents fixture обнуляет fee для $2 notional при 10 bps. Новый fixture
ветки #29 (`de3a66a`) имеет cash precision=8 и tick value=1 000 000 units;
экономическая цена остаётся $100. Python regression проверяет оба масштаба,
не вводя минимальную комиссию и не увеличивая искусственно номинал позиции.

## Использование и проверки

```python
from finmath.finance import Instrument, funded_european_call

instrument = Instrument(8, 1_000_000, 10_000)
call = funded_european_call(100, 100, 20, 0.20, 0.05, 252)
booked_mark = instrument.price_units(call.price)
```

```sh
uv run pytest tests/finance
cargo test --locked --test finance_reference
```

Эти проверки устанавливают соответствие формул и денежных конвенций.
Исследование рыночных эффектов и оценка DL выполняются в последующих задачах.


### Регрессии дискретной границы (30.11.2026)

Проверяются `S=4, K=1, days=2, D=252, r_simple=-126` (delta=0.5),
граница `2**20` и обе соседние цены (delta 0/0.5/1), а также `S=99999999,
K=100000000, days=1, D=252, r_simple=0.00000252` (delta=0).
При sigma=0 и 1e-20 проверяются 15 сочетаний D=1/252/360 и числа
дней 1/2/6/20/60, включая соседние binary64 значения. Дневной множитель
сначала сокращается как Fraction из целых rate units; затем берётся
целая степень. До 4096 бит в числителе/знаменателе степень вычисляется точно;
для больших степеней используются направленные десятичные границы с
увеличением точности до однозначного округления в binary64, без перехода
на exp и без выделения памяти под неограниченные целые. Граница горизонта — uint32,
как у TradingDays Rust. Контроль максимального горизонта не строит большие степени.


### Delta без вычисления неиспользуемых греков

`funded_call_delta` принимает те же дискретные входы, что
`funded_european_call`, и возвращает только число delta. Оба входа используют
общие проверки, дневное фондирование, дисконтированный страйк и log-forward
moneyness. Delta-only путь не вычисляет цену, gamma и vega, поэтому
переполнение ненужного грека не запрещает конечную цель хеджа. Полный вход
по-прежнему отклоняет непредставимые греки; бесконечности и фиктивные нули
в результате не возвращаются.

Контроли: sigma=1e-308/1e-309/1e-320 при S=K=1 и одном дне;
S=4/K=1, два дня при funding -126/252; S=2**1023/K=1 при 1023 днях,
D=1, funding -0.5 и sigma=.01. В последнем случае delta проверяется
по аналитическому Phi(sigma*sqrt(T)/2), хотя vega не помещается в float.
Для тех же S/K, срока и funding при sigma=0 правая vega также не помещается
в float: полный pricing возвращает ValueError, а funded_call_delta даёт 0.5.
При S=K и ненулевом funding, слишком малом для изменения округлённого
страйка, сохраняется исходный log-discount: D=100000000, r_simple=±1e-9
и sigma=1e-20 дают delta=1/0, а не ложное значение ATM=0.5.
