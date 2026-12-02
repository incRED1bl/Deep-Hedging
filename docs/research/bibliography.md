# Единый список литературы и матрица источников (issue #3)

Сборка общего списка: Федя (`@Perf0rator4`).
Вклады команды: протокол и гипотезы #1 (`PR #32`), классические стратегии #10 (`PR #40`),
эмпирические и ABM-источники калибровки от Льва (`PR #35`), DL-источники от Тима (`PR #44`).
Daniil Parfenov (`@bani2016up`) contributed the market-design sources [B17] and [B18] in [PR #66](https://github.com/incRED1bl/Deep-Hedging/pull/66).
Перекрёстная проверка по issue #3: Тим (`@incRED1bl`) ↔ Федя (`@Perf0rator4`),
Даня (`@bani2016up`) ↔ Лев (`@Levonidor`).

**Coverage.** Of the 18 source cards, 17 link a DOI or arXiv identifier.
For 16 cards, the identifier belongs to the cited edition. The remaining DOI identifies the 2022 journal version of the 2019 working paper in [B5].
The project requires at least eight sources, including five articles or working papers with a DOI or arXiv identifier.
Для каждого источника указаны задача, метод, результат, применение в проекте,
уровень фактической проверки (полный текст vs abstract/summary) и ограничения переноса.
Непроверенные DOI и похожие arXiv ID не включались.

## 1. Распределение источников по разделам отчёта и гипотезам

| Раздел отчёта / элемент проекта | Ключевые источники | Связь с гипотезами и задачами |
| --- | --- | --- |
| Постановка задачи и deep hedging | [B1], [B2], [B3], [B15], [B16] | Обучение с комиссиями и мерой риска (#9, #12); разрыв price-taking replay vs ABM (#16, #19); границы признаков и истории |
| Классические стратегии и финансовый эталон | [B6], [B7], [B8], [B9], [B2] | Формулы BS, односторонняя поправка Leland, проекция no-action band (#5, #10) |
| Механизм обратной связи и мотивация гипотез | [B4], [B5], [B1], [B2], [B3], [B15], [B16] | Направления `H1` (short-gamma feedback), `H2` (сокращение ребалансировок), `H3` (чувствительность к комиссии) до запуска экспериментов (#1) |
| Эмпирические данные и калибровка ABM | [B10], [B11], [B12] | Стилизованные факты S&P 500/FRED, ACF доходности и модуля доходности, эндогенная кластеризация волатильности (#4, #11) |
| Market design and background traders | [B17], [B18] | Motivate uniform-price clearing and the check for volatility clustering from background traders when comparing hedge policies (#11, #20). |
| Статистический анализ и множественные проверки | [B13], [B14], [B10] | Поправка Holm для семейства `H1/H2/H3`, осторожность при тяжёлых хвостах и seed-level выводы (#1, #13, #19) |

### Inline citations in report drafts and architecture documents

| Document | Sources cited |
| --- | --- |
| `docs/report/models-and-statistics.md` | [B1], [B2], [B4]–[B10], [B13], [B14] |
| `docs/report/deep-hedging.md` | [B1]–[B4] |
| `docs/report/data-and-calibration.md` | [B11], [B12] |
| [Batch auction](../architecture/batch-auction.md) (architecture) | [B17] |
| [Market dynamics](../architecture/market-dynamics.md) (architecture) | [B18] |

The report drafts cite [B1]–[B14]. The architecture documents cite [B17]–[B18].
The final report (#20) still needs inline citations for [B15]–[B16] from the DL literature notes and [B17]–[B18] from the architecture documents. [DL literature notes](dl-literature.md)

## 2. Карточки источников

### [B1] Bühler, Gonon, Teichmann, Wood (2018) — Deep Hedging
- **Библиография:** Hans Bühler, Lukas Gonon, Josef Teichmann, Ben Wood (2018).
  *Deep Hedging*. [arXiv:1802.03042v1](https://arxiv.org/abs/1802.03042v1)
  ([HTML](https://arxiv.org/html/1802.03042v1)).
- **Задача и метод:** нейросетевая адаптированная стратегия динамического хеджирования
  при транзакционных издержках, ограничениях и выпуклой мере риска (включая entropic risk);
  численные эксперименты в синтетической модели Heston.
- **Результат:** сеть учится балансировать риск хеджирования и торговые издержки без
  аналитического решения стохастического управления.
- **Применение в проекте:** постановка функции потерь, использование фактической позиции
  во входе политики (#9, #12) и мотивация cost-aware поведения DL.
- **Проверка и ограничения:** проверен полный HTML. Работа не доказывает снижение
  волатильности при массовой замене когорты хеджеров в эндогенном ABM.

### [B2] Imaki, Imajo, Ito, Minami, Nakagawa (2021) — No-Transaction Band Network
- **Библиография:** Shota Imaki, Kentaro Imajo, Katsuya Ito, Kentaro Minami, Kei Nakagawa (2021).
  *No-Transaction Band Network: A Neural Network Architecture for Efficient Deep Hedging*.
  [arXiv:2103.01775v1](https://arxiv.org/abs/2103.01775v1)
  ([HTML](https://arxiv.org/html/2103.01775v1)).
- **Задача и метод:** теоретическая структура области бездействия (no-transaction band) и
  правило проекции текущей позиции на границы полосы (§4.1, ур. (12)–(13)) при
  пропорциональных издержках.
- **Результат:** учёт структуры области бездействия сокращает лишние ребалансировки и
  улучшает обучение на задачах авторов по сравнению со стандартной feed-forward сетью.
- **Применение в проекте:** правило проекции для классического baseline `band` (#10) и
  обоснование механизма сокращения торговой активности хеджеров (`H2`).
- **Проверка и ограничения:** проверены полный HTML, §4.1–§4.2. Оптимальность в модели
  авторов не гарантирует оптимальность нашей MLP и не определяет общий market turnover.

### [B3] Neagu, Godin, Simard, Kosseim (2024) — Deep Hedging with Market Impact
- **Библиография:** Andrei Neagu, Frédéric Godin, Clarence Simard, Leila Kosseim (2024).
  *Deep Hedging with Market Impact*.
  [arXiv:2402.13326v2](https://arxiv.org/abs/2402.13326v2)
  ([HTML](https://arxiv.org/html/2402.13326v2)).
- **Задача и метод:** обучение хеджированию с выпуклым и сохраняющимся во времени
  ценовым воздействием (market impact) в условиях конечной ликвидности.
- **Результат:** в низколиквидных режимах агент учится ослаблять и откладывать
  ребалансировки, чтобы снизить собственное ценовое воздействие.
- **Применение в проекте:** обсуждение конечной ликвидности и разрыва между price-taking
  replay-обучением и эндогенным аукционом (#16, #19).
- **Проверка и ограничения:** проверен полный HTML. Наша replay-сеть обучается без
  прямого impact и не получает это свойство автоматически; коллективный ABM-эффект
  статья не доказывает.

### [B4] Frey, Stremme (1997) — Feedback Effects from Dynamic Hedging
- **Библиография:** Rüdiger Frey, Alexander Stremme (1997).
  *Market Volatility and Feedback Effects from Dynamic Hedging*.
  Mathematical Finance, 7(4), 351–374.
  [DOI:10.1111/1467-9965.00036](https://doi.org/10.1111/1467-9965.00036)
  ([авторская версия](https://statmath.wu.ac.at/~frey/publications/bonnsfb310.pdf)).
- **Задача и метод:** равновесная модель влияния спроса динамических хеджеров на цену
  базового актива при неидеально эластичном предложении.
- **Результат:** проциклическая дельта-ребалансировка повышает волатильность актива;
  величина эффекта зависит от доли хеджеров и неоднородности выплат.
- **Применение в проекте:** ключевое обоснование механизма `H1`, выбора эндогенного
  аукциона и разнесённых экспираций (staggered issuance) в протоколе #1.
- **Проверка и ограничения:** проверены abstract и доступная авторская версия. Работа
  не гарантирует, что любое сокращение торговли DL обязательно снизит волатильность.

### [B5] Anderegg, Sornette, Ulmann (2019) — Feedback Effects in FX Options Markets
- **Библиография:** Benjamin Anderegg, Didier Sornette, Florian Ulmann (2019).
  *Quantification of feedback effects in FX options markets*. SNB Working Paper 2019-03
  ([страница SNB](https://www.snb.ch/en/publications/research/working-papers/2019/working_paper_2019_03)).
  Связанная журнальная версия: *Journal of International Money and Finance* (2022),
  [DOI:10.1016/j.jimonfin.2022.102627](https://doi.org/10.1016/j.jimonfin.2022.102627)
  (указывается как связанная версия, а не независимый источник).
- **Задача и метод:** модель обратной связи net delta-хеджирования с линейным impact и
  эмпирическая проверка на валютных опционах.
- **Результат:** short-gamma позиция более активно хеджирующей стороны связана с ростом
  реализованной спот-волатильности; критичны знак gamma и ликвидность.
- **Применение в проекте:** обоснование выбора когорты продавцов коротких call
  (`short gamma`) и нехеджирующегося покупателя в дизайне `H1`/`H3` (#1).
- **Проверка и ограничения:** проверены библиография и расширенное summary SNB;
  количественные оценки FX-рынка не переносятся в ABM.

### [B6] Black, Scholes (1973) — Classical Option Pricing
- **Библиография:** Fischer Black, Myron Scholes (1973).
  *The Pricing of Options and Corporate Liabilities*.
  Journal of Political Economy, 81(3), 637–654.
  [DOI:10.1086/260062](https://doi.org/10.1086/260062).
- **Задача и метод:** безарбитражная оценка европейских опционов через непрерывное
  дельта-хеджирование в модели геометрического броуновского движения без трений.
- **Результат:** аналитические формулы цены опциона и дельты.
- **Применение в проекте:** независимый финансовый эталон, mark-to-market живых call
  (#5) и основной компаратор `bs` для `H1`–`H3` (#1, #10).
- **Проверка и ограничения:** проверены библиография и abstract издателя; в дискретном
  ABM с комиссиями и ценовым воздействием непрерывная репликация нарушается.

### [B7] Leland (1985) — Option Replication with Transactions Costs
- **Библиография:** Hayne E. Leland (1985).
  *Option Pricing and Replication with Transactions Costs*.
  The Journal of Finance, 40(5), 1283–1301.
  [DOI:10.1111/j.1540-6261.1985.tb02383.x](https://doi.org/10.1111/j.1540-6261.1985.tb02383.x).
- **Задача и метод:** дискретная репликация европейского опциона с пропорциональными
  транзакционными издержками через поправку волатильности, зависящую от комиссии и шага
  пересмотра `dt`.
- **Результат:** модифицированная волатильность компенсирует ожидаемые издержки
  ребалансировки в классической price-taking постановке.
- **Применение в проекте:** классический cost-aware baseline `leland` (#10), позволяющий
  отделить эффект простого учёта комиссий от преимущества нейросети.
- **Проверка и ограничения:** проверены библиография и abstract издателя; точная
  конвенция односторонней комиссии сверена по полному тексту [B8].

### [B8] Nguyen, Pergamenshchikov (2015) — One-Way Commission Convention in Leland
- **Библиография:** Thai Huu Nguyen, Serguei Pergamenshchikov (2015).
  *Approximate hedging problem with transaction costs in stochastic volatility markets*.
  [arXiv:1505.02546v1](https://arxiv.org/abs/1505.02546v1)
  ([PDF](https://arxiv.org/pdf/1505.02546)).
- **Задача и метод:** явная запись пропорциональной односторонней комиссии с оборота и
  классической поправки Leland (§2.1, ур. (5)–(7), Remark 1) для короткого call.
- **Результат:** уточнение множителя для односторонней ставки `c`:
  `sigma_L^2 = sigma^2 + c * sigma * sqrt(8 / (pi * dt))` (без потери фактора 2 при
  переходе от round-trip конвенции).
- **Применение в проекте:** сверка коэффициента и единиц в реализации `leland_volatility`
  (#10).
- **Проверка и ограничения:** прочитан полный текст §2.1. Основной алгоритм статьи для
  стохастической волатильности не заменяет наш классический benchmark.

### [B9] Whalley, Wilmott (1997) — Asymptotic Optimal Hedging with Transaction Costs
- **Библиография:** A. E. Whalley, Paul Wilmott (1997).
  *An Asymptotic Analysis of an Optimal Hedging Model for Option Pricing with Transaction Costs*.
  Mathematical Finance, 7(3), 307–324.
  [DOI:10.1111/1467-9965.00034](https://doi.org/10.1111/1467-9965.00034).
- **Задача и метод:** асимптотический анализ оптимального хеджирования с малыми
  пропорциональными издержками и функцией полезности.
- **Результат:** оптимальная стратегия образует область бездействия вокруг классической
  дельты, ширина которой зависит от издержек, гаммы и неприятия риска.
- **Применение в проекте:** классический теоретический контекст для стратегии `band` (#10).
- **Проверка и ограничения:** библиографическая опора; асимптотическая формула ширины
  не реализуется — в проекте ширина выбирается на validation из фиксированной сетки.

### [B10] Cont (2001) — Stylized Facts of Asset Returns
- **Библиография:** Rama Cont (2001).
  *Empirical properties of asset returns: stylized facts and statistical issues*.
  Quantitative Finance, 1(2), 223–236.
  [DOI:10.1080/713665670](https://doi.org/10.1080/713665670).
- **Задача и метод:** систематизация эмпирических свойств доходностей финансовых активов
  (тяжёлые хвосты, отсутствие линейной автокорреляции `r`, кластеризация волатильности
  в `|r|`) и связанных статистических трудностей.
- **Результат:** набор воспроизводимых стилизованных фактов и предупреждение о влиянии
  тяжёлых хвостов на конечные выборки.
- **Применение в проекте:** выбор целевых статистик калибровки (#4, #11) и обоснование
  проверки распределений парных разностей и устойчивости к выбросам в #13.
- **Проверка и ограничения:** проверены библиография и abstract издателя; одновременное
  точное воспроизведение всех фактов на одном синтетическом ряду не гарантируется.

### [B11] Ding, Granger, Engle (1993) — Long Memory of Absolute Returns (вклад Льва, PR #35)
- **Библиография:** Zhuanxin Ding, Clive W. J. Granger, Robert F. Engle (1993).
  *A long memory property of stock market returns and a new model*.
  Journal of Empirical Finance, 1(1), 83–106.
  [DOI:10.1016/0927-5398(93)90006-D](https://doi.org/10.1016/0927-5398(93)90006-D).
- **Задача и метод:** измерение автокорреляции дневных лог-доходностей S&P 500 (1928–1991)
  и степенных преобразований `|r|^d`, проверка условно гетероскедастических моделей.
- **Результат:** модуль доходностей существенно сильнее автокоррелирован, чем сами
  доходности, с наибольшей устойчивостью около `d = 1`.
- **Применение в проекте:** основание измерять ACF доходности и модуля доходности одинаково на данных
  FRED S&P 500 и симуляциях ABM (#4, #11).
- **Проверка и ограничения:** проверено Львом (`PR #35`, текст статьи и издатель).
  Короткие лаги служат диагностикой кластеризации, а не формальным тестом долгой памяти.

### [B12] Lux, Marchesi (1999) — Multi-Agent Market Dynamics (вклад Льва, PR #35)
- **Библиография:** Thomas Lux, Michele Marchesi (1999).
  *Scaling and criticality in a stochastic multi-agent model of a financial market*.
  Nature, 397, 498–500.
  [DOI:10.1038/17290](https://doi.org/10.1038/17290).
- **Задача и метод:** стохастическая агентная модель с фундаменталистами и шумовыми
  трейдерами, в которой рыночная цена реагирует на совокупный избыточный спрос.
- **Результат:** взаимодействие агентов порождает толстые хвосты и кластеризацию модуля
  доходностей даже при фундаментальных новостях без этих свойств.
- **Применение в проекте:** теоретическая опора разделов «Модель» и «Ограничения» (#11,
  #20) для сопоставления ACF аукционных и фундаментальных доходностей.
- **Проверка и ограничения:** проверено Львом (`PR #35`, текст статьи и издатель).
  В нашем ABM когорты фиксированы и используется пакетный аукцион; параметры и знак
  эффекта DL–BS устанавливаются только экспериментом.

### [B13] Holm (1979) — Sequentially Rejective Multiple Test Procedure
- **Библиография:** Sture Holm (1979).
  *A Simple Sequentially Rejective Multiple Test Procedure*.
  Scandinavian Journal of Statistics, 6(2), 65–70.
  [JSTOR 4615733](https://www.jstor.org/stable/4615733)
  ([полный скан](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf)).
- **Задача и метод:** пошаговая процедура корректировки p-values, контролирующая
  familywise error rate (FWER) без предположения независимости тестовых статистик.
- **Результат:** строгий контроль FWER на уровне `alpha`, равномерно более мощный, чем
  классическая поправка Бонферрони.
- **Применение в проекте:** единственное подтверждающее семейство `H1/H2/H3` при
  `alpha = 0.05` (#1, #13, #19).
- **Проверка и ограничения:** проверены библиография и полный скан. Применение Holm к
  p-values не делает маргинальные 95% t-интервалы одновременными (для семейного
  покрытия отдельно считаются Bonferroni CI).

### [B14] Goeman, Solari (2010) — Sequential Rejection Principle
- **Библиография:** Jelle J. Goeman, Aldo Solari (2010).
  *The sequential rejection principle of familywise error control*.
  The Annals of Statistics, 38(6), 3782–3810.
  [DOI:10.1214/10-AOS829](https://doi.org/10.1214/10-AOS829),
  [arXiv:1211.3313v1](https://arxiv.org/abs/1211.3313v1).
- **Задача и метод:** общий принцип sequential rejection, объединяющий процедуры контроля
  FWER, включая метод Холма как частный случай.
- **Результат:** формализация условий корректности последовательного отклонения при
  произвольной зависимости между тестами.
- **Применение в проекте:** дополнительная методологическая ссылка для статистического
  раздела (#13, #20).
- **Проверка и ограничения:** проверены arXiv metadata и abstract; журнальный год (2010)
  отличается от даты размещения препринта (2012).

### [B15] Cao, Chen, Hull, Poulos (2021) — Deep Hedging of Derivatives Using Reinforcement Learning (вклад Тима, PR #44)
- **Библиография:** Jay Cao, Jacky Chen, John Hull, Zissis Poulos (2021).
  *Deep Hedging of Derivatives Using Reinforcement Learning*.
  Journal of Financial Data Science, 3(1), 10–27.
  [DOI:10.3905/jfds.2020.1.052](https://doi.org/10.3905/jfds.2020.1.052),
  [arXiv:2103.16409v1](https://arxiv.org/abs/2103.16409v1)
  ([полный текст PDF](https://arxiv.org/pdf/2103.16409v1),
  [Exhibit 3](https://arxiv.org/pdf/2103.16409v1#page=15),
  [схема решения](https://arxiv.org/pdf/2103.16409v1#page=16)).
- **Задача и метод:** хеджирование короткого европейского call с пропорциональной
  комиссией. Действие задаёт непрерывную целевую позицию, состояние включает предыдущую
  позицию в акции; deep deterministic policy gradient использует две Q-функции для
  первого и второго моментов суммарных издержек хеджирования, а критерий объединяет
  среднее и стандартное отклонение этих издержек (§§3–4, ф-ла (5)).
- **Результат:** при дневной ребалансировке месячного ATM call в модели GBM с
  комиссией 1% RL улучшил критерий «среднее + 1,5 × стандартное отклонение» на 16,6%
  против delta hedge: средние издержки снизились со 108% до 74% цены опциона, при этом
  стандартное отклонение выросло с 38% до 42% цены опциона; целевая позиция могла
  оставаться ближе к текущей позиции, чем предписывает delta hedge (§4, Exhibits 3 и 5).
- **Применение в проекте:** независимая проверка знаков денежных потоков покупки,
  продажи, комиссии и выплаты short call (§3.2) для replay (#9); контроль того, что
  изменение фактической позиции при тех же рыночных признаках меняет объём сделки и
  комиссию, включая частичное исполнение (#12); раздельное отслеживание издержек и
  риска хеджа при validation (#16), так как они могут двигаться в разные стороны.
- **Проверка и ограничения:** проверено Тимом (`PR #44`, §§3–4, Exhibits 3 и 5 полного
  текста), перекрёстно проверено Федей и Даней на `311e6af`. Ценовая траектория
  экзогенна, общего аукциона нет; результат мотивирует проверку механизма `H2`, но не
  доказывает эффекты для `H1` и не позволяет оценить наклон `H3` (в Exhibit 3 один
  уровень комиссии).

### [B16] Horvath, Teichmann, Žurič (2021) — Deep Hedging under Rough Volatility (вклад Тима, PR #44)
- **Библиография:** Blanka Horvath, Josef Teichmann, Žan Žurič (2021).
  *Deep Hedging under Rough Volatility*.
  Risks, 9(7), 138.
  [DOI:10.3390/risks9070138](https://doi.org/10.3390/risks9070138),
  [arXiv:2102.01962](https://arxiv.org/abs/2102.01962).
- **Задача и метод:** проверка того, помогает ли скрытое рекуррентное состояние
  учитывать историю при хеджировании ATM call в модели rough Bergomi из акции и
  инструмента на форвардную дисперсию при квадратичной функции потерь (§§3.2–3.5,
  рис. 3).
- **Результат:** при параметре Хёрста `H = 0,10` после 75 эпох квадратичная ошибка
  составила `1,16` у исходной полурекуррентной архитектуры и `0,83` у полностью
  рекуррентной (§4.1, табл. 3).
- **Применение в проекте:** расчёт оценки волатильности в replay (#9) только по
  доступной на момент заявки истории; фиксация набора входов и правила расчёта
  волатильности в конфигурации MLP (#12), где состояние хеджа описано фактической
  позицией, а история цены — согласованными признаками; диагностика хвостовых потерь и
  разрыва replay vs интерактивный рынок (#16) на сценариях с кластеризацией
  волатильности.
- **Проверка и ограничения:** проверено Тимом (`PR #44`, §§3.2–3.5 и §4.1, табл. 3
  полного текста), перекрёстно проверено Федей и Даней на `311e6af`. В сравнении
  авторов иной набор инструментов, другая функция потерь и заданная модель цены;
  результат ограничивает интерпретацию `H1`–`H3` обученной и замороженной политикой с
  фиксированной архитектурой и набором признаков.

### [B17] Budish, Cramton, Shim (2015) — Frequent Batch Auctions

*The High-Frequency Trading Arms Race: Frequent Batch Auctions as a Market Design Response*. [DOI 10.1093/qje/qjv027](https://doi.org/10.1093/qje/qjv027).
The authors compare continuous trading with frequent uniform-price auctions. Orders in the same batch compete on price, reducing the advantage of reacting first.
The simulator uses a common clearing price. Its daily interval and expiry of unfilled orders differ from the paper's design.
[Source card with paper sections and clearing rules](market-design/batch-auctions.md)

### [B18] Chiarella, Iori, Perelló (2009) — Heterogeneous Trading Rules

*The impact of heterogeneous trading rules on the limit order book and order flows*. [DOI 10.1016/j.jedc.2008.08.001](https://doi.org/10.1016/j.jedc.2008.08.001).
With the fundamental component fixed, stronger trend signals produced heavier return tails in the authors' simulated market.
Their results motivate checking volatility clustering from background traders. The simulator assigns separate cohorts to signals that the paper combines within each trader.
[Source card with equations, figures and cohort rules](market-design/background-traders.md)

## 3. Учёт внешнего и AI-assisted кода и материалов

Согласно требованиям задания и `CONTRIBUTING.md`, все заимствованные алгоритмы и
AI-assisted фрагменты отмечаются непосредственно в месте использования (в заголовках
модулей, комментариях к функциям и концевых заметках документов) с указанием
первоисточника и выполненных проверок.
- **Каркас репозитория:** `pyproject.toml`, `src/finmath/__init__.py` — отмечено
  использование ChatGPT с ручной проверкой сборки и CI.
- **Python-модули (`src/finmath/`):**
  - `data/sp500.py`, `calibration/objective.py`, `experiments/registry.py`,
    `experiments/market_fixture.py`, `kaggle_package.py`, `training_input.py`,
    `validation_selection.py`, `hedge_diagnostics.py` — содержат явные заголовки об
    использовании AI-ассистентов со ссылкой на источники данных и контракты (`FRED SP500`,
    Ding–Granger–Engle DOI, протокол #1, `#29`, `docs/data-and-kaggle.md`, §7.2) и
    вехами проверки.
  - `statistics/distributions.py` (#13) — цепная дробь для регуляризованной неполной
    бета-функции указана с первоисточником DLMF 8.17.22 / Press et al.
    (*Numerical Recipes*, §6.4, modified Lentz's method) и сверена с замкнутыми
    формулами `df = 1, 2` и табличными квантилями.
- **Rust-модули (`crates/market-sim/`):**
  - `src/domain/market.rs`, `src/domain/market/auction.rs`,
    `src/domain/accounting/ledger/issued_ids.rs`, `src/infrastructure/neural_policy.rs`,
    `benches/market_steps.rs` — AI-assisted фрагменты отмечены на уровне модулей и
    функций с привязкой к соответствующим unit/permutation/regression-тестам и сверке
    балансов и исполнений.
- **Документация и черновики отчёта:**
  - `docs/protocol.md`, `docs/research/dl-literature.md`, `docs/report/*`
    (`models-and-statistics.md`, `deep-hedging.md`) — содержат явное раскрытие
    использования AI-ассистентов и перечень ручных сверок формул, единиц и ссылок.
  - Daniil used OpenAI Codex to draft both market-design cards. Each card records the paper sections and simulator rules checked during preparation.
    [Batch auctions](market-design/batch-auctions.md) · [Background traders](market-design/background-traders.md)

## 4. Чеклист перекрёстной проверки до закрытия #3

- [x] The bibliography meets the source minimum. It contains 18 works and 17 cards with DOI or arXiv links, including 16 for the cited edition.
- [x] По каждому источнику записаны задача, метод, результат, применение и границы переноса.
- [x] Направления `H1/H2/H3` опираются на ссылки до начала исследовательских запусков.
- [x] Перекрёстная проверка источников Тим (`@incRED1bl`) ↔ Федя (`@Perf0rator4`): PR #42 одобрен `@incRED1bl` (`443b7a7`), PR #44 одобрен `@Perf0rator4` и `@bani2016up` (`311e6af`).
- [x] Проверка источников Льва (`@Levonidor`, `[B11]`, `[B12]`) Даней (`@bani2016up`): PR #35 одобрен `@bani2016up` (`46a960e`).
- [ ] Lev (`@Levonidor`) to review Daniil's [B17] and [B18]. His independent review is pending on [PR #66](https://github.com/incRED1bl/Deep-Hedging/pull/66).
- [ ] Verify inline citations for all 18 sources in the assembled report. Add [B15]–[B18] and check that [B1]–[B14] carry over from the drafts. [Issue #20](https://github.com/incRED1bl/Deep-Hedging/issues/20)
