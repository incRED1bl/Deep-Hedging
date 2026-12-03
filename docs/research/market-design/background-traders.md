# Fundamental, trend and noise signals in an order-driven market

Carl Chiarella, Giulia Iori and Josep Perelló (2009). “The impact of
heterogeneous trading rules on the limit order book and order flows.”
*Journal of Economic Dynamics and Control* 33(3), 525–537.
[DOI](https://doi.org/10.1016/j.jedc.2008.08.001)

**Question and method.** Can traders' forecasting rules change the distribution
of returns? Each simulated trader combines a fundamental-price gap, past returns
and noise to forecast returns. The authors vary the weights of these signals and
compare the resulting prices in a limit order book. [Author manuscript, section II, equations (1)–(2)](https://arxiv.org/pdf/0711.3581)

**Finding.** With the fundamental component held fixed, stronger chartist signals
produced heavier return tails. Absolute returns also remained correlated over
more lags when the chartist component was present. These are simulation results.
[Author manuscript, section III.A, figures 3–5](https://arxiv.org/pdf/0711.3581)

**Use in this project.** Fundamentalists react to the fundamental-price gap,
trend traders to the latest market return, and noise traders to private shocks.
These orders interact with hedge orders at the daily auction. The paper motivates
checking how much volatility clustering the background traders can generate
before interpreting differences between hedge policies. Our fixed cohorts and
order caps differ from the paper's mixed forecasts and utility-based order
sizes. Their results therefore supply no calibration values for our cohorts.
[Market dynamics](../../architecture/market-dynamics.md) · [Rust signal rules](../../../crates/market-sim/src/domain/agents.rs)

Contribution for issue #3 by Daniil Parfenov (`@bani2016up`).
Drafted with OpenAI Codex. The linked equations, figures and signal rules were
checked during preparation. Independent review by Lev (`@Levonidor`) and Tim (`@incRED1bl`)
was completed in [PR #66](https://github.com/incRED1bl/Deep-Hedging/pull/66)
(2026-12-02, merged to `main` as `b0fb545`).
