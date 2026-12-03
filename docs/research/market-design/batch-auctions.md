# Uniform-price batch auctions

Eric Budish, Peter Cramton and John Shim (2015). “The High-Frequency Trading
Arms Race: Frequent Batch Auctions as a Market Design Response.” *The Quarterly
Journal of Economics* 130(4), 1547–1621. [DOI](https://doi.org/10.1093/qje/qjv027)

**Question and method.** How does an exchange reward a trader who reacts first
to a public price change? The authors compare continuous matching with a
uniform-price auction that collects orders over short intervals. They model
traders competing to execute against stale quotes. [Sections VI–VII](https://ericbudish.org/files/high_frequency_trading_arms_race.pdf#page=30)

**Finding.** Suppose several traders respond to the same news within one
batch. Their responses compete on price, and arriving first within that batch
gives no time priority. The authors show how this reduces the value of a small
speed advantage in their model. [Sections VII.A–B, pp. 1594–1601](https://ericbudish.org/files/high_frequency_trading_arms_race.pdf#page=48)

**Use in this project.** The daily auction collects limit orders from every
cohort. It selects a price that maximizes executable lots. All fills use that
price, so the order in which the simulator visits agents gives no trader an
earlier execution price. Unfilled lots expire each day here. The paper carries
outstanding orders across batches and studies subsecond trading. The project's
daily interval and equal-price allocation are separate modeling choices.
[Auction rules](../../architecture/batch-auction.md) · [Rust clearing implementation](../../../crates/market-sim/src/domain/market/auction.rs)

Contribution for issue #3 by Daniil Parfenov (`@bani2016up`).
Drafted with OpenAI Codex. The linked sections and clearing rules were checked
during preparation. Independent review by Lev (`@Levonidor`) and Tim (`@incRED1bl`)
was completed in [PR #66](https://github.com/incRED1bl/Deep-Hedging/pull/66)
(2026-12-02, merged to `main` as `b0fb545`).
