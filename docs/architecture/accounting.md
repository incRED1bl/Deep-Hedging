# Portfolio and option accounting

The ledger owns each agent's signed net lots and cash in the instrument's quote currency. The fee and funding accounts have distinct agent IDs, zero opening lots, and cash transfers only. The call buyer and seller are market participants. A seller manages one active call at a time. The same buyer can hold several calls.

## Trading day

| Operation | Cash and position changes |
| --- | --- |
| Book actual fills | The buyer pays the seller the traded notional and receives the matched lots. Both sides pay the same one-way fee to the fee account. |
| Accrue funding | Each participant receives signed interest from the funding account. A negative amount transfers cash to the funding account. |
| Settle expiring calls | The seller pays the buyer `max(close - strike, 0) × contract size`, using the instrument's tick value per share. The call closes after one settlement, including when the payoff is zero. |
| Issue scheduled calls | The buyer pays the seller the premium per share times the contract size. The new call takes the current close as its strike. The portfolio carries its prior cash and lots into the new contract. |

The caller captures opening cash before fills. Interest is simple annual rate divided by trading days per year, applied to those opening balances. An annual rate of 0.252 with 252 trading days yields a daily rate of 0.001. Premiums and payoffs booked at that day's close first affect the next day's opening cash. Fees and interest each round to the nearest cash unit with ties away from zero. Fill notional rounds once before the fee is applied. The quote account can carry a debit balance. Cash and lot constraints on orders belong to order admission.

Retrying an already funded step leaves balances and the journal unchanged while that step is current. When at least one participant earns zero interest after rounding, the ledger records one such participant at the end of the batch. If every participant earns nonzero interest, the full set of participant postings identifies completion. A ledger with only reserve accounts has no funding movements.

Rotation issues each ordered buyer and seller pair at its phase, calculated as the pair index modulo the configured tenor. The default tenor is 20 trading days, so 40 hedgers receive two initial calls per close across steps 0 through 19. Step 20 settles the phase-zero contracts, then issues their replacements. Every new call has a unique ID. A posting at a later step requires settlement of all earlier expiries. Fills and funding on the expiry step can precede settlement. The application settles expiries at the last close and skips new issuance there.

## Journal and terminal value

Record the instrument, reserve account IDs, opening close, terminal close and terminal per-share marks with the journal. The ledger's opening postings provide the portfolio baseline. The fill, fee, funding, premium and settlement postings contain the booked cash amounts and counterparties. Replay reconstructs portfolios and active contracts using those postings.

Replay rejects a second funding posting for the same participant and market step, even when other operations appear between the two postings. To resume from a journal prefix ending during funding, retry the current step with its original opening balances, rate and day count. Until that retry succeeds, a new posting at a later step returns `UnreconciledFunding`. The ledger compares existing payments with those inputs and posts any missing interest exactly once. A complete legacy batch may omit zero-interest participants and look identical to a truncated batch. Retrying with the original terms preserves its postings. Replay also accepts older sparse batches followed by persisted postings from later steps. Older all-zero days without any posting have no recoverable completion marker.

A run's total P&L is the change in marked equity. Marked equity is cash plus signed stock value at the close plus the signed value of each active call. The opening baseline uses the initial cash and stock before the first call issuance. Calls that expire on the final close settle at that close and appear in cash. Calls with later expiries remain live. Supply one quote-currency per-share market or model mark for each live call. Value each call at that mark times its contract size, positive for the buyer and negative for the seller. Report completed-contract hedging errors using settlements through the final close. P&L uses signed 128-bit intermediate marks and converts the net result to the cash unit. Extreme inputs that exceed signed 128-bit arithmetic before lot scaling or during accumulation return an overflow error.

All cash and lots reconcile across the participant and reserve accounts. Market price changes affect marked equity. The cash journal records amounts actually transferred. A failed transaction discards its tentative postings and restores the previous balances and active contracts.

## Hand-calculated verification

The auction fixture starts a hedger with `$200` and two shares worth `$100` each. The hedger sells a call on two shares with a `$100` strike and a `$2.50` premium per share. A three-share buy order fills one share at `$100`. The buyer pays `$100.10` in total, the seller receives `$99.90`, and the fee account receives `$0.20`. The fill leaves the hedger with three shares. Interest on the hedger's `$205` opening cash rounds to `$0.21`, leaving `$105.11` at the first close. The hedger earns another `$0.11` each day from day 2 through day 20. Cash before settlement on day 20 is `$107.20`.

| Ending close | Call payoff | Hedger cash | Hedger stock value | Hedger P&L |
| ---: | ---: | ---: | ---: | ---: |
| $110.00 | $20.00 | $87.20 | $330.00 | $17.20 |
| $100.00 | $0.00 | $107.20 | $300.00 | $7.20 |
| $90.00 | $0.00 | $107.20 | $270.00 | -$22.80 |

The Rust ledger integration test replays these 20-day cases from actual auction fills and cash postings. Python and Rust also check a shared two-day fixture with a partial fill, fees, funding, and expiry settlement. [Finance reference](../finance-reference.md)

The booked DL replay tests reconcile a partial buy followed by a sale, funding, and payoffs with independently specified fills at all five commission rates. Run the accounting checks from the repository root.

```sh
uv run --locked pytest tests/finance/test_accounting.py tests/training/test_replay.py
cargo test --locked -p market-sim --test accounting_fills --test finance_reference
```

The booked replay checks use fixed price paths and prescribed fill fractions. Interactive market validation checks order admission, auction-driven fills and prices, and position carry across contract rolls. [DL replay](../dl-replay.md)
