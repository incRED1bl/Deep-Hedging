use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::application::market_day::{
    HedgeOrderRecord, OBSERVED_VOLATILITY_MODEL, PositionAggregate,
};
use crate::application::simulation::{DayRecord, JournalSink, RunMetadata};
use crate::domain::accounting::ledger::{Posting, PostingKind};
use crate::domain::accounting::{OptionContract, PremiumPerShare};
use crate::domain::classical::ClassicalMethod;
use crate::domain::hedging::PolicyProvenance;
use crate::domain::units::{AgentId, ContractId, Money};

// AI assistance: OpenAI Codex. The simulation tests compare exact bytes across a failed rollover.
const CHUNK_DAYS: u64 = 128;

#[derive(Default)]
struct Chunks {
    next_step: u64,
    file: Option<File>,
    committed_len: u64,
    repair_suffix: bool,
}

impl Chunks {
    fn append(&mut self, directory: &Path, step: u64, record: &[u8]) -> io::Result<()> {
        if step != self.next_step {
            return Err(io::Error::other(
                "chunked journal requires consecutive steps from zero",
            ));
        }
        if self.file.is_none() {
            self.file = Some(File::create_new(
                directory.join(format!("{step:010}.jsonl")),
            )?);
            self.committed_len = 0;
        }
        let file = self.file.as_mut().expect("chunk file was opened");
        // A short write may leave an uncommitted suffix. Retry from the last
        // complete newline; readers never accept an unterminated record.
        if self.repair_suffix {
            file.set_len(self.committed_len)?;
            file.seek(SeekFrom::Start(self.committed_len))?;
            self.repair_suffix = false;
        }
        if let Err(error) = file.write_all(record) {
            self.repair_suffix = true;
            return Err(error);
        }
        self.committed_len += record.len() as u64;
        self.next_step += 1;
        if self.next_step.is_multiple_of(CHUNK_DAYS) {
            self.file = None;
        }
        Ok(())
    }
}

/// Publish completed days in a fresh directory as individual files or JSON Lines chunks.
pub struct JsonDirectoryJournal {
    directory: PathBuf,
    record_hedge_orders: bool,
    chunks: Option<Chunks>,
}

impl JsonDirectoryJournal {
    pub fn new(directory: impl AsRef<Path>) -> io::Result<Self> {
        let directory = directory.as_ref().to_path_buf();
        fs::create_dir(&directory)?;
        Ok(Self {
            directory,
            record_hedge_orders: false,
            chunks: None,
        })
    }

    /// Append the exact daily records to files of up to 128 consecutive steps.
    pub fn chunked(directory: impl AsRef<Path>) -> io::Result<Self> {
        let mut journal = Self::new(directory)?;
        journal.chunks = Some(Chunks::default());
        Ok(journal)
    }

    /// Include each hedger's requested, submitted and filled lots on trading days.
    pub fn with_hedge_orders(mut self) -> Self {
        self.record_hedge_orders = true;
        self
    }

    fn write_record(
        &mut self,
        day: &DayRecord,
        policy: Option<PolicyProvenance<'_>>,
        hedge_orders: Option<&[HedgeOrderRecord]>,
    ) -> io::Result<()> {
        let step = day.market.state.step.get();
        let mut record = day_json(day, policy);
        if let Some(hedge_orders) = hedge_orders {
            record["hedge_orders"] =
                Value::Array(hedge_orders.iter().map(hedge_order_json).collect());
        }
        let mut bytes = serde_json::to_vec(&record).map_err(io::Error::other)?;
        bytes.push(b'\n');
        if let Some(chunks) = &mut self.chunks {
            return chunks.append(&self.directory, step.into(), &bytes);
        }
        let committed = self.directory.join(format!("{step:010}.json"));
        let staged = committed.with_extension("staged");
        let mut file = File::create_new(&staged)?;
        let written = file.write_all(&bytes);
        drop(file);
        let publish = written.and_then(|()| fs::hard_link(&staged, committed));
        let _ = fs::remove_file(staged);
        publish
    }
}

impl JournalSink for JsonDirectoryJournal {
    fn publish_opening(&mut self, day: &DayRecord, policy: PolicyProvenance<'_>) -> io::Result<()> {
        self.write_record(day, Some(policy), None)
    }

    fn publish(&mut self, day: &DayRecord) -> io::Result<()> {
        self.write_record(day, None, None)
    }

    fn records_hedge_orders(&self) -> bool {
        self.record_hedge_orders
    }

    fn publish_with_hedge_orders(
        &mut self,
        day: &DayRecord,
        hedge_orders: &[HedgeOrderRecord],
    ) -> io::Result<()> {
        self.write_record(day, None, self.record_hedge_orders.then_some(hedge_orders))
    }
}

fn hedge_order_json(order: &HedgeOrderRecord) -> Value {
    let opening = order.opening_lots.get();
    let closing = order.closing_lots.get();
    let mut record = json!({
        "agent": order.agent.get(),
        "target_shares": order.target_shares.get(),
        "closing_lifetime_pnl": order.closing_lifetime_pnl.map(cash),
        "opening_lots": opening,
        "closing_lots": closing,
        "requested_lots": order.requested_lots.to_string(),
        "submitted_lots": order.submitted_lots.to_string(),
        "filled_lots": (i128::from(closing) - i128::from(opening)).to_string(),
        "limit_hit": order.requested_lots != order.submitted_lots,
    });
    if let Some(decision) = order.neural_decision {
        record["features"] = json!(decision.features);
        record["target_fraction"] = json!(decision.target_fraction);
    }
    record
}

fn day_json(day: &DayRecord, policy: Option<PolicyProvenance<'_>>) -> Value {
    let state = day.market.state;
    let positions = day.market.positions;
    let terminal = day.terminal.as_ref().map(|terminal| {
        json!({
            "live_call_marks": marks_json(&terminal.live_call_marks),
            "lifetime_hedger_pnl": pnl_json(&terminal.lifetime_hedger_pnl),
            "observed_hedger_pnl": pnl_json(&terminal.observed_hedger_pnl),
        })
    });
    let postings: Vec<_> = day.postings.iter().map(posting_json).collect();
    json!({
        "schema_version": 1,
        "step": state.step.get(),
        "included_in_metrics": day.included_in_metrics,
        "close_ticks": state.close.get(),
        "gross_return": state.gross_return.get(),
        "annualized_volatility": state.annualized_volatility.get(),
        "traded_lots": day.market.traded_lots,
        "positions": {
            "fundamentalists": aggregate(positions.fundamentalists),
            "trend_traders": aggregate(positions.trend_traders),
            "noise_traders": aggregate(positions.noise_traders),
            "hedgers": aggregate(positions.hedgers),
        },
        "postings": postings,
        "metadata": day.metadata.map(|metadata| metadata_json(metadata, policy)),
        "burn_in_marks": day.burn_in_marks.as_ref().map(marks_json),
        "terminal": terminal,
    })
}

fn marks_json(marks: &BTreeMap<ContractId, PremiumPerShare>) -> Vec<Value> {
    marks
        .iter()
        .map(|(id, mark)| json!({"contract": id.get(), "per_share": cash(mark.get())}))
        .collect()
}

fn pnl_json(values: &[(AgentId, Money)]) -> Vec<Value> {
    values
        .iter()
        .map(|(agent, pnl)| json!({"agent": agent.get(), "pnl": cash(*pnl)}))
        .collect()
}

fn policy_json(policy: PolicyProvenance<'_>) -> Value {
    match policy {
        PolicyProvenance::Classical {
            method,
            annual_funding_rate,
            days_per_year,
        } => {
            let mut details = match method {
                ClassicalMethod::BlackScholes => json!({"method": "bs"}),
                ClassicalMethod::Leland => json!({"method": "leland"}),
                ClassicalMethod::Band { width } => {
                    json!({"method": "band", "half_width": width.get()})
                }
            };
            details["annual_funding_rate"] = json!(annual_funding_rate.get());
            details["trading_days_per_year"] = json!(days_per_year.get());
            details
        }
        PolicyProvenance::Neural {
            checkpoint_json,
            days_per_year,
        } => json!({
            "method": "neural",
            "checkpoint_json": checkpoint_json,
            "trading_days_per_year": days_per_year.get(),
        }),
        PolicyProvenance::Custom => json!({"method": "custom"}),
    }
}

fn metadata_json(metadata: RunMetadata, policy: Option<PolicyProvenance<'_>>) -> Value {
    let scenario = metadata.scenario;
    let instrument = scenario.instrument;
    json!({
        "seed": scenario.seed,
        "policy": policy.map(policy_json),
        "observed_volatility_model": OBSERVED_VOLATILITY_MODEL,
        "burn_in_days": scenario.burn_in.get(),
        "observed_days": scenario.observed_days.get(),
        "one_way_commission": scenario.commission.get(),
        "annual_funding_rate": scenario.funding_rate.get(),
        "call": {
            "size_shares": scenario.call.size.get(),
            "maturity_days": scenario.call.maturity.get(),
        },
        "population": {
            "fundamentalists": scenario.population.fundamentalists,
            "trend_traders": scenario.population.trend_traders,
            "noise_traders": scenario.population.noise_traders,
            "hedgers": scenario.population.hedgers,
        },
        "shock_scales": {
            "public_fundamental": scenario.shock_scales.public_fundamental,
            "fundamentalist_private": scenario.shock_scales.fundamentalist_private,
            "trend_private": scenario.shock_scales.trend_private,
            "noise_private": scenario.shock_scales.noise_private,
        },
        "limits": {
            "max_order_lots": scenario.limits.max_order_lots().get(),
            "max_abs_position_lots": scenario.limits.max_abs_position_lots().get(),
        },
        "trading_days_per_year": scenario.trading_days_per_year.get(),
        "cash_decimal_places": scenario.cash_decimal_places.get(),
        "tick_value_per_share": cash(instrument.tick_value_per_share.get()),
        "lot_size_micros": instrument.lot_size.get(),
        "fee_account": metadata.fee_account.get(),
        "funding_account": metadata.funding_account.get(),
        "call_buyer": metadata.call_buyer.get(),
    })
}

fn aggregate(cohort: PositionAggregate) -> Value {
    json!({"net_lots": cohort.net_lots.to_string(), "gross_lots": cohort.gross_lots.to_string()})
}

fn posting_json(posting: &Posting) -> Value {
    match posting.kind {
        PostingKind::Opening { agent, portfolio } => json!({
            "type": "opening",
            "agent": agent.get(),
            "net_lots": portfolio.net_lots.get(),
            "cash": cash(portfolio.cash),
        }),
        PostingKind::Fill {
            fill,
            notional,
            fee_per_side,
            fee_account,
        } => json!({
            "type": "fill",
            "buyer": fill.buyer().get(),
            "seller": fill.seller().get(),
            "lots": fill.lots().get(),
            "price_ticks": fill.price().get(),
            "notional": cash(notional),
            "fee_per_side": cash(fee_per_side),
            "fee_account": fee_account.get(),
        }),
        PostingKind::Funding {
            agent,
            funding_account,
            interest,
        } => json!({
            "type": "funding",
            "agent": agent.get(),
            "funding_account": funding_account.get(),
            "interest": cash(interest),
        }),
        PostingKind::OptionIssue { contract, premium } => json!({
            "type": "call_issue",
            "contract": call(contract),
            "premium": cash(premium),
        }),
        PostingKind::OptionSettlement {
            contract,
            close,
            payoff,
        } => json!({
            "type": "call_settlement",
            "contract": call(contract),
            "close_ticks": close.get(),
            "payoff": cash(payoff),
        }),
    }
}

fn call(contract: OptionContract) -> Value {
    json!({
        "id": contract.id().get(),
        "buyer": contract.buyer().get(),
        "seller": contract.seller().get(),
        "size_shares": contract.size().get(),
        "strike_ticks": contract.strike().get(),
        "premium_per_share": cash(contract.premium_per_share().get()),
        "issued_at": contract.issued_at().get(),
        "expires_at": contract.expires_at().get(),
    })
}

fn cash(money: Money) -> Value {
    let currency = money.currency().get();
    let code =
        std::str::from_utf8(&currency).expect("currency identifiers contain uppercase ASCII");
    json!({"currency": code, "units": money.amount().get()})
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn retry_replaces_a_torn_suffix_without_repeating_the_previous_step() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory =
            std::env::temp_dir().join(format!("market-append-{}-{nonce}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        let mut chunks = Chunks::default();
        chunks.append(&directory, 0, b"{\"step\":0}\n").unwrap();
        let path = directory.join("0000000000.jsonl");
        assert!(chunks.append(&directory, 0, b"{\"step\":0}\n").is_err());
        assert_eq!(fs::read(&path).unwrap(), b"{\"step\":0}\n");

        // Leave bytes from an interrupted day, then make the actual write fail
        // through a read-only handle. The retry has to truncate and seek.
        let mut writer = chunks.file.take().unwrap();
        writer.write_all(b"{\"uncommitted_payload\":").unwrap();
        chunks.file = Some(File::open(&path).unwrap());
        assert!(chunks.append(&directory, 1, b"{\"step\":1}\n").is_err());
        assert_eq!(
            fs::read(&path).unwrap(),
            b"{\"step\":0}\n{\"uncommitted_payload\":"
        );
        chunks.file = Some(writer);
        // Continue through the next rollover to check that retry kept the step count.
        let mut expected = b"{\"step\":0}\n".to_vec();
        for step in 1..=CHUNK_DAYS {
            let record = format!("{{\"step\":{step}}}\n");
            chunks.append(&directory, step, record.as_bytes()).unwrap();
            if step < CHUNK_DAYS {
                expected.extend_from_slice(record.as_bytes());
            } else {
                let next_chunk = directory.join(format!("{step:010}.jsonl"));
                assert_eq!(fs::read(next_chunk).unwrap(), record.as_bytes());
            }
        }
        assert_eq!(fs::read(&path).unwrap(), expected);
        drop(chunks);
        fs::remove_dir_all(directory).unwrap();
    }
}
