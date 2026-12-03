use std::cell::{Cell, RefCell};
use std::fs;
use std::io;
use std::time::{SystemTime, UNIX_EPOCH};

use market_sim::application::ports::{ShockAddress, ShockSource};
use market_sim::application::scenario::PopulationCounts;
use market_sim::application::simulation::{DayRecord, JournalSink, Simulation, SimulationError};
use market_sim::domain::accounting::Portfolio;
use market_sim::domain::accounting::ledger::{Ledger, Posting, PostingKind};
use market_sim::domain::classical::{BandWidth, ClassicalMethod, ClassicalPolicy};
use market_sim::domain::hedging::{HedgingPolicy, Observation, PolicyError, TargetPosition};
use market_sim::domain::market::{Fill, OrderLimits, TickValuePerShare};
use market_sim::domain::units::{
    AgentId, AnnualizedVolatility, CashUnits, DomainError, FundingRate, LotSize, Lots, MarketStep,
    Money, NetLots, OneWayCommissionRate, PriceTicks, Shares, TradingDays,
};
use market_sim::infrastructure::config::parse_scenario;
use market_sim::infrastructure::journal::JsonDirectoryJournal;
use market_sim::infrastructure::neural_policy::NeuralPolicy;
use market_sim::infrastructure::shocks::SeededShocks;

const SCENARIO: &str = include_str!("fixtures/integrated-scenario.json");
const MODEL: &str = include_str!("fixtures/prototype-model.json");

#[test]
fn shock_scales_bind_the_seeded_path_and_opening_journal() {
    use serde_json::{Value, json};

    let mut config: Value = serde_json::from_str(SCENARIO).unwrap();
    config["burn_in_days"] = json!(0);
    config["observed_days"] = json!(8);
    let run = |config: &Value| {
        let scenario = parse_scenario(&config.to_string()).unwrap();
        let policy = ClassicalPolicy::new(
            ClassicalMethod::BlackScholes,
            scenario.funding_rate,
            scenario.trading_days_per_year,
        )
        .unwrap();
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("market-shocks-{}-{nonce}", std::process::id()));
        let mut journal = JsonDirectoryJournal::new(&path).unwrap();
        Simulation::streaming(scenario, &policy, &SeededShocks, &mut journal)
            .unwrap()
            .run()
            .unwrap();
        let read = |step: u32| -> Value {
            serde_json::from_reader(fs::File::open(path.join(format!("{step:010}.json"))).unwrap())
                .unwrap()
        };
        let scales = read(0)["metadata"]["shock_scales"].clone();
        let path_values: Vec<_> = (1..=8)
            .map(|step| {
                let day = read(step);
                (
                    day["close_ticks"].as_u64().unwrap(),
                    day["traded_lots"].as_u64().unwrap(),
                )
            })
            .collect();
        fs::remove_dir_all(path).unwrap();
        (scales, path_values)
    };

    let default_scales = json!({
        "public_fundamental": 0.015, "fundamentalist_private": 0.008,
        "trend_private": 0.008, "noise_private": 0.012,
    });
    let legacy = run(&config);
    // The opening auction uses the fixture's initial volatility.
    assert_eq!(legacy.1[0], (9940, 1084));
    config["shock_scales"] = default_scales.clone();
    assert_eq!(run(&config), legacy);
    assert_eq!(legacy.0, default_scales);
    for field in default_scales.as_object().unwrap().keys() {
        config["shock_scales"] = default_scales.clone();
        config["shock_scales"][field] = json!(0.0);
        let candidate = run(&config);
        assert_eq!(candidate.0, config["shock_scales"]);
        assert_ne!(candidate.1, legacy.1, "{field}");
        assert_eq!(run(&config), candidate, "{field}");
    }
}

#[test]
fn fractional_lot_fills_book_and_replay_subcent_commissions() {
    let scenario = parse_scenario(SCENARIO).unwrap();
    let instrument = scenario.instrument;
    let tick = instrument.tick_value_per_share.get();
    let cash = |amount| Money::new(tick.currency(), CashUnits::new(amount));
    let portfolio = |lots, amount| Portfolio {
        net_lots: NetLots::new(lots),
        cash: cash(amount),
    };
    assert_eq!(scenario.cash_decimal_places.get(), 8);
    assert_eq!(tick, cash(1_000_000));
    assert_eq!(scenario.initial_close.get(), 10_000);

    let buyer = AgentId::new(0);
    let seller = AgentId::new(1);
    let fee_account = AgentId::new(2);
    let funding_account = AgentId::new(3);
    let buyer_cash = 1_000_000_000;
    let seller_cash = 100_000_000;
    let opening = [
        portfolio(0, buyer_cash),
        portfolio(2, seller_cash),
        portfolio(0, 0),
        portfolio(0, 0),
    ];
    let step = MarketStep::new(1);
    let price = PriceTicks::new(10_023).unwrap();
    let rates = [0.0, 0.0005, 0.001, 0.002, 0.004];

    // At $100.23 per share, one lot costs $1.0023 and two cost $2.0046.
    for (lots, notional, fees) in [
        (1, 100_230_000, [0, 50_115, 100_230, 200_460, 400_920]),
        (2, 200_460_000, [0, 100_230, 200_460, 400_920, 801_840]),
    ] {
        let fill = Fill::new(buyer, seller, Lots::new(lots as u64).unwrap(), price).unwrap();
        for (rate, fee) in rates.into_iter().zip(fees) {
            let mut ledger =
                Ledger::new(instrument, &opening, fee_account, funding_account).unwrap();
            ledger
                .book_fill(step, fill, OneWayCommissionRate::new(rate).unwrap())
                .unwrap();
            assert_eq!(
                &ledger.postings()[opening.len()..],
                &[Posting {
                    step,
                    kind: PostingKind::Fill {
                        fill,
                        notional: cash(notional),
                        fee_per_side: cash(fee),
                        fee_account,
                    },
                }],
                "{lots} lots at commission rate {rate}"
            );
            let expected = [
                portfolio(lots, buyer_cash - notional - fee),
                portfolio(2 - lots, seller_cash + notional - fee),
                portfolio(0, 2 * fee),
                portfolio(0, 0),
            ];
            assert_eq!(ledger.portfolios(), expected);
            ledger.check_conservation().unwrap();

            let replayed =
                Ledger::replay(instrument, fee_account, funding_account, ledger.postings())
                    .unwrap();
            assert_eq!(replayed.portfolios(), expected);
            assert_eq!(replayed.postings(), ledger.postings());
            replayed.check_conservation().unwrap();
        }
    }
}

#[derive(Default)]
struct CapturedJournal(Vec<DayRecord>);

impl JournalSink for CapturedJournal {
    fn publish(&mut self, day: &DayRecord) -> io::Result<()> {
        self.0.push(day.clone());
        Ok(())
    }
}

#[derive(Default)]
struct CapturedShocks(RefCell<Vec<(ShockAddress, u64)>>);

impl ShockSource for CapturedShocks {
    fn draw(&self, address: ShockAddress) -> u64 {
        let draw = SeededShocks.draw(address);
        self.0.borrow_mut().push((address, draw));
        draw
    }
}

struct AuditedPolicy<'a> {
    policy: &'a dyn HedgingPolicy,
    observations: RefCell<Vec<Vec<Observation>>>,
}

impl HedgingPolicy for AuditedPolicy<'_> {
    fn targets(
        &self,
        observations: &[Observation],
        targets: &mut [TargetPosition],
    ) -> Result<(), PolicyError> {
        self.observations.borrow_mut().push(observations.to_vec());
        self.policy.targets(observations, targets)
    }
}

#[test]
fn all_four_policies_share_opening_state_and_shocks_and_replay_actual_holdings() {
    let mut scenario = parse_scenario(SCENARIO).unwrap();
    scenario.burn_in = TradingDays::new(2);
    scenario.observed_days = TradingDays::new(23);
    scenario.funding_rate = FundingRate::new(0.03).unwrap();
    let classical = |method| {
        ClassicalPolicy::new(
            method,
            scenario.funding_rate,
            scenario.trading_days_per_year,
        )
        .unwrap()
    };
    let bs = classical(ClassicalMethod::BlackScholes);
    let leland = classical(ClassicalMethod::Leland);
    let band = classical(ClassicalMethod::Band {
        width: BandWidth::new(0.05).unwrap(),
    });
    let neural = NeuralPolicy::from_json(MODEL, scenario.trading_days_per_year).unwrap();
    let strategies: [&dyn HedgingPolicy; 5] = [&bs, &leland, &band, &neural, &neural];

    let mut journals = Vec::new();
    let mut common_shocks = None;
    for policy in strategies {
        let audit = AuditedPolicy {
            policy,
            observations: RefCell::new(Vec::new()),
        };
        let shocks = CapturedShocks::default();
        let mut journal = CapturedJournal::default();
        let mut simulation = Simulation::new(scenario, &audit, &shocks, &mut journal).unwrap();
        simulation.run().unwrap();
        assert_eq!(simulation.state().step.get(), 25);
        simulation.ledger().check_conservation().unwrap();

        let run_shocks = shocks.0.into_inner();
        if let Some(expected) = &common_shocks {
            assert_eq!(expected, &run_shocks);
        } else {
            common_shocks = Some(run_shocks);
        }
        assert_eq!(journal.0.len(), 26);
        assert_eq!(
            journal
                .0
                .iter()
                .filter(|day| day.included_in_metrics)
                .count(),
            23
        );
        assert_eq!(audit.observations.borrow().len(), 25);
        let mut postings = Vec::new();
        for (t, (day, observations)) in journal
            .0
            .iter()
            .zip(audit.observations.into_inner())
            .enumerate()
        {
            let expected_sigma = if t < 20 {
                scenario.initial_volatility.get()
            } else {
                let returns: Vec<_> = journal.0[t - 20..=t]
                    .windows(2)
                    .map(|pair| {
                        let previous = pair[0].market.state.close.get() as f64;
                        let current = pair[1].market.state.close.get() as f64;
                        (current / previous).ln()
                    })
                    .collect();
                let mean = returns.iter().sum::<f64>() / 20.0;
                let sum_of_squares: f64 = returns.iter().map(|r| (r - mean).powi(2)).sum();
                (252.0 * sum_of_squares / 19.0).sqrt()
            };
            assert!((day.market.state.annualized_volatility.get() - expected_sigma).abs() < 1e-12);
            postings.extend(&day.postings);
            let ledger = Ledger::replay(
                scenario.instrument,
                AgentId::new(200),
                AgentId::new(201),
                &postings,
            )
            .unwrap();
            assert_eq!(observations.len(), 40);
            for (index, observation) in observations.iter().enumerate() {
                let agent = AgentId::new(160 + index as u32);
                let held = ledger.portfolio(agent).unwrap().net_lots;
                assert_eq!(observation.as_of, day.market.state.step);
                assert_eq!(observation.shares_held, scenario.instrument.shares(held));
                assert_eq!(
                    observation.annualized_volatility,
                    day.market.state.annualized_volatility
                );
                assert_eq!(
                    observation.call.is_some(),
                    ledger.active_call(agent).is_some()
                );
                if let Some((call, contract)) = observation.call.zip(ledger.active_call(agent)) {
                    assert_eq!(
                        call.time_to_expiry.get(),
                        contract.expires_at().get() - observation.as_of.get()
                    );
                    assert_eq!(
                        call.moneyness.get(),
                        day.market.state.close.get() as f64 / contract.strike().get() as f64
                    );
                }
            }
            ledger.check_conservation().unwrap();
        }

        assert!(
            journal
                .0
                .iter()
                .skip(1)
                .any(|day| !day.market.fills.is_empty())
        );
        assert!(journal.0.iter().any(|day| {
            day.postings
                .iter()
                .any(|p| matches!(p.kind, PostingKind::Funding { .. }))
        }));
        assert!(journal.0.iter().any(|day| {
            day.postings
                .iter()
                .any(|p| matches!(p.kind, PostingKind::OptionSettlement { .. }))
        }));
        let last = journal.0.last().unwrap();
        assert_eq!(
            last.terminal.as_ref().unwrap().observed_hedger_pnl.len(),
            40
        );
        assert!(!last.terminal.as_ref().unwrap().live_call_marks.is_empty());
        assert!(
            last.postings
                .iter()
                .all(|posting| !matches!(posting.kind, PostingKind::OptionIssue { .. }))
        );
        journals.push(journal.0);
    }
    for journal in &journals[1..] {
        assert_eq!(journal.first(), journals[0].first());
    }
    assert_eq!(&journals[3], &journals[4]);
    assert_ne!(&journals[0], &journals[3]);
}

struct Retriable<'a> {
    policy: &'a dyn HedgingPolicy,
    fail: Cell<bool>,
}

impl HedgingPolicy for Retriable<'_> {
    fn targets(
        &self,
        observations: &[Observation],
        targets: &mut [TargetPosition],
    ) -> Result<(), PolicyError> {
        if self.fail.replace(false) {
            return Err(PolicyError::EvaluationFailed);
        }
        self.policy.targets(observations, targets)
    }
}

struct FailingJournal {
    fail_at_step: u32,
    days: Vec<DayRecord>,
}

impl JournalSink for FailingJournal {
    fn publish(&mut self, day: &DayRecord) -> io::Result<()> {
        if day.market.state.step.get() == self.fail_at_step {
            self.fail_at_step = u32::MAX;
            return Err(io::Error::other("injected write failure"));
        }
        self.days.push(day.clone());
        Ok(())
    }
}

#[test]
fn policy_and_journal_failures_leave_the_last_day_available_and_retryable() {
    let mut scenario = parse_scenario(SCENARIO).unwrap();
    scenario.burn_in = TradingDays::new(0);
    scenario.observed_days = TradingDays::new(2);
    let neural = NeuralPolicy::from_json(MODEL, scenario.trading_days_per_year).unwrap();
    let policy = Retriable {
        policy: &neural,
        fail: Cell::new(true),
    };
    let mut journal = FailingJournal {
        fail_at_step: 1,
        days: Vec::new(),
    };
    let mut simulation = Simulation::new(scenario, &policy, &SeededShocks, &mut journal).unwrap();
    let opening_postings = simulation.ledger().postings().to_vec();
    let error = simulation.advance().unwrap_err();
    assert!(matches!(error, SimulationError::Policy(_)));
    assert!(error.to_string().contains("hedging batch"));
    let error = simulation.advance().unwrap_err();
    assert!(matches!(error, SimulationError::Journal(_)));
    assert!(error.to_string().contains("injected write failure"));
    assert_eq!(simulation.state().step.get(), 0);
    assert_eq!(simulation.ledger().postings(), opening_postings);
    simulation.run().unwrap();
    assert!(!simulation.advance().unwrap());
    assert_eq!(
        journal
            .days
            .iter()
            .map(|d| d.market.state.step.get())
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
}

#[test]
fn streaming_keeps_the_last_published_day_across_a_failed_rotation_and_retry() {
    let mut scenario = parse_scenario(SCENARIO).unwrap();
    scenario.burn_in = TradingDays::new(2);
    scenario.observed_days = TradingDays::new(20);
    scenario.funding_rate = FundingRate::new(0.03).unwrap();
    let policy = NeuralPolicy::from_json(MODEL, scenario.trading_days_per_year).unwrap();
    let mut full = CapturedJournal::default();
    let mut reference = Simulation::new(scenario, &policy, &SeededShocks, &mut full).unwrap();
    reference.run().unwrap();
    let final_balances = reference.ledger().portfolios().to_vec();

    let mut sink = FailingJournal {
        fail_at_step: 20,
        days: Vec::new(),
    };
    let mut stream = Simulation::streaming(scenario, &policy, &SeededShocks, &mut sink).unwrap();
    assert_eq!(stream.ledger().postings(), full.0[0].postings);
    for (previous, next) in full.0.iter().zip(full.0.iter().skip(1)) {
        if next.market.state.step.get() == 20 {
            let previous_balances = stream.ledger().portfolios().to_vec();
            assert!(matches!(stream.advance(), Err(SimulationError::Journal(_))));
            assert_eq!(stream.state(), previous.market.state);
            assert_eq!(stream.ledger().postings(), previous.postings);
            assert_eq!(stream.ledger().portfolios(), previous_balances);
        }
        assert!(stream.advance().unwrap());
        assert_eq!(stream.ledger().postings(), next.postings);
    }
    assert!(!stream.advance().unwrap());
    assert_eq!(stream.ledger().portfolios(), final_balances);
    assert_eq!(sink.days, full.0);
}

#[test]
fn fresh_directory_journal_persists_ledger_postings_and_terminal_mark() {
    let mut legacy: serde_json::Value = serde_json::from_str(SCENARIO).unwrap();
    legacy
        .as_object_mut()
        .unwrap()
        .remove("observed_volatility_model");
    let mut scenario = parse_scenario(&legacy.to_string()).unwrap();
    scenario.burn_in = TradingDays::new(2);
    scenario.observed_days = TradingDays::new(18);
    scenario.funding_rate = FundingRate::new(0.04).unwrap();
    let policy = NeuralPolicy::from_json(MODEL, scenario.trading_days_per_year).unwrap();
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("market-sim-test-{}-{nonce}", std::process::id()));
    let mut disk = JsonDirectoryJournal::new(&path).unwrap();
    let mut memory = CapturedJournal::default();
    Simulation::new(scenario, &policy, &SeededShocks, &mut memory)
        .unwrap()
        .run()
        .unwrap();
    for day in &memory.0 {
        disk.publish(day).unwrap();
    }
    assert!(disk.publish(&memory.0[0]).is_err());
    assert_eq!(fs::read_dir(&path).unwrap().count(), 21);
    let opening: serde_json::Value =
        serde_json::from_reader(fs::File::open(path.join("0000000000.json")).unwrap()).unwrap();
    assert_eq!(
        opening["metadata"]["observed_volatility_model"],
        "rolling_sample_sd_log_returns_20_v1"
    );
    assert_eq!(opening["metadata"]["lot_size_micros"], 10_000);
    assert_eq!(opening["metadata"]["fee_account"], 200);
    assert_eq!(opening["metadata"]["funding_account"], 201);
    assert_eq!(opening["metadata"]["call_buyer"], 202);
    assert_eq!(
        opening["metadata"]["tick_value_per_share"]["currency"],
        "USD"
    );
    let cutoff: serde_json::Value =
        serde_json::from_reader(fs::File::open(path.join("0000000002.json")).unwrap()).unwrap();
    assert_eq!(cutoff["burn_in_marks"].as_array().unwrap().len(), 6);
    let record: serde_json::Value =
        serde_json::from_reader(fs::File::open(path.join("0000000020.json")).unwrap()).unwrap();
    assert_eq!(record["step"], 20);
    assert_eq!(record["included_in_metrics"], true);
    assert!(record.get("hedge_orders").is_none());
    assert_eq!(
        record["terminal"]["observed_hedger_pnl"]
            .as_array()
            .unwrap()
            .len(),
        40
    );
    assert!(
        record["postings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|posting| posting["type"] == "call_settlement")
    );
    let diagnostic_path = path.join("decisions");
    let mut diagnostic = JsonDirectoryJournal::new(&diagnostic_path)
        .unwrap()
        .with_hedge_orders();
    Simulation::streaming(scenario, &policy, &SeededShocks, &mut diagnostic)
        .unwrap()
        .advance()
        .unwrap();
    let auction: serde_json::Value =
        serde_json::from_slice(&fs::read(diagnostic_path.join("0000000001.json")).unwrap())
            .unwrap();
    let order = &auction["hedge_orders"][0];
    assert_eq!(order["features"].as_array().unwrap().len(), 6);
    let fraction = order["target_fraction"].as_f64().unwrap();
    assert_eq!(
        order["target_shares"].as_f64().unwrap(),
        fraction * f64::from(scenario.call.size.get())
    );
    assert!(auction["hedge_orders"][1].get("target_fraction").is_none());
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn chunked_journal_preserves_day_bytes_and_retries_a_failed_rollover() {
    let mut scenario = parse_scenario(SCENARIO).unwrap();
    scenario.burn_in = TradingDays::new(1);
    scenario.observed_days = TradingDays::new(128);
    let policy = ClassicalPolicy::new(
        ClassicalMethod::BlackScholes,
        scenario.funding_rate,
        scenario.trading_days_per_year,
    )
    .unwrap();
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("market-chunks-{}-{nonce}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let daily_path = root.join("daily");
    let mut daily = JsonDirectoryJournal::new(&daily_path)
        .unwrap()
        .with_hedge_orders();
    Simulation::streaming(scenario, &policy, &SeededShocks, &mut daily)
        .unwrap()
        .run()
        .unwrap();

    let chunk_path = root.join("chunks");
    let mut chunks = JsonDirectoryJournal::chunked(&chunk_path)
        .unwrap()
        .with_hedge_orders();
    let mut sim = Simulation::streaming(scenario, &policy, &SeededShocks, &mut chunks).unwrap();
    while sim.state().step.get() < 127 {
        sim.advance().unwrap();
    }
    let second = chunk_path.join("0000000128.jsonl");
    fs::write(&second, b"existing evidence").unwrap();
    assert!(matches!(sim.advance(), Err(SimulationError::Journal(_))));
    assert_eq!(sim.state().step.get(), 127);
    assert_eq!(fs::read(&second).unwrap(), b"existing evidence");
    fs::remove_file(second).unwrap();
    sim.run().unwrap();
    assert_eq!(fs::read_dir(&chunk_path).unwrap().count(), 2);
    for first in [0, 128] {
        let expected = (first..=(first + 127).min(129))
            .flat_map(|day| fs::read(daily_path.join(format!("{day:010}.json"))).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            fs::read(chunk_path.join(format!("{first:010}.jsonl"))).unwrap(),
            expected
        );
    }
    fs::remove_dir_all(root).unwrap();
}

struct FixedTargets<'a>(&'a [f64]);

impl HedgingPolicy for FixedTargets<'_> {
    fn targets(
        &self,
        _observations: &[Observation],
        targets: &mut [TargetPosition],
    ) -> Result<(), PolicyError> {
        assert_eq!(targets.len(), self.0.len());
        for (target, &shares) in targets.iter_mut().zip(self.0) {
            target.target_shares = Shares::new(shares).unwrap();
        }
        Ok(())
    }
}

#[test]
fn opt_in_journal_reconciles_hedge_orders_with_the_next_auction() {
    let mut scenario = parse_scenario(SCENARIO).unwrap();
    scenario.burn_in = TradingDays::new(1);
    scenario.observed_days = TradingDays::new(3);
    scenario.limits = OrderLimits::new(Lots::new(10).unwrap(), Lots::new(5).unwrap()).unwrap();
    scenario.population = PopulationCounts {
        fundamentalists: 0,
        trend_traders: 0,
        noise_traders: 0,
        hedgers: 2,
    };
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "market-hedge-orders-{}-{nonce}",
        std::process::id()
    ));
    let mut journal = JsonDirectoryJournal::new(&path)
        .unwrap()
        .with_hedge_orders();
    let policy = FixedTargets(&[0.06, -0.02]);
    let mut simulation =
        Simulation::streaming(scenario, &policy, &SeededShocks, &mut journal).unwrap();
    let blocked = path.join("0000000001.json");
    fs::write(&blocked, b"blocked").unwrap();
    assert!(matches!(
        simulation.advance(),
        Err(SimulationError::Journal(_))
    ));
    assert_eq!(simulation.state().step.get(), 0);
    assert_eq!(fs::read(&blocked).unwrap(), b"blocked");
    fs::remove_file(blocked).unwrap();
    simulation.run().unwrap();

    let read = |step: u32| -> serde_json::Value {
        serde_json::from_slice(&fs::read(path.join(format!("{step:010}.json"))).unwrap()).unwrap()
    };
    assert!(read(0).get("hedge_orders").is_none());
    let mut holdings = [0; 2];
    let mut saw_limit = false;
    let mut saw_fill = false;
    let mut saw_unfilled = false;
    for step in 1..=4 {
        let day = read(step);
        let rows = day["hedge_orders"].as_array().unwrap();
        assert_eq!(rows.len(), holdings.len());
        for (index, (row, held)) in rows.iter().zip(&mut holdings).enumerate() {
            let agent = index as u64;
            assert_eq!(row["agent"], agent);
            assert_eq!(row["opening_lots"], *held);
            let lots = |key| row[key].as_str().unwrap().parse::<i64>().unwrap();
            let requested = lots("requested_lots");
            let submitted = lots("submitted_lots");
            let filled = lots("filled_lots");
            if step == 1 {
                assert_eq!(
                    (requested, submitted, filled),
                    [(6, 5, 2), (-2, -2, -2)][index]
                );
            }
            assert_eq!(row["limit_hit"], requested != submitted);
            saw_limit |= requested != submitted;
            let net_fills: i64 = day["postings"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|posting| posting["type"] == "fill")
                .map(|fill| {
                    let lots = fill["lots"].as_i64().unwrap();
                    lots * (i64::from(fill["buyer"] == agent) - i64::from(fill["seller"] == agent))
                })
                .sum();
            assert_eq!(filled, net_fills);
            saw_fill |= filled != 0;
            saw_unfilled |= filled.abs() < submitted.abs();
            *held += filled;
            assert_eq!(row["closing_lots"], *held);
        }
    }
    assert!(saw_limit && saw_fill && saw_unfilled);
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn failed_auction_leaves_simulation_at_its_opening_record() {
    let mut scenario = parse_scenario(SCENARIO).unwrap();
    scenario.population = PopulationCounts {
        fundamentalists: 0,
        trend_traders: 0,
        noise_traders: 0,
        hedgers: 3,
    };
    let cap = Lots::new(i64::MAX as u64).unwrap();
    scenario.limits = OrderLimits::new(cap, cap).unwrap();
    let mut journal = CapturedJournal::default();
    let policy = FixedTargets(&[f64::MAX; 3]);
    let mut simulation = Simulation::new(scenario, &policy, &SeededShocks, &mut journal).unwrap();
    let opening = simulation.ledger().postings().to_vec();
    let error = simulation.advance().unwrap_err();
    assert!(matches!(
        error,
        SimulationError::Market(
            market_sim::application::market_day::MarketDayError::Auction(
                market_sim::domain::market::auction::AuctionError::QuantityOverflow
            )
        )
    ));
    assert_eq!(simulation.ledger().postings(), opening);
    assert_eq!(simulation.state().step.get(), 0);
    assert_eq!(journal.0.len(), 1);
}

#[test]
fn observed_pnl_is_rebased_to_marked_equity_after_burn_in() {
    let mut scenario = parse_scenario(SCENARIO).unwrap();
    scenario.funding_rate = FundingRate::new(0.03).unwrap();
    let policy = NeuralPolicy::from_json(MODEL, scenario.trading_days_per_year).unwrap();
    let run = |burn, observed| {
        let mut scenario = scenario;
        scenario.burn_in = TradingDays::new(burn);
        scenario.observed_days = TradingDays::new(observed);
        let mut journal = CapturedJournal::default();
        Simulation::new(scenario, &policy, &SeededShocks, &mut journal)
            .unwrap()
            .run()
            .unwrap();
        journal.0.pop().unwrap().terminal.unwrap()
    };
    let cutoff = run(0, 24);
    let full = run(0, 30);
    let observed = run(24, 6);
    let ten_cents = (scenario.cash_decimal_places.units_per_currency() / 10) as u64;
    assert!(
        cutoff
            .lifetime_hedger_pnl
            .iter()
            .any(|(_, pnl)| pnl.amount().get().unsigned_abs() > ten_cents)
    );
    assert_eq!(full.lifetime_hedger_pnl, observed.lifetime_hedger_pnl);
    for ((opening, at_close), window) in cutoff
        .lifetime_hedger_pnl
        .iter()
        .zip(full.lifetime_hedger_pnl)
        .zip(observed.observed_hedger_pnl)
    {
        assert_eq!(opening.0, window.0);
        assert_eq!(at_close.0, window.0);
        assert_eq!(at_close.1.checked_sub(opening.1).unwrap(), window.1);
    }
}

#[test]
fn large_negative_rates_produce_finite_call_marks() {
    let mut scenario = parse_scenario(SCENARIO).unwrap();
    scenario.observed_days = TradingDays::new(1);
    scenario.burn_in = TradingDays::new(0);
    scenario.call.maturity = TradingDays::new(1000);
    scenario.trading_days_per_year = TradingDays::new(1);
    scenario.funding_rate = FundingRate::new(-0.75).unwrap();
    let policy = ClassicalPolicy::new(
        ClassicalMethod::BlackScholes,
        scenario.funding_rate,
        scenario.trading_days_per_year,
    )
    .unwrap();
    let mut journal = CapturedJournal::default();
    Simulation::new(scenario, &policy, &SeededShocks, &mut journal)
        .unwrap()
        .run()
        .unwrap();
    let issued_premiums: Vec<_> = journal.0[0]
        .postings
        .iter()
        .filter_map(|p| match p.kind {
            PostingKind::OptionIssue { premium, .. } => Some(premium.amount().get()),
            _ => None,
        })
        .collect();
    assert_eq!(issued_premiums, [0]);
}

#[test]
fn invalid_scenario_and_overflow_report_the_failed_operation() {
    let scenario = parse_scenario(SCENARIO).unwrap();
    let neural = NeuralPolicy::from_json(MODEL, scenario.trading_days_per_year).unwrap();
    let mut journal = CapturedJournal::default();

    let mut no_days = scenario;
    no_days.observed_days = TradingDays::new(0);
    let Err(error) = Simulation::new(no_days, &neural, &SeededShocks, &mut journal) else {
        panic!("an empty simulation window should fail initialization");
    };
    assert!(matches!(error, SimulationError::Market(_)));
    assert!(error.to_string().starts_with("market day"));

    let mut expensive = scenario;
    let currency = scenario.instrument.tick_value_per_share.get().currency();
    expensive.instrument.tick_value_per_share =
        TickValuePerShare::new(Money::new(currency, CashUnits::new(i64::MAX))).unwrap();
    expensive.initial_close = PriceTicks::new(u64::MAX).unwrap();
    let Err(error) = Simulation::new(expensive, &neural, &SeededShocks, &mut journal) else {
        panic!("an unrepresentable premium should fail initialization");
    };
    assert!(matches!(error, SimulationError::Domain(_)));
    assert_eq!(error.to_string(), "arithmetic overflow");
    assert!(journal.0.is_empty());

    let mut funded = scenario;
    funded.cash_decimal_places =
        market_sim::application::scenario::CashDecimalPlaces::new(9).unwrap();
    funded.funding_rate = FundingRate::new(9.0e9).unwrap();
    let mut simulation = Simulation::new(funded, &neural, &SeededShocks, &mut journal).unwrap();
    let opening_postings = simulation.ledger().postings().to_vec();
    let error = simulation.advance().unwrap_err();
    assert!(matches!(error, SimulationError::Accounting(_)));
    assert_eq!(error.to_string(), "arithmetic overflow");
    assert_eq!(simulation.state().step.get(), 0);
    assert_eq!(simulation.ledger().postings(), opening_postings);
}

#[test]
fn a_market_with_no_hedgers_runs_without_quoting_issue_premiums() {
    let mut scenario = parse_scenario(SCENARIO).unwrap();
    scenario.population = PopulationCounts {
        fundamentalists: 0,
        trend_traders: 0,
        noise_traders: 1,
        hedgers: 0,
    };
    scenario.burn_in = TradingDays::new(0);
    scenario.observed_days = TradingDays::new(2);
    scenario.initial_close = PriceTicks::new(u64::MAX).unwrap();
    let currency = scenario.instrument.tick_value_per_share.get().currency();
    scenario.instrument.tick_value_per_share =
        TickValuePerShare::new(Money::new(currency, CashUnits::new(i64::MAX))).unwrap();
    let policy = NeuralPolicy::from_json(MODEL, scenario.trading_days_per_year).unwrap();
    let mut journal = CapturedJournal::default();

    Simulation::new(scenario, &policy, &SeededShocks, &mut journal)
        .unwrap()
        .run()
        .unwrap();

    assert_eq!(journal.0.len(), 3);
    assert!(
        journal
            .0
            .iter()
            .flat_map(|day| &day.postings)
            .all(|posting| { !matches!(posting.kind, PostingKind::OptionIssue { .. }) })
    );
    let terminal = journal.0[2].terminal.as_ref().unwrap();
    assert!(terminal.live_call_marks.is_empty());
    assert!(terminal.observed_hedger_pnl.is_empty());
}

#[test]
fn an_empty_rotation_phase_keeps_live_call_marks_and_skips_the_issue_quote() {
    let mut scenario = parse_scenario(SCENARIO).unwrap();
    scenario.seed = 3;
    scenario.population = PopulationCounts {
        fundamentalists: 0,
        trend_traders: 0,
        noise_traders: 10,
        hedgers: 1,
    };
    scenario.burn_in = TradingDays::new(1);
    scenario.observed_days = TradingDays::new(1);
    scenario.initial_close = PriceTicks::new(10_000_000_000).unwrap();
    scenario.initial_volatility = AnnualizedVolatility::new(1.0).unwrap();
    let currency = scenario.instrument.tick_value_per_share.get().currency();
    scenario.instrument.tick_value_per_share =
        TickValuePerShare::new(Money::new(currency, CashUnits::new(8_200_000_000))).unwrap();
    // At the higher day-one close, the 19-day live mark fits in i64 and a fresh
    // 20-day premium overflows. Micro lots keep the traded notionals representable.
    scenario.instrument.lot_size = LotSize::new(1).unwrap();
    scenario.limits = OrderLimits::new(
        Lots::new(3).unwrap(),
        scenario.limits.max_abs_position_lots(),
    )
    .unwrap();
    let policy = ClassicalPolicy::new(
        ClassicalMethod::Band {
            width: BandWidth::new(1.0).unwrap(),
        },
        scenario.funding_rate,
        scenario.trading_days_per_year,
    )
    .unwrap();
    let mut journal = CapturedJournal::default();

    let mut simulation = Simulation::new(scenario, &policy, &SeededShocks, &mut journal).unwrap();
    assert!(simulation.advance().unwrap());
    assert_eq!(simulation.ledger().active_calls().count(), 1);
    let day = &journal.0[1];
    assert!(!day.market.fills.is_empty());
    assert!(
        day.postings
            .iter()
            .all(|posting| { !matches!(posting.kind, PostingKind::OptionIssue { .. }) })
    );
    assert_eq!(day.burn_in_marks.as_ref().unwrap().len(), 1);

    // The second seller makes the same premium quote necessary on day one.
    scenario.population.hedgers = 2;
    let mut journal = CapturedJournal::default();
    let mut simulation = Simulation::new(scenario, &policy, &SeededShocks, &mut journal).unwrap();
    let opening_state = simulation.state();
    let opening_postings = simulation.ledger().postings().to_vec();
    let opening_portfolios = simulation.ledger().portfolios().to_vec();
    assert!(matches!(
        simulation.advance(),
        Err(SimulationError::Domain(DomainError::Overflow))
    ));
    assert_eq!(simulation.state(), opening_state);
    assert_eq!(simulation.ledger().postings(), opening_postings);
    assert_eq!(simulation.ledger().portfolios(), opening_portfolios);
    assert_eq!(simulation.ledger().active_calls().count(), 1);
    assert_eq!(journal.0.len(), 1);
}

#[test]
fn scenario_funding_validation_precedes_publication_with_no_hedgers() {
    let mut raw: serde_json::Value = serde_json::from_str(SCENARIO).unwrap();
    raw["trading_days_per_year"] = 1.into();
    raw["population"]["hedgers"] = 0.into();
    let template = parse_scenario(&raw.to_string()).unwrap();
    let policy = NeuralPolicy::from_json(MODEL, TradingDays::new(1)).unwrap();
    for (rate, valid) in [
        (-1.0, false),
        (-1.000_000_001, false),
        (-0.999_999_999, true),
    ] {
        raw["annual_funding_rate"] = rate.into();
        let mut typed = template;
        typed.funding_rate = FundingRate::new(rate).unwrap();
        let mut journal = CapturedJournal::default();
        let simulation_valid = Simulation::new(typed, &policy, &SeededShocks, &mut journal).is_ok();
        assert_eq!(
            (simulation_valid, !journal.0.is_empty()),
            (valid, valid),
            "rate {rate}"
        );
        assert_eq!(parse_scenario(&raw.to_string()).is_ok(), valid);
        assert_eq!(
            ClassicalPolicy::new(
                ClassicalMethod::BlackScholes,
                typed.funding_rate,
                typed.trading_days_per_year
            )
            .is_ok(),
            valid
        );
    }
}

#[test]
fn opening_journal_identifies_the_selected_policy_and_checkpoint() {
    use serde_json::{Value, json};

    let mut scenario = parse_scenario(SCENARIO).unwrap();
    scenario.burn_in = TradingDays::new(0);
    scenario.observed_days = TradingDays::new(1);
    let classical = |method| {
        ClassicalPolicy::new(
            method,
            scenario.funding_rate,
            scenario.trading_days_per_year,
        )
        .unwrap()
    };
    let bs = classical(ClassicalMethod::BlackScholes);
    let leland = classical(ClassicalMethod::Leland);
    let band = classical(ClassicalMethod::Band {
        width: BandWidth::new(0.125).unwrap(),
    });
    let mut different_model: Value = serde_json::from_str(MODEL).unwrap();
    different_model["output_bias"] = json!(0.875);
    let different_model = different_model.to_string();
    let neural = NeuralPolicy::from_json(MODEL, scenario.trading_days_per_year).unwrap();
    let other_neural =
        NeuralPolicy::from_json(&different_model, scenario.trading_days_per_year).unwrap();
    let other_bs = ClassicalPolicy::new(
        ClassicalMethod::BlackScholes,
        FundingRate::new(0.125).unwrap(),
        TradingDays::new(365),
    )
    .unwrap();
    let other_day_count = NeuralPolicy::from_json(MODEL, TradingDays::new(360)).unwrap();
    let custom = AuditedPolicy {
        policy: &bs,
        observations: RefCell::default(),
    };
    let cases: [(&dyn HedgingPolicy, Value); 8] = [
        (
            &other_bs,
            json!({"method":"bs", "annual_funding_rate":0.125, "trading_days_per_year":365}),
        ),
        (
            &other_day_count,
            json!({"method":"neural", "checkpoint_json":MODEL, "trading_days_per_year":360}),
        ),
        (
            &bs,
            json!({"method": "bs", "annual_funding_rate":0.0, "trading_days_per_year":252}),
        ),
        (
            &leland,
            json!({"method": "leland", "annual_funding_rate":0.0, "trading_days_per_year":252}),
        ),
        (
            &band,
            json!({"method": "band", "half_width": 0.125, "annual_funding_rate":0.0, "trading_days_per_year":252}),
        ),
        (
            &neural,
            json!({"method": "neural", "checkpoint_json": MODEL, "trading_days_per_year":252}),
        ),
        (
            &other_neural,
            json!({"method": "neural", "checkpoint_json": different_model, "trading_days_per_year":252}),
        ),
        (&custom, json!({"method": "custom"})),
    ];
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    for (index, (policy, expected)) in cases.iter().enumerate() {
        let directory = std::env::temp_dir().join(format!(
            "market-sim-policy-{}-{nonce}-{index}",
            std::process::id()
        ));
        let mut journal = JsonDirectoryJournal::new(&directory).unwrap();
        Simulation::new(scenario, *policy, &SeededShocks, &mut journal)
            .unwrap()
            .run()
            .unwrap();
        let record = |step: &str| -> Value {
            serde_json::from_reader(fs::File::open(directory.join(step)).unwrap()).unwrap()
        };
        let opening = record("0000000000.json");
        let next = record("0000000001.json");
        fs::remove_dir_all(directory).unwrap();
        assert_eq!(&opening["metadata"]["policy"], expected);
        assert_eq!(opening["metadata"]["annual_funding_rate"], 0.0);
        assert_eq!(opening["metadata"]["trading_days_per_year"], 252);
        assert!(next["metadata"].is_null());
    }
}
