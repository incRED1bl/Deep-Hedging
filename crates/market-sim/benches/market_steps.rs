//! Run `cargo bench -p market-sim --bench market_steps -- 100000` for a
//! continuous market path. Select `1` for first-step latency, `1000` for
//! the shorter path, or `full-1000` to include Black–Scholes and accounting at
//! a 3% annual funding rate. The one-step result is the median of 101 fresh starts.
//! The `full-100000` case uses the fixture's zero funding rate. Both full
//! cases publish each day's postings to an in-memory checksum sink.
//! All cases exclude initialization and disk I/O.
//! AI-assisted (OpenAI Codex). Verified against the baseline's ordered fills and balances.

use std::hint::black_box;
use std::io;
use std::time::{Duration, Instant};

use market_sim::application::market_day::{MarketDay, MarketRecord};
use market_sim::application::scenario::{PopulationCounts, Scenario};
use market_sim::application::simulation::{DayRecord, JournalSink, Simulation};
use market_sim::domain::classical::{ClassicalMethod, ClassicalPolicy};
use market_sim::domain::hedging::TargetPosition;
use market_sim::domain::units::{FundingRate, NetLots, Shares, TradingDays};
use market_sim::infrastructure::config::parse_scenario;
use market_sim::infrastructure::shocks::SeededShocks;

fn scenario(steps: u32) -> Scenario {
    let mut scenario = parse_scenario(include_str!("../tests/fixtures/integrated-scenario.json"))
        .expect("valid integrated scenario");
    scenario.population = PopulationCounts {
        fundamentalists: 300,
        trend_traders: 250,
        noise_traders: 250,
        hedgers: 200,
    };
    scenario.burn_in = TradingDays::new(0);
    scenario.observed_days = TradingDays::new(steps);
    scenario
}

#[derive(Default, PartialEq, Eq, Debug)]
struct Summary {
    fills: u64,
    lots: u64,
    checksum: u64,
}

impl Summary {
    fn mix(&mut self, value: u64) {
        self.checksum = (self.checksum ^ value).wrapping_mul(0x100000001b3);
    }

    fn observe(&mut self, day: &MarketRecord) {
        let day = black_box(day);
        self.mix(day.state.close.get());
        self.mix(day.state.gross_return.get().to_bits());
        self.mix(day.state.annualized_volatility.get().to_bits());
        for cohort in [
            day.positions.fundamentalists,
            day.positions.trend_traders,
            day.positions.noise_traders,
            day.positions.hedgers,
        ] {
            for total in [cohort.net_lots as u128, cohort.gross_lots] {
                self.mix(total as u64);
                self.mix((total >> 64) as u64);
            }
        }
        self.mix(day.traded_lots);
        self.lots += day.traded_lots;
        self.fills += day.fills.len() as u64;
        for fill in &day.fills {
            self.mix(u64::from(fill.buyer().get()) << 32 | u64::from(fill.seller().get()));
            self.mix(fill.lots().get());
        }
    }
}

impl JournalSink for Summary {
    fn publish(&mut self, day: &DayRecord) -> io::Result<()> {
        let day = black_box(day);
        self.observe(&day.market);
        self.mix(day.postings.len() as u64);
        Ok(())
    }
}

fn market_steps(scenario: &Scenario) -> (Duration, Summary) {
    let mut market = MarketDay::new(scenario).expect("valid market");
    let mut held = vec![NetLots::new(0); market.population().len()];
    let hedgers = market.population().hedgers().len();
    // Stagger a 20-day ramp from zero to one share and back across the hedgers.
    // The repeated sequence gives each day a contiguous slice of target shares.
    let targets: Vec<_> = (0..hedgers + 19)
        .map(|i| TargetPosition {
            target_shares: Shares::new((i % 20).abs_diff(10) as f64 / 10.0).unwrap(),
        })
        .collect();
    let mut summary = Summary::default();
    let start = Instant::now();
    for step in 0..scenario.observed_days.get() {
        let phase = step as usize % 20;
        let prepared = market
            .prepare(&SeededShocks, &held, &targets[phase..phase + hedgers])
            .expect("valid market orders");
        for fill in prepared.fills() {
            let buyer = fill.buyer().get() as usize;
            let seller = fill.seller().get() as usize;
            let lots = i64::try_from(fill.lots().get()).unwrap();
            held[buyer] = NetLots::new(held[buyer].get() + lots);
            held[seller] = NetLots::new(held[seller].get() - lots);
        }
        let (next, record) = prepared.finish(&held).expect("positions reconcile");
        summary.observe(&record);
        market = next;
    }
    let elapsed = start.elapsed();
    assert_eq!(market.state().step.get(), scenario.observed_days.get());
    (elapsed, summary)
}

fn full_simulation(scenario: &Scenario) -> (Duration, Summary) {
    let policy = ClassicalPolicy::new(
        ClassicalMethod::BlackScholes,
        scenario.funding_rate,
        scenario.trading_days_per_year,
    )
    .unwrap();
    let mut journal = Summary::default();
    let mut simulation =
        Simulation::streaming(*scenario, &policy, &SeededShocks, &mut journal).unwrap();
    let start = Instant::now();
    simulation.run().expect("valid simulation");
    let elapsed = start.elapsed();
    assert_eq!(simulation.state().step.get(), scenario.observed_days.get());
    let mut balances = 0_u64;
    for portfolio in simulation.ledger().portfolios() {
        balances = balances.rotate_left(7) ^ portfolio.cash.amount().get() as u64;
        balances = balances.rotate_left(7) ^ portfolio.net_lots.get() as u64;
    }
    journal.mix(balances);
    (elapsed, journal)
}

fn main() {
    let mut args = std::env::args().skip(1).filter(|arg| arg != "--bench");
    let case = args.next().unwrap_or_else(|| "1000".into());
    const USAGE: &str = "select one case: 1, 1000, 100000, full-1000 or full-100000";
    if args.next().is_some() {
        panic!("{USAGE}");
    }
    let (steps, full) = match case.as_str() {
        "1" => (1, false),
        "1000" => (1_000, false),
        "100000" => (100_000, false),
        "full-1000" => (1_000, true),
        "full-100000" => (100_000, true),
        _ => panic!("{USAGE}"),
    };
    let mut scenario = scenario(steps);
    if case == "full-1000" {
        scenario.funding_rate = FundingRate::new(0.03).unwrap();
    }
    let run = if full { full_simulation } else { market_steps };
    let (mut elapsed, summary) = run(&scenario);
    // Repeat the first step from the same opening state to reduce timer noise.
    if steps == 1 {
        let mut samples = vec![elapsed];
        for _ in 1..101 {
            let (elapsed, repeat) = run(&scenario);
            assert_eq!(repeat, summary);
            samples.push(elapsed);
        }
        samples.sort_unstable();
        elapsed = samples[samples.len() / 2];
    }
    assert!(summary.fills > 0);
    let scope = if full { "simulation" } else { "market" };
    println!(
        "{scope} agents=1000 steps={steps} elapsed_s={:.6} us/step={:.2} fills={} lots={} checksum={:016x}",
        elapsed.as_secs_f64(),
        elapsed.as_secs_f64() * 1e6 / f64::from(steps),
        summary.fills,
        summary.lots,
        summary.checksum,
    );
}
