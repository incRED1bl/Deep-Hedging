// AI assistance: OpenAI Codex (dataset export from committed simulation state).
use std::env;
use std::error::Error;
use std::fs;
use std::io::{self, Write};

use market_sim::application::market_day::OBSERVED_VOLATILITY_MODEL;
use market_sim::application::scenario::Scenario;
use market_sim::application::simulation::{DayRecord, JournalSink, Simulation};
use market_sim::domain::classical::{ClassicalMethod, ClassicalPolicy};
use market_sim::domain::hedging::PolicyProvenance;
use market_sim::domain::units::TradingDays;
use market_sim::infrastructure::config::parse_scenario;
use market_sim::infrastructure::shocks::SeededShocks;

struct CheckedOpening(Scenario);

impl JournalSink for CheckedOpening {
    fn publish_opening(&mut self, day: &DayRecord, policy: PolicyProvenance<'_>) -> io::Result<()> {
        let expected = PolicyProvenance::Classical {
            method: ClassicalMethod::BlackScholes,
            annual_funding_rate: self.0.funding_rate,
            days_per_year: self.0.trading_days_per_year,
        };
        if day.metadata.as_ref().map(|metadata| metadata.scenario) != Some(self.0)
            || policy != expected
        {
            return Err(io::Error::other(
                "opening journal differs from the BS scenario",
            ));
        }
        Ok(())
    }

    fn publish(&mut self, _day: &DayRecord) -> io::Result<()> {
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if let [option] = args.as_slice()
        && option == "--observed-volatility-model"
    {
        println!("{OBSERVED_VOLATILITY_MODEL}");
        return Ok(());
    }
    let (config, seed_file, observed_days) = match args.as_slice() {
        [config, seed_file] => (config, seed_file, None),
        [config, seed_file, option, days] if option == "--observed-days" => {
            let days = days.to_str().ok_or("observed days must be a positive integer")?;
            (config, seed_file, Some(TradingDays::new(days.parse()?)))
        }
        _ => return Err("usage: export_replay_paths CONFIG.json SEEDS.json [--observed-days N] | --observed-volatility-model".into()),
    };
    let mut scenario = parse_scenario(&fs::read_to_string(config)?)?;
    let seeds: Vec<String> = serde_json::from_slice(&fs::read(seed_file)?)?;
    let horizon = observed_days.unwrap_or(scenario.call.maturity);
    scenario.observed_days = horizon;
    scenario.validate()?;
    let policy = ClassicalPolicy::new(
        ClassicalMethod::BlackScholes,
        scenario.funding_rate,
        scenario.trading_days_per_year,
    )?;

    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(output, "seed,step,close_ticks,annualized_volatility")?;
    for seed in seeds {
        scenario.seed = seed.parse()?;
        let mut journal = CheckedOpening(scenario);
        let mut simulation = Simulation::streaming(scenario, &policy, &SeededShocks, &mut journal)?;
        for _ in 0..scenario.burn_in.get() {
            simulation.advance()?;
        }
        for elapsed in 0..=horizon.get() {
            let state = simulation.state();
            writeln!(
                output,
                "{},{},{},{}",
                scenario.seed,
                state.step.get(),
                state.close.get(),
                state.annualized_volatility.get(),
            )?;
            if elapsed < horizon.get() {
                simulation.advance()?;
            }
        }
    }
    output.flush()?;
    Ok(())
}
