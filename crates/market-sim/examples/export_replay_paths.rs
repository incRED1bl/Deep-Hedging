// AI assistance: OpenAI Codex (dataset export from committed simulation state).
use std::env;
use std::error::Error;
use std::fs;
use std::io::{self, Write};

use market_sim::application::market_day::OBSERVED_VOLATILITY_MODEL;
use market_sim::application::simulation::{DayRecord, JournalSink, Simulation};
use market_sim::domain::classical::{ClassicalMethod, ClassicalPolicy};
use market_sim::infrastructure::config::parse_scenario;
use market_sim::infrastructure::shocks::SeededShocks;

struct DiscardJournal;

impl JournalSink for DiscardJournal {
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
    let [config, seed_file] = args.as_slice() else {
        return Err(
            "usage: export_replay_paths CONFIG.json SEEDS.json | --observed-volatility-model"
                .into(),
        );
    };
    let mut scenario = parse_scenario(&fs::read_to_string(config)?)?;
    let seeds: Vec<String> = serde_json::from_slice(&fs::read(seed_file)?)?;
    let horizon = scenario.call.maturity;
    scenario.observed_days = horizon;
    let policy = ClassicalPolicy::new(
        ClassicalMethod::BlackScholes,
        scenario.funding_rate,
        scenario.trading_days_per_year,
    )?;

    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut journal = DiscardJournal;
    writeln!(output, "seed,step,close_ticks,annualized_volatility")?;
    for seed in seeds {
        scenario.seed = seed.parse()?;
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
