use std::env;
use std::error::Error;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::json;

use market_sim::application::scenario::Scenario;
use market_sim::application::simulation::Simulation;
use market_sim::domain::classical::{BandWidth, ClassicalMethod, ClassicalPolicy};
use market_sim::domain::hedging::HedgingPolicy;
use market_sim::infrastructure::config::parse_scenario;
use market_sim::infrastructure::journal::JsonDirectoryJournal;
use market_sim::infrastructure::neural_policy::NeuralPolicy;
use market_sim::infrastructure::shocks::SeededShocks;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    if args == ["--build-info"] {
        println!(
            "{}",
            json!({
                "rustc_version": env!("MARKET_BUILD_RUSTC"),
                "target": env!("MARKET_BUILD_TARGET"),
                "profile": {
                    // Cargo's PROFILE reports the base of a custom profile.
                    "base": env!("MARKET_BUILD_PROFILE"),
                    "opt_level": env!("MARKET_BUILD_OPT_LEVEL"),
                    "debug_info": env!("MARKET_BUILD_DEBUG") == "true",
                    "debug_assertions": cfg!(debug_assertions),
                },
            })
        );
        return Ok(());
    }
    let mut record_hedge_orders = false;
    let mut chunked = false;
    while args.len() > 3 {
        match args.last().map(String::as_str) {
            Some("--hedge-orders") if !record_hedge_orders => record_hedge_orders = true,
            Some("--chunked-journal") if !chunked => chunked = true,
            _ => break,
        }
        args.pop();
    }
    let [config, method, journal, model @ ..] = args.as_slice() else {
        return Err(usage().into());
    };
    let scenario = parse_scenario(&fs::read_to_string(config)?)?;
    let destination = Path::new(journal);
    let attempt = JournalAttempt::new(destination)?;
    let journal = &attempt.staged;
    let policy = parse_policy(&scenario, method, model)?;
    let mut journal = if chunked {
        JsonDirectoryJournal::chunked(journal)?
    } else {
        JsonDirectoryJournal::new(journal)?
    };
    if record_hedge_orders {
        journal = journal.with_hedge_orders();
    }
    let mut simulation = Simulation::streaming(scenario, &*policy, &SeededShocks, &mut journal)?;
    simulation.run()?;
    let state = simulation.state();
    drop(journal);
    renamore::rename_exclusive(&attempt.staged, destination)?;
    println!(
        "Completed {} trading days. Final close {} ticks.",
        state.step.get(),
        state.close.get()
    );
    Ok(())
}

// AI assistance: OpenAI Codex. The CLI smoke test retries a day-one accounting overflow.
struct JournalAttempt {
    directory: tempfile::TempDir,
    staged: PathBuf,
}

impl JournalAttempt {
    fn new(destination: &Path) -> io::Result<Self> {
        match fs::symlink_metadata(destination) {
            Ok(_) => return Err(io::Error::from(io::ErrorKind::AlreadyExists)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        let name = destination
            .file_name()
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
        let directory = tempfile::Builder::new()
            .prefix(".market-journal-")
            .tempdir_in(destination.parent().unwrap_or(Path::new(".")))?;
        let staged = directory.path().join(name);
        Ok(Self { directory, staged })
    }
}

impl Drop for JournalAttempt {
    fn drop(&mut self) {
        // After publication the staging directory is empty. Preserve any other attempt.
        if !matches!(self.staged.try_exists(), Ok(false)) {
            self.directory.disable_cleanup(true);
            eprintln!("Journal attempt retained at {}", self.staged.display());
        }
    }
}

fn parse_policy(
    scenario: &Scenario,
    method: &str,
    args: &[String],
) -> Result<Box<dyn HedgingPolicy>, Box<dyn Error>> {
    let classical = |method| {
        ClassicalPolicy::new(
            method,
            scenario.funding_rate,
            scenario.trading_days_per_year,
        )
    };
    let policy: Box<dyn HedgingPolicy> = match (method, args) {
        ("bs", []) => Box::new(classical(ClassicalMethod::BlackScholes)?),
        ("leland", []) => Box::new(classical(ClassicalMethod::Leland)?),
        ("band", [option, width]) if option == "--band-width" => {
            Box::new(classical(ClassicalMethod::Band {
                width: BandWidth::new(width.parse()?)?,
            })?)
        }
        ("neural", [option, checkpoint]) if option == "--checkpoint" => {
            Box::new(NeuralPolicy::from_portable_json(
                &fs::read_to_string(checkpoint)?,
                scenario.trading_days_per_year,
            )?)
        }
        // Keep existing fixture invocations with an explicit model path usable.
        ("neural", [model]) if !model.starts_with("--") => Box::new(NeuralPolicy::from_json(
            &fs::read_to_string(model)?,
            scenario.trading_days_per_year,
        )?),
        _ => return Err(usage().into()),
    };

    Ok(policy)
}

fn usage() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "usage: run_scenario --build-info or run_scenario CONFIG.json {bs|leland|band|neural} JOURNAL_DIR \
         [--band-width HALF_WIDTH | --checkpoint CHECKPOINT.json | FIXTURE_MODEL.json] \
         [--hedge-orders] [--chunked-journal]",
    )
}
