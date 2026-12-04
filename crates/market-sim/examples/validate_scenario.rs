use std::{env, fs, io};

use market_sim::infrastructure::config::parse_scenario;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [path] = args.as_slice() else {
        return Err(io::Error::other("usage: validate_scenario SCENARIO.json").into());
    };
    parse_scenario(&fs::read_to_string(path)?)?;
    Ok(())
}
