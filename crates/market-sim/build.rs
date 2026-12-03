// AI assistance: OpenAI Codex. Capture the selected compiler and Cargo settings at build time.
use std::env;
use std::process::Command;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    // Use the same compiler and wrapper order as Cargo uses for workspace members.
    let mut compiler = ["RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "RUSTC"]
        .into_iter()
        .filter_map(env::var_os)
        .filter(|path| !path.is_empty());
    let version = Command::new(compiler.next().expect("Cargo provides RUSTC"))
        .args(compiler)
        .arg("-vV")
        .output()
        .expect("run the Cargo-selected rustc");
    assert!(version.status.success(), "rustc -vV failed");
    let version = String::from_utf8(version.stdout).expect("rustc version is UTF-8");
    let version = version.lines().next().expect("rustc reports a version");
    println!("cargo::rustc-env=MARKET_BUILD_RUSTC={version}");

    for name in ["TARGET", "PROFILE", "OPT_LEVEL", "DEBUG"] {
        let value = env::var(name).unwrap_or_else(|_| panic!("Cargo must provide {name}"));
        println!("cargo::rustc-env=MARKET_BUILD_{name}={value}");
    }
}
