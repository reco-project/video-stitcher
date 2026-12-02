//! Code-generated CLI command & flag reference snapshot for documentation.
//!
//! Serializes core subcommands (`stitch`, `preview`, `calibrate`, `info`) from
//! `Cli::command()` directly to `docs/generated/cli.json`. Fails in CI if the
//! committed snapshot drifts from `clap` definitions; regenerate with:
//! `RECO_UPDATE_DOCS=1 cargo test -p reco-cli exported_cli_reference_matches_docs_json`

use std::path::PathBuf;

use clap::CommandFactory;
use serde_json::{Value, json};

use crate::Cli;

const CORE_SUBCOMMANDS: &[&str] = &["stitch", "preview", "calibrate", "info"];

fn export_arg(arg: &clap::Arg) -> Value {
    let default_values: Vec<String> = arg
        .get_default_values()
        .iter()
        .map(|v| v.to_string_lossy().into_owned())
        .collect();
    let possible_values: Vec<String> = arg
        .get_possible_values()
        .into_iter()
        .filter(|v| !v.is_hide_set())
        .map(|v| v.get_name().to_string())
        .collect();

    json!({
        "id": arg.get_id().as_str(),
        "short": arg.get_short().map(|c| format!("-{c}")),
        "long": arg.get_long().map(|s| format!("--{s}")),
        "positional": arg.is_positional(),
        "required": arg.is_required_set(),
        "help": arg.get_help().map(ToString::to_string).unwrap_or_default(),
        "defaults": default_values,
        "possible_values": possible_values,
    })
}

fn export_subcommand(cmd: &clap::Command) -> Value {
    let args: Vec<Value> = cmd
        .get_arguments()
        .filter(|a| !a.is_hide_set() && a.get_id() != "help" && a.get_id() != "version")
        .map(export_arg)
        .collect();

    json!({
        "name": cmd.get_name(),
        "about": cmd.get_about().map(ToString::to_string).unwrap_or_default(),
        "args": args,
    })
}

fn docs_json_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("docs/generated/cli.json")
}

#[test]
fn exported_cli_reference_matches_docs_json() {
    let root = Cli::command();
    let subcommands: Vec<Value> = CORE_SUBCOMMANDS
        .iter()
        .filter_map(|name| root.find_subcommand(name))
        .map(export_subcommand)
        .collect();

    assert_eq!(
        subcommands.len(),
        CORE_SUBCOMMANDS.len(),
        "all core CLI subcommands must be present"
    );

    let doc = json!({
        "schema_version": 1,
        "binary": root.get_name(),
        "about": root.get_about().map(ToString::to_string).unwrap_or_default(),
        "subcommands": subcommands,
    });

    let mut actual = serde_json::to_string_pretty(&doc).expect("serialize CLI reference");
    actual.push('\n');

    let path = docs_json_path();
    if std::env::var_os("RECO_UPDATE_DOCS").is_some() {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create docs/generated");
        }
        std::fs::write(&path, &actual).expect("write docs/generated/cli.json");
        return;
    }

    let expected = std::fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "missing {} ({err}); run `RECO_UPDATE_DOCS=1 cargo test -p reco-cli exported_cli_reference_matches_docs_json`",
            path.display()
        )
    });
    assert_eq!(
        actual,
        expected,
        "{} is out of date; run `RECO_UPDATE_DOCS=1 cargo test -p reco-cli exported_cli_reference_matches_docs_json`",
        path.display()
    );
}
