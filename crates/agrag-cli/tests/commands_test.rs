//! Extensive tests for CLI commands (`--help`, `--version`, `check-config`, `search`).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use agrag_cli::{VERSION, run};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Result<Self, std::io::Error> {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "agrag_cli_cmd_test_{label}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn cli_help_and_version_render_expected_output() {
    for help_flag in [vec![], args(&["-h"]), args(&["--help"]), args(&["help"])] {
        let mut buf = Vec::new();
        run(&help_flag, &mut buf).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("AGRAG (Obsidian-RAG)"));
        assert!(text.contains("check-config"));
        assert!(text.contains("search"));
    }

    for ver_flag in [args(&["-V"]), args(&["--version"])] {
        let mut buf = Vec::new();
        run(&ver_flag, &mut buf).unwrap();
        assert_eq!(
            String::from_utf8(buf).unwrap().trim(),
            format!("agrag {VERSION}")
        );
    }
}

#[test]
fn cli_check_config_validates_toml_and_reports_safe_mode() {
    let temp = TempDir::new("config").unwrap();
    let cfg_file = temp.path.join("agrag.toml");
    fs::write(&cfg_file, include_str!("../../../agrag.example.toml")).unwrap();

    let mut buf = Vec::new();
    run(
        &args(&["check-config", cfg_file.to_str().unwrap()]),
        &mut buf,
    )
    .unwrap();
    let output = String::from_utf8(buf).unwrap();
    assert!(output.contains("Configuration OK"));
    assert!(output.contains("safe_mode=true"));
}

#[test]
fn cli_search_indexes_multilingual_vault_and_returns_ranked_hits() {
    let temp = TempDir::new("search").unwrap();
    fs::write(
        temp.path.join("dragao.md"),
        "O dragão vermelho protege o tesouro antigo com rust_1.98.",
    )
    .unwrap();
    fs::write(
        temp.path.join("vilarejo.md"),
        "O vilarejo pacífico fica perto do rio.",
    )
    .unwrap();

    let mut buf = Vec::new();
    run(
        &args(&[
            "search",
            "--vault",
            temp.path.to_str().unwrap(),
            "--query",
            "dragão vermelho",
            "--top-k",
            "3",
        ]),
        &mut buf,
    )
    .unwrap();

    let output = String::from_utf8(buf).unwrap();
    assert!(output.contains("Indexed 2 notes"));
    assert!(output.contains("Found 1 matching hits"));
    assert!(output.contains("dragao.md"));
}

#[test]
fn cli_rejects_unknown_commands_missing_arguments_and_bad_flag_values() {
    let mut buf = Vec::new();

    for bad_args in [
        args(&["does-not-exist"]),
        args(&["check-config"]),
        args(&["search"]),
        args(&["search", "--vault"]),
        args(&["search", "--query"]),
        args(&["search", "--top-k"]),
        args(&["search", "--unknown"]),
        args(&["search", "--query", "hello"]),
        args(&["search", "--vault", "."]),
        args(&["search", "--vault", ".", "--query", "q", "--top-k", "abc"]),
        args(&["search", "--vault", ".", "--query", "q", "--top-k", "0"]),
    ] {
        assert!(
            run(&bad_args, &mut buf).is_err(),
            "expected CLI args {bad_args:?} to return an error"
        );
    }
}
