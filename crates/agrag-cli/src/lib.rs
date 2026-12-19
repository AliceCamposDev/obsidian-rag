//! Command-line interface library and composition root for **AGRAG**.
//!
//! Keeping CLI logic inside `lib.rs` (with an injected [`std::io::Write`] sink) allows
//! deterministic, high-coverage testing of every command without spawning subprocesses.

pub mod config;

use std::io::Write;
use std::path::PathBuf;

use agrag_core::SearchQuery;
use agrag_core::ports::{LexicalIndex, VaultReader};
use agrag_storage::{FsVaultReader, NgramLexicalIndex};
use anyhow::{Context, Result, bail};

use crate::config::AgragConfig;

/// Current crate version reported by `agrag --version`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Executes the AGRAG CLI command specified by `args`, writing output to `out`.
///
/// `args` should omit the executable name (`argv[0]`).
///
/// # Errors
///
/// Returns an error if arguments are invalid, configuration fails validation, or vault
/// loading/search fails.
pub fn run(args: &[String], out: &mut impl Write) -> Result<()> {
    match args.first().map(String::as_str) {
        None | Some("-h" | "--help" | "help") => write_help(out),
        Some("-V" | "--version") => {
            writeln!(out, "agrag {VERSION}")?;
            Ok(())
        }
        Some("check-config") => run_check_config(&args[1..], out),
        Some("search") => run_search(&args[1..], out),
        Some(unknown) => bail!("unknown command '{unknown}'. Run `agrag --help` for usage."),
    }
}

fn write_help(out: &mut impl Write) -> Result<()> {
    writeln!(out, "AGRAG (Obsidian-RAG) v{VERSION}")?;
    writeln!(
        out,
        "Local-first Graph Retrieval-Augmented Generation for Obsidian vaults."
    )?;
    writeln!(out)?;
    writeln!(out, "USAGE:")?;
    writeln!(
        out,
        "  agrag check-config <PATH>                         Validate an agrag.toml file"
    )?;
    writeln!(
        out,
        "  agrag search --vault <DIR> --query <TEXT> [--top-k <N>]  Search notes lexically"
    )?;
    writeln!(out, "  agrag --help | --version")?;
    Ok(())
}

fn run_check_config(args: &[String], out: &mut impl Write) -> Result<()> {
    let Some(path_arg) = args.first() else {
        bail!("usage: agrag check-config <PATH>");
    };
    let path = PathBuf::from(path_arg);
    let cfg = AgragConfig::from_file(&path)?;
    writeln!(
        out,
        "Configuration OK: vault={} | safe_mode={} | profile={:?}",
        cfg.general.vault_path.display(),
        !cfg.privacy.allow_external_providers,
        cfg.general.language_profile
    )?;
    Ok(())
}

fn run_search(args: &[String], out: &mut impl Write) -> Result<()> {
    let mut vault_path: Option<PathBuf> = None;
    let mut query_text: Option<String> = None;
    let mut top_k: usize = 5;

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--vault" => {
                let value = args.get(idx + 1).context("missing value for --vault")?;
                vault_path = Some(PathBuf::from(value));
                idx += 2;
            }
            "--query" => {
                let value = args.get(idx + 1).context("missing value for --query")?;
                query_text = Some(value.clone());
                idx += 2;
            }
            "--top-k" => {
                let value = args.get(idx + 1).context("missing value for --top-k")?;
                top_k = value
                    .parse::<usize>()
                    .with_context(|| format!("invalid integer for --top-k: '{value}'"))?;
                idx += 2;
            }
            flag => bail!("unknown flag for search: '{flag}'"),
        }
    }

    let vault = vault_path.context("missing required flag --vault <DIR>")?;
    let raw_query = query_text.context("missing required flag --query <TEXT>")?;
    let query = SearchQuery::new(raw_query, top_k)?;

    let reader = FsVaultReader::new(vault);
    let outcome = reader.load_vault()?;
    let index = NgramLexicalIndex::from_note_map(&outcome.note_map);
    let hits = index.search(&query)?;

    writeln!(
        out,
        "Indexed {} notes ({} warnings). Found {} matching hits:",
        outcome.note_map.len(),
        outcome.warnings.len(),
        hits.len()
    )?;

    for (rank, hit) in hits.iter().enumerate() {
        writeln!(
            out,
            "{}. [{}] {} (score: {:.2})\n   {}",
            rank + 1,
            hit.rel_path,
            hit.title,
            hit.score,
            hit.snippet
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn make_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "agrag_cli_test_{label}_{}_{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn cli_help_and_version_render_expected_information() {
        let mut buf = Vec::new();
        run(&[], &mut buf).unwrap();
        let help_output = String::from_utf8(buf).unwrap();
        assert!(help_output.contains("AGRAG (Obsidian-RAG)"));
        assert!(help_output.contains("check-config"));

        let mut ver_buf = Vec::new();
        run(&make_args(&["--version"]), &mut ver_buf).unwrap();
        let ver_output = String::from_utf8(ver_buf).unwrap();
        assert_eq!(ver_output.trim(), format!("agrag {VERSION}"));
    }

    #[test]
    fn cli_check_config_validates_example_toml_file() {
        let temp = TempDir::new("config");
        let cfg_file = temp.path.join("agrag.toml");
        fs::write(&cfg_file, include_str!("../../../agrag.example.toml")).unwrap();

        let mut buf = Vec::new();
        run(
            &make_args(&["check-config", cfg_file.to_str().unwrap()]),
            &mut buf,
        )
        .unwrap();
        let output = String::from_utf8(buf).unwrap();
        assert!(output.contains("Configuration OK"));
        assert!(output.contains("safe_mode=true"));
    }

    #[test]
    fn cli_search_executes_end_to_end_over_temporary_vault() {
        let temp = TempDir::new("search");
        fs::write(
            temp.path.join("dragao.md"),
            "O dragão vermelho protege o tesouro antigo.",
        )
        .unwrap();
        fs::write(
            temp.path.join("vilarejo.md"),
            "O vilarejo pacífico fica perto do rio.",
        )
        .unwrap();

        let mut buf = Vec::new();
        run(
            &make_args(&[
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
        assert!(output.contains("dragao.md"));
        assert!(output.contains("Found 1 matching hits"));
    }

    #[test]
    fn cli_rejects_unknown_commands_and_malformed_flags() {
        let mut buf = Vec::new();
        assert!(run(&make_args(&["does-not-exist"]), &mut buf).is_err());
        assert!(run(&make_args(&["check-config"]), &mut buf).is_err());
        assert!(run(&make_args(&["search", "--unknown"]), &mut buf).is_err());
        assert!(
            run(
                &make_args(&["search", "--vault", ".", "--query", "q", "--top-k", "abc"]),
                &mut buf
            )
            .is_err()
        );
    }
}
