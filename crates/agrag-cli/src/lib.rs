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
