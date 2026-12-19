//! Extensive tests for filesystem vault ingestion (`FsVaultReader`, `FsVaultOptions`, `compute_content_hash`).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use agrag_core::StopwordProfile;
use agrag_core::ports::VaultReader;
use agrag_storage::{FsVaultOptions, FsVaultReader, StorageError, compute_content_hash};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempVault {
    dir: PathBuf,
}

impl TempVault {
    fn new(label: &str) -> Result<Self, std::io::Error> {
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "agrag_storage_test_{label}_{}_{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }

    fn write_file(&self, rel: &str, bytes: &[u8]) -> Result<PathBuf, std::io::Error> {
        let target = self.dir.join(rel);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&target, bytes)?;
        Ok(target)
    }

    fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for TempVault {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn compute_content_hash_is_deterministic_sensitive_and_handles_empty_or_unicode() {
    let empty_hash = compute_content_hash("").unwrap();
    assert_eq!(
        empty_hash.as_str(),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );

    let h1 = compute_content_hash("Nota sobre Rust 🦀").unwrap();
    let h2 = compute_content_hash("Nota sobre Rust 🦀").unwrap();
    let h3 = compute_content_hash("Nota sobre Rust!").unwrap();
    assert_eq!(h1, h2);
    assert_ne!(h1, h3);
    assert_eq!(h1.as_str().len(), 64);
}

#[test]
fn load_vault_returns_clear_errors_for_missing_or_file_roots() {
    let missing = std::env::temp_dir().join("agrag_definitely_missing_vault_999999");
    let missing_reader = FsVaultReader::new(&missing);
    assert_eq!(missing_reader.root(), missing.as_path());
    let err = missing_reader.load_vault().unwrap_err();
    assert!(matches!(err, StorageError::VaultNotFound { .. }));
    assert!(err.to_string().contains("does not exist"));

    let temp = TempVault::new("file_root").unwrap();
    let file = temp.write_file("single.md", b"# Solo").unwrap();
    let file_reader = FsVaultReader::new(&file);
    let err = file_reader.load_vault().unwrap_err();
    assert!(matches!(err, StorageError::NotADirectory { .. }));
    assert!(err.to_string().contains("not a directory"));
}

#[test]
fn load_vault_discovers_nested_markdown_and_prunes_default_ignored_dirs() {
    let temp = TempVault::new("discovery").unwrap();
    temp.write_file("root.md", b"Link to [[Sub/Nested]].")
        .unwrap();
    temp.write_file("Sub/Nested.MD", b"Uppercase extension works.")
        .unwrap();
    temp.write_file(
        "Sub/Deep/Anotação Café.Md",
        "Conteúdo com acentos.".as_bytes(),
    )
    .unwrap();
    temp.write_file("notes.txt", b"Non-markdown ignored.")
        .unwrap();
    temp.write_file("image.png", &[0x89, 0x50, 0x4E, 0x47])
        .unwrap();
    temp.write_file(".obsidian/workspace.md", b"Must be ignored.")
        .unwrap();
    temp.write_file(".trash/deleted.md", b"Must be ignored.")
        .unwrap();
    temp.write_file(".git/COMMIT_EDITMSG.md", b"Must be ignored.")
        .unwrap();

    let reader = FsVaultReader::new(temp.path());
    let outcome = reader.load_vault().unwrap();

    assert_eq!(outcome.warnings.len(), 0);
    assert_eq!(outcome.note_map.len(), 3);

    let mut paths: Vec<&str> = outcome
        .note_map
        .values()
        .map(|n| n.rel_path.as_str())
        .collect();
    paths.sort_unstable();
    assert_eq!(
        paths,
        vec!["Sub/Deep/Anotação Café.Md", "Sub/Nested.MD", "root.md",]
    );
}

#[test]
fn load_vault_respects_custom_ignored_dirs_and_stopword_profile() {
    let temp = TempVault::new("custom_opts").unwrap();
    temp.write_file("keep/note.md", b"The dragon and o mago")
        .unwrap();
    temp.write_file("private/secret.md", b"Should be skipped")
        .unwrap();

    let mut ignored = HashSet::new();
    ignored.insert("private".to_owned());

    let opts = FsVaultOptions {
        ignored_dirs: ignored,
        stopword_profile: StopwordProfile::None,
    };
    let reader = FsVaultReader::with_options(temp.path(), opts);
    let outcome = reader.load_vault().unwrap();

    assert_eq!(outcome.note_map.len(), 1);
    let note = outcome.note_map.values().next().unwrap();
    assert_eq!(note.rel_path.as_str(), "keep/note.md");
    let chunk = note.chunks.values().next().unwrap();
    assert!(chunk.keywords.contains(&"the".to_owned()));
    assert!(chunk.keywords.contains(&"o".to_owned()));
}

#[test]
fn load_vault_records_warning_for_invalid_utf8_without_aborting_other_notes() {
    let temp = TempVault::new("bad_utf8").unwrap();
    temp.write_file("good.md", "Conteúdo válido em português".as_bytes())
        .unwrap();
    temp.write_file("corrupt.md", &[0xFF, 0xFE, 0x00, 0x80])
        .unwrap();

    let reader = FsVaultReader::new(temp.path());
    let outcome = reader.load_vault().unwrap();

    assert_eq!(outcome.note_map.len(), 1);
    assert_eq!(outcome.warnings.len(), 1);
    assert_eq!(outcome.warnings[0].path, "corrupt.md");
}

#[test]
fn load_vault_on_empty_directory_returns_empty_map_without_warnings() {
    let temp = TempVault::new("empty").unwrap();
    let outcome = FsVaultReader::new(temp.path()).load_vault().unwrap();

    assert!(outcome.note_map.is_empty());
    assert_eq!(outcome.warnings.len(), 0);
}
