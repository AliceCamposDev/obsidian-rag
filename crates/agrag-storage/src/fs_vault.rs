//! Filesystem adapter implementing [`agrag_core::ports::VaultReader`] for Obsidian vaults.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use agrag_core::ports::{VaultLoadOutcome, VaultLoadWarning, VaultReader};
use agrag_core::{ContentHash, Note, NoteMap, RawNote, StopwordProfile, VaultPath};
use chrono::{DateTime, Utc};
use sha2::{Digest, Sha256};
use walkdir::{DirEntry, WalkDir};

use crate::error::StorageError;

/// Default directories ignored when traversing an Obsidian vault.
const DEFAULT_IGNORED_DIRS: &[&str] = &[".obsidian", ".trash", ".git"];

/// Configuration options controlling how [`FsVaultReader`] scans an Obsidian vault.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FsVaultOptions {
    /// Directory names pruned during recursive traversal.
    pub ignored_dirs: HashSet<String>,
    /// Stopword profile applied when extracting initial lexical keywords.
    pub stopword_profile: StopwordProfile,
}

impl Default for FsVaultOptions {
    fn default() -> Self {
        Self {
            ignored_dirs: DEFAULT_IGNORED_DIRS
                .iter()
                .map(|dir| (*dir).to_owned())
                .collect(),
            stopword_profile: StopwordProfile::default(),
        }
    }
}

/// Computes the canonical lowercase SHA-256 [`ContentHash`] for `content`.
///
/// # Errors
///
/// Returns [`StorageError::Core`] only if the internal hex encoding fails domain validation
/// (unreachable for a 32-byte SHA-256 digest).
///
/// # Examples
///
/// ```
/// use agrag_storage::compute_content_hash;
///
/// let hash = compute_content_hash("hello obsidian").expect("sha256 digest");
/// assert_eq!(hash.as_str().len(), 64);
/// ```
pub fn compute_content_hash(content: &str) -> Result<ContentHash, StorageError> {
    let digest = Sha256::digest(content.as_bytes());
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(ContentHash::parse(&hex)?)
}

/// Reads Markdown notes from a local Obsidian vault directory on disk.
///
/// Each `.md` file is read **once**, hashed with SHA-256, tagged with real filesystem
/// timestamps, and mapped to a normalized relative [`VaultPath`]. Unreadable or
/// non-UTF-8 files are reported as [`VaultLoadWarning`] entries rather than panicking.
#[derive(Debug, Clone)]
pub struct FsVaultReader {
    root: PathBuf,
    options: FsVaultOptions,
}

impl FsVaultReader {
    /// Creates a new [`FsVaultReader`] pointing at `root` with default [`FsVaultOptions`].
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            options: FsVaultOptions::default(),
        }
    }

    /// Creates a new [`FsVaultReader`] with explicit [`FsVaultOptions`].
    #[must_use]
    pub fn with_options(root: impl Into<PathBuf>, options: FsVaultOptions) -> Self {
        Self {
            root: root.into(),
            options,
        }
    }

    /// Returns the vault root path configured on this reader.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn should_descend(&self, entry: &DirEntry) -> bool {
        if entry.depth() == 0 || !entry.file_type().is_dir() {
            return true;
        }
        entry
            .file_name()
            .to_str()
            .is_none_or(|name| !self.options.ignored_dirs.contains(name))
    }

    fn load_single_file(&self, full_path: &Path) -> Result<Note, VaultLoadWarning> {
        let relative = full_path
            .strip_prefix(&self.root)
            .map_err(|err| VaultLoadWarning {
                path: full_path.display().to_string(),
                message: format!("failed to compute relative vault path: {err}"),
            })?;

        let vault_path =
            VaultPath::from_relative_path(relative).map_err(|err| VaultLoadWarning {
                path: full_path.display().to_string(),
                message: err.to_string(),
            })?;

        let content = fs::read_to_string(full_path).map_err(|err| VaultLoadWarning {
            path: vault_path.as_str().to_owned(),
            message: format!("failed to read UTF-8 note content: {err}"),
        })?;

        let content_hash = compute_content_hash(&content).map_err(|err| VaultLoadWarning {
            path: vault_path.as_str().to_owned(),
            message: err.to_string(),
        })?;

        let (created_at, modified_at) = extract_timestamps(full_path);
        let raw_note = RawNote::new(content, content_hash, created_at, modified_at);

        Ok(Note::from_raw(
            raw_note,
            vault_path,
            self.options.stopword_profile,
        ))
    }
}

impl VaultReader for FsVaultReader {
    type Error = StorageError;

    fn load_vault(&self) -> Result<VaultLoadOutcome, Self::Error> {
        if !self.root.exists() {
            return Err(StorageError::VaultNotFound {
                path: self.root.clone(),
            });
        }
        if !self.root.is_dir() {
            return Err(StorageError::NotADirectory {
                path: self.root.clone(),
            });
        }

        let mut note_map = NoteMap::new();
        let mut warnings = Vec::new();

        let walker = WalkDir::new(&self.root)
            .sort_by_file_name()
            .into_iter()
            .filter_entry(|entry| self.should_descend(entry));

        for entry_res in walker {
            match entry_res {
                Ok(entry) => {
                    if !is_markdown_file(&entry) {
                        continue;
                    }
                    match self.load_single_file(entry.path()) {
                        Ok(note) => {
                            note_map.add_note(note);
                        }
                        Err(warning) => {
                            tracing::warn!(path = %warning.path, reason = %warning.message, "skipping unreadable note");
                            warnings.push(warning);
                        }
                    }
                }
                Err(err) => {
                    let path = err.path().map_or_else(
                        || self.root.display().to_string(),
                        |p| p.display().to_string(),
                    );
                    warnings.push(VaultLoadWarning {
                        path,
                        message: err.to_string(),
                    });
                }
            }
        }

        Ok(VaultLoadOutcome { note_map, warnings })
    }
}

fn is_markdown_file(entry: &DirEntry) -> bool {
    entry.file_type().is_file()
        && entry
            .path()
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
}

fn extract_timestamps(path: &Path) -> (DateTime<Utc>, DateTime<Utc>) {
    let fallback = Utc::now();
    let Ok(metadata) = fs::metadata(path) else {
        return (fallback, fallback);
    };

    let modified = metadata
        .modified()
        .ok()
        .map_or(fallback, system_time_to_utc);
    let created = metadata.created().ok().map_or(modified, system_time_to_utc);

    (created, modified)
}

fn system_time_to_utc(time: SystemTime) -> DateTime<Utc> {
    DateTime::<Utc>::from(time)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempVault {
        dir: PathBuf,
    }

    impl TempVault {
        fn new(label: &str) -> Self {
            let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "agrag_test_{label}_{}_{unique}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            Self { dir }
        }

        fn write_file(&self, rel: &str, bytes: &[u8]) -> PathBuf {
            let target = self.dir.join(rel);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&target, bytes).unwrap();
            target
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
    fn compute_content_hash_is_deterministic_and_sensitive_to_changes() {
        let h1 = compute_content_hash("Nota sobre Rust").unwrap();
        let h2 = compute_content_hash("Nota sobre Rust").unwrap();
        let h3 = compute_content_hash("Nota sobre Rust!").unwrap();

        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
        assert_eq!(h1.as_str().len(), 64);
    }

    #[test]
    fn load_vault_returns_vault_not_found_for_missing_directory() {
        let missing = std::env::temp_dir().join("agrag_definitely_does_not_exist_999999");
        let reader = FsVaultReader::new(&missing);

        assert_eq!(reader.root(), missing.as_path());
        assert!(matches!(
            reader.load_vault(),
            Err(StorageError::VaultNotFound { .. })
        ));
    }

    #[test]
    fn load_vault_returns_not_a_directory_when_pointing_at_file() {
        let temp = TempVault::new("file_root");
        let file = temp.write_file("single.md", b"# Solo");
        let reader = FsVaultReader::new(&file);

        assert!(matches!(
            reader.load_vault(),
            Err(StorageError::NotADirectory { .. })
        ));
    }

    #[test]
    fn load_vault_discovers_markdown_files_and_prunes_ignored_directories() {
        let temp = TempVault::new("discovery");
        temp.write_file("root.md", b"Link to [[Sub/Nested]].");
        temp.write_file("Sub/Nested.MD", b"Uppercase extension works.");
        temp.write_file("notes.txt", b"Non-markdown ignored.");
        temp.write_file(".obsidian/workspace.md", b"Must be ignored.");
        temp.write_file(".trash/deleted.md", b"Must be ignored.");
        temp.write_file(".git/COMMIT_EDITMSG.md", b"Must be ignored.");

        let reader = FsVaultReader::new(temp.path());
        let outcome = reader.load_vault().unwrap();

        assert!(outcome.warnings.is_empty());
        assert_eq!(outcome.note_map.len(), 2);

        let mut paths: Vec<&str> = outcome
            .note_map
            .values()
            .map(|n| n.rel_path.as_str())
            .collect();
        paths.sort_unstable();
        assert_eq!(paths, vec!["Sub/Nested.MD", "root.md"]);
    }

    #[test]
    fn load_vault_records_warning_for_invalid_utf8_without_aborting_other_notes() {
        let temp = TempVault::new("bad_utf8");
        temp.write_file("good.md", "Conteúdo válido em português".as_bytes());
        temp.write_file("corrupt.md", &[0xFF, 0xFE, 0x00, 0x80]);

        let reader = FsVaultReader::with_options(temp.path(), FsVaultOptions::default());
        let outcome = reader.load_vault().unwrap();

        assert_eq!(outcome.note_map.len(), 1);
        assert_eq!(outcome.warnings.len(), 1);
        assert_eq!(outcome.warnings[0].path, "corrupt.md");
    }

    #[test]
    fn load_vault_on_empty_directory_returns_empty_map_without_warnings() {
        let temp = TempVault::new("empty");
        let reader = FsVaultReader::new(temp.path());
        let outcome = reader.load_vault().unwrap();

        assert!(outcome.note_map.is_empty());
        assert!(outcome.warnings.is_empty());
    }
}
