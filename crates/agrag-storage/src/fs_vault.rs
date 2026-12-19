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
