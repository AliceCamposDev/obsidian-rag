//! Strongly typed newtype wrappers enforcing domain invariants.

use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::CoreError;

/// Unique identifier for a [`crate::Note`] inside a vault index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NoteId(Uuid);

impl NoteId {
    /// Generates a new random v4 [`NoteId`].
    #[must_use]
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }

    /// Wraps an existing [`Uuid`] as a [`NoteId`].
    #[must_use]
    pub const fn from_uuid(uuid: Uuid) -> Self {
        Self(uuid)
    }

    /// Returns the underlying [`Uuid`].
    #[must_use]
    pub const fn as_uuid(self) -> Uuid {
        self.0
    }
}

impl Default for NoteId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for NoteId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Unique identifier for a [`crate::ContentChunk`] belonging to a note.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ChunkId(Uuid);

impl ChunkId {
    /// Generates a new random v4 [`ChunkId`].
    #[must_use]
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }

    /// Wraps an existing [`Uuid`] as a [`ChunkId`].
    #[must_use]
    pub const fn from_uuid(uuid: Uuid) -> Self {
        Self(uuid)
    }

    /// Returns the underlying [`Uuid`].
    #[must_use]
    pub const fn as_uuid(self) -> Uuid {
        self.0
    }
}

impl Default for ChunkId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for ChunkId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Lowercase 64-character hexadecimal SHA-256 content digest used for incremental indexing.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ContentHash(String);

impl ContentHash {
    /// Creates a validated [`ContentHash`] from a 64-character hexadecimal string.
    ///
    /// Uppercase hexadecimal digits are normalized to lowercase.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidContentHash`] if `raw` does not contain exactly
    /// 64 ASCII hexadecimal characters.
    ///
    /// # Examples
    ///
    /// ```
    /// use agrag_core::ContentHash;
    ///
    /// let digest = "a".repeat(64);
    /// let hash = ContentHash::parse(&digest).expect("valid sha256 hex");
    /// assert_eq!(hash.as_str(), digest);
    /// ```
    pub fn parse(raw: &str) -> Result<Self, CoreError> {
        let trimmed = raw.trim();
        if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(CoreError::InvalidContentHash {
                hash: raw.to_owned(),
            });
        }
        Ok(Self(trimmed.to_ascii_lowercase()))
    }

    /// Returns the canonical lowercase hex digest.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Canonical, cross-platform relative path of a note inside an Obsidian vault.
///
/// Paths always use `/` separators regardless of operating system, contain no leading
/// `./` or `/`, and forbid parent directory traversal (`..`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct VaultPath(String);

impl VaultPath {
    /// Normalizes and validates a vault-relative path string.
    ///
    /// Backslashes (`\`) are converted to forward slashes (`/`), redundant `./`
    /// segments and duplicate slashes are stripped, and empty, absolute, or
    /// parent-traversing (`..`) paths are rejected.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidVaultPath`] if `raw` is empty, absolute (Unix
    /// leading `/` or Windows drive prefix like `C:\`), or contains `..` segments.
    ///
    /// # Examples
    ///
    /// ```
    /// use agrag_core::VaultPath;
    ///
    /// let path = VaultPath::new(r"Campaign\Sessions\Session 01.md").expect("valid path");
    /// assert_eq!(path.as_str(), "Campaign/Sessions/Session 01.md");
    /// assert_eq!(path.file_stem(), "Session 01");
    /// ```
    pub fn new(raw: &str) -> Result<Self, CoreError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CoreError::InvalidVaultPath {
                path: raw.to_owned(),
                reason: "path cannot be empty".to_owned(),
            });
        }

        let unified = trimmed.replace('\\', "/");
        if unified.starts_with('/') || has_windows_drive_prefix(&unified) {
            return Err(CoreError::InvalidVaultPath {
                path: raw.to_owned(),
                reason: "path must be relative to the vault root".to_owned(),
            });
        }

        let mut normalized_parts = Vec::new();
        for segment in unified.split('/') {
            match segment {
                "" | "." => {}
                ".." => {
                    return Err(CoreError::InvalidVaultPath {
                        path: raw.to_owned(),
                        reason: "parent directory traversal ('..') is not allowed".to_owned(),
                    });
                }
                part => normalized_parts.push(part),
            }
        }

        if normalized_parts.is_empty() {
            return Err(CoreError::InvalidVaultPath {
                path: raw.to_owned(),
                reason: "path resolves to empty after normalization".to_owned(),
            });
        }

        Ok(Self(normalized_parts.join("/")))
    }

    /// Creates a [`VaultPath`] from a relative [`Path`].
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidVaultPath`] if `path` contains non-UTF-8 characters
    /// or fails [`VaultPath::new`] validation.
    pub fn from_relative_path(path: &Path) -> Result<Self, CoreError> {
        let as_str = path.to_str().ok_or_else(|| CoreError::InvalidVaultPath {
            path: path.display().to_string(),
            reason: "path contains non-UTF-8 characters".to_owned(),
        })?;
        Self::new(as_str)
    }

    /// Returns the normalized canonical path string using `/` separators.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Extracts the filename stem (without the last extension), falling back to `"no_title"`.
    #[must_use]
    pub fn file_stem(&self) -> &str {
        let file_name = self.0.rsplit('/').next().unwrap_or(&self.0);
        match file_name.rfind('.') {
            Some(dot_idx) if dot_idx > 0 => &file_name[..dot_idx],
            _ => {
                if file_name.is_empty() {
                    "no_title"
                } else {
                    file_name
                }
            }
        }
    }
}

impl fmt::Display for VaultPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

const fn has_windows_drive_prefix(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_id_and_chunk_id_roundtrip_and_display_underlying_uuid() {
        let raw = Uuid::new_v4();
        let note_id = NoteId::from_uuid(raw);
        let chunk_id = ChunkId::from_uuid(raw);

        assert_eq!(note_id.as_uuid(), raw);
        assert_eq!(note_id.to_string(), raw.to_string());
        assert_eq!(chunk_id.as_uuid(), raw);
        assert_eq!(chunk_id.to_string(), raw.to_string());
        assert_ne!(NoteId::default(), NoteId::default());
        assert_ne!(ChunkId::default(), ChunkId::default());
    }

    #[test]
    fn content_hash_accepts_64_hex_chars_and_lowercases_them() {
        let upper = "ABCDEF0123456789".repeat(4);
        let parsed = ContentHash::parse(&upper).unwrap();

        assert_eq!(parsed.as_str(), upper.to_ascii_lowercase());
        assert_eq!(parsed.to_string(), upper.to_ascii_lowercase());
    }

    #[test]
    fn content_hash_rejects_wrong_length_or_non_hex_characters() {
        assert!(matches!(
            ContentHash::parse("deadbeef"),
            Err(CoreError::InvalidContentHash { .. })
        ));

        let invalid_chars = format!("{}z", "a".repeat(63));
        assert!(matches!(
            ContentHash::parse(&invalid_chars),
            Err(CoreError::InvalidContentHash { .. })
        ));
    }

    #[test]
    fn vault_path_normalizes_windows_separators_and_redundant_dots() {
        let path = VaultPath::new(r".\Folder\\Sub\.\Nota Café.md").unwrap();

        assert_eq!(path.as_str(), "Folder/Sub/Nota Café.md");
        assert_eq!(path.to_string(), "Folder/Sub/Nota Café.md");
        assert_eq!(path.file_stem(), "Nota Café");
    }

    #[test]
    fn vault_path_handles_hidden_and_extensionless_filenames_for_stem() {
        let extensionless = VaultPath::new("notes/README").unwrap();
        assert_eq!(extensionless.file_stem(), "README");

        let dotfile = VaultPath::new("notes/.hidden").unwrap();
        assert_eq!(dotfile.file_stem(), ".hidden");

        let multi_dot = VaultPath::new("archive/book.v2.md").unwrap();
        assert_eq!(multi_dot.file_stem(), "book.v2");
    }

    #[test]
    fn vault_path_rejects_empty_dot_only_absolute_and_traversal_paths() {
        for invalid in [
            "",
            "   ",
            ".",
            "././",
            "/etc/passwd",
            r"\Windows\System32",
            r"C:\workspace\vault\note.md",
            "folder/../secret.md",
            "../outside.md",
        ] {
            assert!(
                matches!(
                    VaultPath::new(invalid),
                    Err(CoreError::InvalidVaultPath { .. })
                ),
                "expected '{invalid}' to be rejected"
            );
        }
    }

    #[test]
    fn vault_path_from_relative_std_path_succeeds_for_valid_utf8() {
        let p = Path::new("lore/npc.md");
        let vp = VaultPath::from_relative_path(p).unwrap();
        assert_eq!(vp.as_str(), "lore/npc.md");
    }
}
