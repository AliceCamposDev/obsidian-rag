//! Hexagonal architecture ports (traits) defining external I/O boundaries.
//!
//! Concrete implementations live in `agrag-storage` and `agrag-llm`.

use crate::model::{NoteMap, SearchHit, SearchQuery, VaultPath};

/// Non-fatal diagnostic emitted while scanning or parsing a vault.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaultLoadWarning {
    /// Vault-relative path (or raw display path) of the file that caused the warning.
    pub path: String,
    /// Reason the file was skipped or partially parsed.
    pub message: String,
}

/// Result of reading a vault, containing all successfully loaded notes plus any skipped files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaultLoadOutcome {
    /// Parsed notes loaded from the vault.
    pub note_map: NoteMap,
    /// Non-fatal warnings (e.g., unreadable files or invalid UTF-8) that did not abort loading.
    pub warnings: Vec<VaultLoadWarning>,
}

/// Port for reading Markdown notes from an Obsidian vault source.
pub trait VaultReader {
    /// Adapter-specific error returned for fatal vault loading failures.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Loads all eligible notes from the configured vault.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` if the vault root does not exist, is not accessible,
    /// or fails a fatal I/O precondition.
    fn load_vault(&self) -> Result<VaultLoadOutcome, Self::Error>;
}

/// Port for executing lexical search (BM25 / n-grams / exact phrase matching).
pub trait LexicalIndex {
    /// Adapter-specific error type.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Executes a validated [`SearchQuery`] and returns hits ordered from most to least relevant.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` if the underlying index cannot execute the query.
    fn search(&self, query: &SearchQuery) -> Result<Vec<SearchHit>, Self::Error>;
}

/// Structured audit record emitted for every answered query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditEntry {
    /// Session identifier grouping related conversation turns.
    pub session_id: String,
    /// User question submitted to AGRAG.
    pub query: String,
    /// Relative vault paths of notes cited in the response.
    pub cited_paths: Vec<VaultPath>,
    /// Final answer returned to the user.
    pub answer: String,
}

/// Port for recording transparent, auditable interaction logs.
pub trait AuditLogger {
    /// Adapter-specific error type.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Appends a single [`AuditEntry`] to the audit sink.
    ///
    /// # Errors
    ///
    /// Returns `Self::Error` if the audit record cannot be durably persisted.
    fn log_interaction(&self, entry: &AuditEntry) -> Result<(), Self::Error>;
}
