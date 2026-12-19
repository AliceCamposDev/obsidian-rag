//! Domain error definitions for `agrag-core`.

use thiserror::Error;

/// Errors produced by pure domain invariants and validation inside `agrag-core`.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CoreError {
    /// A vault-relative path was empty, absolute, or attempted directory traversal (`..`).
    #[error("invalid vault path '{path}': {reason}")]
    InvalidVaultPath {
        /// The raw path string that failed validation.
        path: String,
        /// Human-readable reason explaining why the path was rejected.
        reason: String,
    },

    /// A content hash did not match the expected 64-character lowercase hexadecimal SHA-256 format.
    #[error("invalid content hash '{hash}': expected 64 lowercase hexadecimal characters")]
    InvalidContentHash {
        /// The rejected hash value.
        hash: String,
    },

    /// A search query failed domain validation (for example, blank text or zero `top_k`).
    #[error("invalid search query: {reason}")]
    InvalidSearchQuery {
        /// Human-readable validation failure reason.
        reason: String,
    },
}
