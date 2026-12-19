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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_error_display_messages_include_actionable_context() {
        let path_err = CoreError::InvalidVaultPath {
            path: "../secret.md".to_owned(),
            reason: "parent directory traversal is forbidden".to_owned(),
        };
        assert_eq!(
            path_err.to_string(),
            "invalid vault path '../secret.md': parent directory traversal is forbidden"
        );

        let hash_err = CoreError::InvalidContentHash {
            hash: "abc".to_owned(),
        };
        assert_eq!(
            hash_err.to_string(),
            "invalid content hash 'abc': expected 64 lowercase hexadecimal characters"
        );

        let query_err = CoreError::InvalidSearchQuery {
            reason: "top_k must be greater than zero".to_owned(),
        };
        assert_eq!(
            query_err.to_string(),
            "invalid search query: top_k must be greater than zero"
        );
    }
}
