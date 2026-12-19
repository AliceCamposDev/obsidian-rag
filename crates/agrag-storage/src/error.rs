//! Error definitions for `agrag-storage`.

use std::path::PathBuf;

use agrag_core::CoreError;
use thiserror::Error;

/// Errors produced by filesystem and persistence adapters in `agrag-storage`.
#[derive(Debug, Error)]
pub enum StorageError {
    /// The configured vault root path does not exist on disk.
    #[error("vault path does not exist: {}", path.display())]
    VaultNotFound {
        /// The missing path.
        path: PathBuf,
    },

    /// The configured vault path exists but points to a file instead of a directory.
    #[error("vault path is not a directory: {}", path.display())]
    NotADirectory {
        /// The non-directory path.
        path: PathBuf,
    },

    /// A domain path or hash invariant failed during storage adaptation.
    #[error("core domain error: {0}")]
    Core(#[from] CoreError),

    /// Fatal I/O failure while reading or writing storage files.
    #[error("storage I/O error at {}: {source}", path.display())]
    Io {
        /// Path associated with the I/O failure.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },
}
