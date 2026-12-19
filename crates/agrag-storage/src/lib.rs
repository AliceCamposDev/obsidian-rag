//! Local storage, filesystem vault ingestion, and lexical indexing adapters for **AGRAG**.

pub mod error;
pub mod fs_vault;
pub mod ngrams;

pub use error::StorageError;
pub use fs_vault::{FsVaultOptions, FsVaultReader, compute_content_hash};
pub use ngrams::NgramLexicalIndex;
