//! Pure domain models, Obsidian text analysis, and hexagonal ports for **AGRAG**.
//!
//! This crate intentionally has **zero** dependencies on filesystem I/O, databases,
//! HTTP clients, or CLI frameworks. All external interactions are abstracted behind
//! traits in [`ports`].

pub mod error;
pub mod model;
pub mod ports;
pub mod text;

pub use error::CoreError;
pub use model::{
    ChunkId, ContentChunk, ContentHash, Note, NoteId, NoteMap, RawNote, ScoreBreakdown, SearchHit,
    SearchQuery, VaultPath,
};
pub use text::{
    StopwordProfile, TextAnalyzer, TextAnalyzerConfig, extract_wiki_links, normalize,
    remove_stopwords, remove_stopwords_with_profile, tokenize,
};
