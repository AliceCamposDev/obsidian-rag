//! Core domain models, strongly typed identifiers, and search projections.

mod ids;
mod note;
mod search;

pub use ids::{ChunkId, ContentHash, NoteId, VaultPath};
pub use note::{ContentChunk, Note, NoteMap, RawNote};
pub use search::{ScoreBreakdown, SearchHit, SearchQuery};
