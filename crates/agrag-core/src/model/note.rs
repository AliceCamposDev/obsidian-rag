//! Domain entities representing Obsidian notes, chunks, and in-memory vault maps.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::model::{ChunkId, ContentHash, NoteId, VaultPath};
use crate::text::{StopwordProfile, TextAnalyzer, TextAnalyzerConfig, extract_wiki_links};

/// Raw, unparsed note payload read from a vault source.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawNote {
    /// Unique identifier for this raw snapshot.
    pub raw_id: Uuid,
    /// Full UTF-8 Markdown content of the note.
    pub raw_content: String,
    /// Content SHA-256 hash used to detect modifications across runs.
    pub content_hash: ContentHash,
    /// Creation timestamp reported by the underlying source.
    pub created_at: DateTime<Utc>,
    /// Last modification timestamp reported by the underlying source.
    pub modified_at: DateTime<Utc>,
    /// Size of `raw_content` in bytes.
    pub size_bytes: usize,
}

impl RawNote {
    /// Constructs a [`RawNote`] with `size_bytes` derived consistently from `raw_content`.
    #[must_use]
    pub fn new(
        raw_content: String,
        content_hash: ContentHash,
        created_at: DateTime<Utc>,
        modified_at: DateTime<Utc>,
    ) -> Self {
        let size_bytes = raw_content.len();
        Self {
            raw_id: Uuid::new_v4(),
            raw_content,
            content_hash,
            created_at,
            modified_at,
            size_bytes,
        }
    }
}

/// An indexable segment of a [`Note`] with preprocessed keywords.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentChunk {
    /// Unique chunk identifier.
    pub chunk_id: ChunkId,
    /// Filtered lexical keywords extracted from this chunk.
    pub keywords: Vec<String>,
    /// Heading hierarchy leading to this chunk (e.g., `["Campaign", "Factions"]`).
    pub heading_breadcrumb: Vec<String>,
    /// Raw text belonging to this chunk.
    pub content: String,
    /// Length of `content` in bytes.
    pub size_bytes: usize,
}

/// Parsed Obsidian note with metadata, chunks, links, and tags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Note {
    /// Unique identifier for this note.
    pub note_id: NoteId,
    /// Underlying raw note payload and timestamps.
    pub raw_note: RawNote,
    /// Chunks derived from the note content, keyed by [`ChunkId`].
    pub chunks: HashMap<ChunkId, ContentChunk>,
    /// Canonical relative path inside the Obsidian vault.
    pub rel_path: VaultPath,
    /// Display title (defaults to file stem until frontmatter title support in Phase 1).
    pub title: String,
    /// Resolved outgoing links to other notes in the vault graph.
    pub wiki_links: Vec<NoteId>,
    /// Resolved incoming backlinks from other notes in the vault graph.
    pub back_links: Vec<NoteId>,
    /// Tags extracted from frontmatter and inline `#tags`.
    pub tags: Vec<String>,
    /// Raw unresolved link targets extracted from note content.
    pub raw_link_targets: Vec<String>,
}

impl Note {
    /// Parses a [`RawNote`] into a structured [`Note`] using the given [`StopwordProfile`].
    ///
    /// Until Phase 2 introduces hierarchical Markdown chunking, this creates a single
    /// whole-note [`ContentChunk`] when the content is non-empty, preserving exact parity
    /// with the initial Rust prototype while eliminating redundant allocations and panics.
    #[must_use]
    pub fn from_raw(raw_note: RawNote, rel_path: VaultPath, profile: StopwordProfile) -> Self {
        let title = rel_path.file_stem().to_owned();
        let raw_link_targets = extract_wiki_links(&raw_note.raw_content);
        let chunks = build_initial_chunks(&raw_note.raw_content, profile);

        Self {
            note_id: NoteId::new(),
            raw_note,
            chunks,
            rel_path,
            title,
            wiki_links: Vec::new(),
            back_links: Vec::new(),
            tags: Vec::new(),
            raw_link_targets,
        }
    }
}

fn build_initial_chunks(content: &str, profile: StopwordProfile) -> HashMap<ChunkId, ContentChunk> {
    let mut chunks = HashMap::new();
    if content.trim().is_empty() {
        return chunks;
    }

    let analyzer = TextAnalyzer::new(TextAnalyzerConfig::with_profile(profile));
    let keywords = analyzer.analyze(content);
    let chunk_id = ChunkId::new();
    let chunk = ContentChunk {
        chunk_id,
        keywords,
        heading_breadcrumb: Vec::new(),
        content: content.to_owned(),
        size_bytes: content.len(),
    };
    chunks.insert(chunk_id, chunk);
    chunks
}

/// In-memory collection of parsed notes loaded from an Obsidian vault.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoteMap {
    notes: HashMap<NoteId, Note>,
    version: String,
}

impl NoteMap {
    /// Current schema version of [`NoteMap`].
    pub const CURRENT_VERSION: &'static str = "2.0";

    /// Creates an empty [`NoteMap`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            notes: HashMap::new(),
            version: Self::CURRENT_VERSION.to_owned(),
        }
    }

    /// Inserts or replaces a note in the map, returning `true` if the note was newly inserted.
    pub fn add_note(&mut self, note: Note) -> bool {
        self.notes.insert(note.note_id, note).is_none()
    }

    /// Retrieves a note by its [`NoteId`].
    #[must_use]
    pub fn get(&self, note_id: NoteId) -> Option<&Note> {
        self.notes.get(&note_id)
    }

    /// Returns the total number of notes stored in this map.
    #[must_use]
    pub fn len(&self) -> usize {
        self.notes.len()
    }

    /// Returns `true` if no notes have been added.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.notes.is_empty()
    }

    /// Returns the schema version string of this map.
    #[must_use]
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Iterates over all `(NoteId, &Note)` entries in the map.
    pub fn iter(&self) -> impl Iterator<Item = (NoteId, &Note)> {
        self.notes.iter().map(|(&id, note)| (id, note))
    }

    /// Iterates over all [`Note`] values in the map.
    pub fn values(&self) -> impl Iterator<Item = &Note> {
        self.notes.values()
    }
}

impl Default for NoteMap {
    fn default() -> Self {
        Self::new()
    }
}
