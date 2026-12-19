//! Domain entities representing Obsidian notes, chunks, and in-memory vault maps.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::model::{ChunkId, ContentHash, NoteId, VaultPath};
use crate::text::{StopwordProfile, extract_wiki_links, remove_stopwords_with_profile, tokenize};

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

    let tokens = tokenize(content);
    let keywords = remove_stopwords_with_profile(&tokens, profile);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_hash() -> ContentHash {
        ContentHash::parse(&"a".repeat(64)).unwrap()
    }

    #[test]
    fn note_from_raw_extracts_title_links_and_keywords() {
        let now = Utc::now();
        let raw = RawNote::new(
            "The hero visits [[Tavern#Bar|The Rusty Anchor]] and [Guild](factions/guild.md)."
                .to_owned(),
            sample_hash(),
            now,
            now,
        );
        let path = VaultPath::new("campaign/Chapter 01.md").unwrap();

        let note = Note::from_raw(raw, path.clone(), StopwordProfile::English);

        assert_eq!(note.title, "Chapter 01");
        assert_eq!(note.rel_path, path);
        assert_eq!(note.raw_link_targets, vec!["Tavern", "factions/guild"]);
        assert!(note.tags.is_empty());
        assert_eq!(note.chunks.len(), 1);

        let chunk = note.chunks.values().next().unwrap();
        assert!(chunk.keywords.contains(&"hero".to_owned()));
        assert!(chunk.keywords.contains(&"visits".to_owned()));
        assert!(!chunk.keywords.contains(&"the".to_owned()));
    }

    #[test]
    fn note_from_raw_with_whitespace_only_content_creates_zero_chunks() {
        let now = Utc::now();
        let raw = RawNote::new("   \n\t  ".to_owned(), sample_hash(), now, now);
        let path = VaultPath::new("empty.md").unwrap();

        let note = Note::from_raw(raw, path, StopwordProfile::EnglishAndPortuguese);

        assert!(note.chunks.is_empty());
        assert!(note.raw_link_targets.is_empty());
    }

    #[test]
    fn note_map_tracks_insertion_lookup_count_and_version() {
        let now = Utc::now();
        let mut map = NoteMap::default();
        assert!(map.is_empty());
        assert_eq!(map.version(), NoteMap::CURRENT_VERSION);

        let raw = RawNote::new("Rust TDD guide".to_owned(), sample_hash(), now, now);
        let note = Note::from_raw(
            raw,
            VaultPath::new("rust/tdd.md").unwrap(),
            StopwordProfile::English,
        );
        let id = note.note_id;

        assert!(map.add_note(note.clone()));
        assert!(!map.add_note(note));
        assert_eq!(map.len(), 1);
        assert!(!map.is_empty());
        assert_eq!(map.get(id).map(|n| n.title.as_str()), Some("tdd"));
        assert_eq!(map.iter().count(), 1);
        assert_eq!(map.values().count(), 1);
    }
}
