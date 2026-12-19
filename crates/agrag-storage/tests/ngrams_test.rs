//! Extensive tests for `NgramLexicalIndex` ranking, tie-breaking, Unicode snippets, and edge cases.

use agrag_core::ports::LexicalIndex;
use agrag_core::{Note, NoteMap, RawNote, SearchQuery, StopwordProfile, VaultPath};
use agrag_storage::{NgramLexicalIndex, StorageError, compute_content_hash};
use chrono::Utc;

fn add_note(map: &mut NoteMap, path: &str, content: &str, profile: StopwordProfile) {
    let now = Utc::now();
    if let (Ok(hash), Ok(vault_path)) = (compute_content_hash(content), VaultPath::new(path)) {
        let raw = RawNote::new(content.to_owned(), hash, now, now);
        let note = Note::from_raw(raw, vault_path, profile);
        map.add_note(note);
    }
}

#[test]
fn search_ranks_exact_phrase_match_above_scattered_single_term_matches() {
    let profile = StopwordProfile::English;
    let mut map = NoteMap::new();
    add_note(
        &mut map,
        "notes/bible.md",
        "Why do you kick at my sacrifice and at my offering in the temple",
        profile,
    );
    add_note(
        &mut map,
        "notes/other.md",
        "A random note mentioning sacrifice once without offering",
        profile,
    );
    add_note(
        &mut map,
        "notes/unrelated.md",
        "Cooking recipes and gardening tips",
        profile,
    );

    let index = NgramLexicalIndex::from_note_map_with_profile(&map, profile);
    assert_eq!(index.indexed_note_count(), 3);
    assert!(index.term_count() > 0);

    let query = SearchQuery::new("kick at my sacrifice and offering", 3).unwrap();
    let hits = index.search(&query).unwrap();

    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].rel_path.as_str(), "notes/bible.md");
    assert!(hits[0].score > hits[1].score);
    assert!((hits[0].breakdown.lexical - hits[0].score).abs() < f64::EPSILON);
}

#[test]
fn search_supports_single_word_portuguese_unicode_and_technical_terms() {
    let profile = StopwordProfile::EnglishAndPortuguese;
    let mut map = NoteMap::new();
    add_note(
        &mut map,
        "rpg/dragao.md",
        "O dragão ancião guarda a cidadela vulcânica com rust_1.98.",
        profile,
    );
    add_note(
        &mut map,
        "rpg/taverna.md",
        "A taverna fica na praça central.",
        profile,
    );

    let index = NgramLexicalIndex::from_note_map(&map);

    let pt_hits = index
        .search(&SearchQuery::new("dragão", 5).unwrap())
        .unwrap();
    assert_eq!(pt_hits.len(), 1);
    assert_eq!(pt_hits[0].title, "dragao");

    let tech_hits = index
        .search(&SearchQuery::new("rust_1.98", 5).unwrap())
        .unwrap();
    assert_eq!(tech_hits.len(), 1);
    assert_eq!(tech_hits[0].rel_path.as_str(), "rpg/dragao.md");
}

#[test]
fn search_falls_back_to_raw_tokens_when_query_contains_only_stopwords() {
    let mut map = NoteMap::new();
    add_note(
        &mut map,
        "notes/stop.md",
        "Nothing matches stopword-only query",
        StopwordProfile::English,
    );

    let index = NgramLexicalIndex::from_note_map_with_profile(&map, StopwordProfile::English);
    let hits = index
        .search(&SearchQuery::new("the and of", 5).unwrap())
        .unwrap();
    assert_eq!(hits, Vec::new());
}

#[test]
fn search_respects_top_k_and_breaks_ties_deterministically_by_path() {
    let profile = StopwordProfile::English;
    let mut map = NoteMap::new();
    add_note(&mut map, "z_note.md", "obsidian graph engine", profile);
    add_note(&mut map, "a_note.md", "obsidian graph engine", profile);
    add_note(&mut map, "m_note.md", "obsidian graph engine", profile);

    let index = NgramLexicalIndex::from_note_map_with_profile(&map, profile);
    let hits = index
        .search(&SearchQuery::new("obsidian graph", 2).unwrap())
        .unwrap();

    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].rel_path.as_str(), "a_note.md");
    assert_eq!(hits[1].rel_path.as_str(), "m_note.md");
}

#[test]
fn search_on_empty_index_and_long_multibyte_snippet_truncation_are_safe() {
    let empty = NgramLexicalIndex::from_note_map(&NoteMap::new());
    assert_eq!(empty.indexed_note_count(), 0);
    assert_eq!(empty.term_count(), 0);
    assert_eq!(
        empty
            .search(&SearchQuery::new("nonexistent", 5).unwrap())
            .unwrap(),
        Vec::new()
    );

    let mut map = NoteMap::new();
    let long_pt = "ação ".repeat(120);
    add_note(&mut map, "long.md", &long_pt, StopwordProfile::None);
    let index = NgramLexicalIndex::from_note_map_with_profile(&map, StopwordProfile::None);
    let hits = index.search(&SearchQuery::new("ação", 1).unwrap()).unwrap();

    assert_eq!(hits.len(), 1);
    assert!(hits[0].snippet.ends_with("..."));
    assert_eq!(hits[0].snippet.chars().count(), 243);
}

#[test]
fn storage_error_formats_io_diagnostics_clearly() {
    let io_err = StorageError::Io {
        path: std::path::PathBuf::from("index.db"),
        source: std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied"),
    };
    assert!(io_err.to_string().contains("index.db"));
    assert!(io_err.to_string().contains("denied"));
}
