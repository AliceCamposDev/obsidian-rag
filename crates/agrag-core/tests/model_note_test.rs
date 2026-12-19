//! Extensive tests for `RawNote`, `Note`, `ContentChunk`, and `NoteMap`.

use agrag_core::{ContentHash, Note, NoteMap, RawNote, StopwordProfile, VaultPath};
use chrono::Utc;

fn sample_hash(fill: &str) -> Result<ContentHash, agrag_core::CoreError> {
    ContentHash::parse(&fill.repeat(64))
}

#[test]
fn note_from_raw_extracts_title_links_technical_keywords_and_portuguese_terms() {
    let now = Utc::now();
    let content = "O herói visitou [[Taverna#Balcão|A Taverna]] e [Guilda](factions/guild.md) \
                   usando rust_1.98 e v2.0.";
    let raw = RawNote::new(content.to_owned(), sample_hash("a").unwrap(), now, now);
    let path = VaultPath::new("campaign/Capítulo 01.md").unwrap();

    let note = Note::from_raw(raw, path.clone(), StopwordProfile::EnglishAndPortuguese);

    assert_eq!(note.title, "Capítulo 01");
    assert_eq!(note.rel_path, path);
    assert_eq!(note.raw_link_targets, vec!["Taverna", "factions/guild"]);
    assert_eq!(note.tags, Vec::<String>::new());
    assert_eq!(note.wiki_links.len(), 0);
    assert_eq!(note.back_links.len(), 0);
    assert_eq!(note.raw_note.size_bytes, content.len());
    assert_eq!(note.chunks.len(), 1);

    let chunk = note.chunks.values().next().unwrap();
    assert!(chunk.keywords.contains(&"herói".to_owned()));
    assert!(chunk.keywords.contains(&"rust_1.98".to_owned()));
    assert!(chunk.keywords.contains(&"v2.0".to_owned()));
    assert!(!chunk.keywords.contains(&"o".to_owned()));
    assert!(!chunk.keywords.contains(&"e".to_owned()));
}

#[test]
fn note_from_raw_handles_empty_and_whitespace_only_content_without_chunks() {
    let now = Utc::now();
    for blank in ["", "   \n\t\r\n  "] {
        let raw = RawNote::new(blank.to_owned(), sample_hash("b").unwrap(), now, now);
        let note = Note::from_raw(
            raw,
            VaultPath::new("blank.md").unwrap(),
            StopwordProfile::EnglishAndPortuguese,
        );
        assert_eq!(note.chunks.len(), 0);
        assert_eq!(note.raw_link_targets, Vec::<String>::new());
    }
}

#[test]
fn note_map_supports_crud_replacement_iteration_and_serde_roundtrip() {
    let now = Utc::now();
    let mut map = NoteMap::default();
    assert!(map.is_empty());
    assert_eq!(map.len(), 0);
    assert_eq!(map.version(), NoteMap::CURRENT_VERSION);

    let note1 = Note::from_raw(
        RawNote::new("First note".to_owned(), sample_hash("1").unwrap(), now, now),
        VaultPath::new("n1.md").unwrap(),
        StopwordProfile::English,
    );
    let note2 = Note::from_raw(
        RawNote::new(
            "Second note".to_owned(),
            sample_hash("2").unwrap(),
            now,
            now,
        ),
        VaultPath::new("n2.md").unwrap(),
        StopwordProfile::Portuguese,
    );

    let id1 = note1.note_id;
    assert!(map.add_note(note1.clone()));
    assert!(!map.add_note(note1));
    assert!(map.add_note(note2));

    assert_eq!(map.len(), 2);
    assert!(!map.is_empty());
    assert_eq!(map.get(id1).map(|n| n.title.as_str()), Some("n1"));
    assert_eq!(map.iter().count(), 2);
    assert_eq!(map.values().count(), 2);

    let json = serde_json::to_string(&map).unwrap();
    let restored: NoteMap = serde_json::from_str(&json).unwrap();
    assert_eq!(restored, map);
}
