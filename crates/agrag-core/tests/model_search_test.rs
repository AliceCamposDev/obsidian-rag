//! Extensive tests for `SearchQuery`, `ScoreBreakdown`, `SearchHit`, and `CoreError`.

use agrag_core::{CoreError, NoteId, ScoreBreakdown, SearchHit, SearchQuery, VaultPath};

#[test]
fn search_query_trims_whitespace_and_preserves_unicode() {
    let q = SearchQuery::new("  campanha dragão 5e  \n", 10).unwrap();
    assert_eq!(q.text(), "campanha dragão 5e");
    assert_eq!(q.top_k(), 10);

    let json = serde_json::to_string(&q).unwrap();
    let restored: SearchQuery = serde_json::from_str(&json).unwrap();
    assert_eq!(restored, q);
}

#[test]
fn search_query_rejects_empty_whitespace_only_and_zero_top_k() {
    for blank in ["", "   ", "\t\n\r"] {
        assert!(matches!(
            SearchQuery::new(blank, 5),
            Err(CoreError::InvalidSearchQuery { .. })
        ));
    }

    assert!(matches!(
        SearchQuery::new("valid query", 0),
        Err(CoreError::InvalidSearchQuery { .. })
    ));
}

#[test]
fn score_breakdown_and_search_hit_support_serialization_and_defaults() {
    let defaults = ScoreBreakdown::default();
    assert!((defaults.lexical - 0.0).abs() < f64::EPSILON);
    assert!((defaults.semantic - 0.0).abs() < f64::EPSILON);
    assert!((defaults.graph - 0.0).abs() < f64::EPSILON);
    assert!((defaults.temporal - 0.0).abs() < f64::EPSILON);
    assert!(defaults.rerank.is_none());

    let hit = SearchHit {
        note_id: NoteId::new(),
        chunk_id: None,
        rel_path: VaultPath::new("lore/city.md").unwrap(),
        title: "city".to_owned(),
        snippet: "A cidade antiga...".to_owned(),
        score: 0.92,
        breakdown: ScoreBreakdown {
            lexical: 0.5,
            semantic: 0.3,
            graph: 0.12,
            temporal: 0.0,
            rerank: Some(0.95),
        },
    };

    let json = serde_json::to_string(&hit).unwrap();
    let restored: SearchHit = serde_json::from_str(&json).unwrap();
    assert_eq!(restored, hit);
}

#[test]
fn core_error_variants_format_informative_display_messages() {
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
