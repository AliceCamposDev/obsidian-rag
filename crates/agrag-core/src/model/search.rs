//! Domain models for search queries, explainable retrieval hits, and score breakdowns.

use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::model::{ChunkId, NoteId, VaultPath};

/// Validated search query passed into retrieval ports and use cases.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchQuery {
    text: String,
    top_k: usize,
}

impl SearchQuery {
    /// Creates a validated [`SearchQuery`].
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidSearchQuery`] if `text` is blank after trimming or
    /// if `top_k` is `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use agrag_core::SearchQuery;
    ///
    /// let query = SearchQuery::new("obsidian graph traversal", 5).expect("valid query");
    /// assert_eq!(query.text(), "obsidian graph traversal");
    /// assert_eq!(query.top_k(), 5);
    /// ```
    pub fn new(text: impl Into<String>, top_k: usize) -> Result<Self, CoreError> {
        let cleaned = text.into().trim().to_owned();
        if cleaned.is_empty() {
            return Err(CoreError::InvalidSearchQuery {
                reason: "query text cannot be empty".to_owned(),
            });
        }
        if top_k == 0 {
            return Err(CoreError::InvalidSearchQuery {
                reason: "top_k must be greater than zero".to_owned(),
            });
        }
        Ok(Self {
            text: cleaned,
            top_k,
        })
    }

    /// Returns the trimmed query string.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the maximum number of results requested.
    #[must_use]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }
}

/// Signal-by-signal breakdown explaining why a [`SearchHit`] was ranked where it was.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    /// Score contribution from lexical retrieval (BM25 / phrase / n-gram matching).
    pub lexical: f64,
    /// Score contribution from dense vector similarity search.
    pub semantic: f64,
    /// Score contribution from Obsidian graph neighborhood / backlink expansion.
    pub graph: f64,
    /// Score contribution from temporal recency weighting.
    pub temporal: f64,
    /// Optional score produced by a downstream reranker.
    pub rerank: Option<f64>,
}

/// A single explainable search result returned by a retrieval port.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// Identifier of the matching note.
    pub note_id: NoteId,
    /// Optional chunk identifier when matched at chunk granularity.
    pub chunk_id: Option<ChunkId>,
    /// Relative path of the matching note inside the vault.
    pub rel_path: VaultPath,
    /// Display title of the matching note.
    pub title: String,
    /// Matched snippet or content preview.
    pub snippet: String,
    /// Final combined ranking score (higher is more relevant).
    pub score: f64,
    /// Detailed breakdown across retrieval signals.
    pub breakdown: ScoreBreakdown,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_query_trims_whitespace_and_preserves_top_k() {
        let q = SearchQuery::new("  campanha rpg  ", 3).unwrap();
        assert_eq!(q.text(), "campanha rpg");
        assert_eq!(q.top_k(), 3);
    }

    #[test]
    fn search_query_rejects_blank_text_and_zero_top_k() {
        assert!(matches!(
            SearchQuery::new("   ", 5),
            Err(CoreError::InvalidSearchQuery { .. })
        ));
        assert!(matches!(
            SearchQuery::new("valid query", 0),
            Err(CoreError::InvalidSearchQuery { .. })
        ));
    }

    #[test]
    fn score_breakdown_defaults_to_zeroed_signals() {
        let breakdown = ScoreBreakdown::default();
        assert!((breakdown.lexical - 0.0).abs() < f64::EPSILON);
        assert!((breakdown.semantic - 0.0).abs() < f64::EPSILON);
        assert!((breakdown.graph - 0.0).abs() < f64::EPSILON);
        assert!((breakdown.temporal - 0.0).abs() < f64::EPSILON);
        assert!(breakdown.rerank.is_none());
    }
}
