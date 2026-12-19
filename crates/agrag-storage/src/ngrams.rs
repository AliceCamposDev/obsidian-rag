//! Persistent in-memory n-gram and phrase lexical index (refactored from `ngrams_search`).
//!
//! Unlike the original prototype, the inverted index is constructed **once** from a
//! borrowed [`NoteMap`] without cloning notes, handles single-word and multi-word queries,
//! breaks ties deterministically, and returns structured [`SearchHit`] results instead of
//! printing directly to stdout.

use std::cmp::Ordering;
use std::collections::HashMap;

use agrag_core::ports::LexicalIndex;
use agrag_core::{
    NoteId, NoteMap, ScoreBreakdown, SearchHit, SearchQuery, StopwordProfile, VaultPath,
    remove_stopwords_with_profile, tokenize,
};

use crate::error::StorageError;

/// Maximum n-gram phrase window length indexed per note.
const MAX_NGRAM_LEN: usize = 4;

/// Maximum characters included in each returned snippet preview.
const SNIPPET_MAX_CHARS: usize = 240;

#[derive(Debug, Clone)]
struct IndexedNoteMeta {
    rel_path: VaultPath,
    title: String,
    snippet: String,
}

/// Inverted n-gram phrase index built once over a [`NoteMap`] and queried repeatedly.
#[derive(Debug, Clone)]
pub struct NgramLexicalIndex {
    postings: HashMap<String, HashMap<NoteId, usize>>,
    notes: HashMap<NoteId, IndexedNoteMeta>,
    profile: StopwordProfile,
}

impl NgramLexicalIndex {
    /// Builds an [`NgramLexicalIndex`] by borrowing `note_map` (zero deep clones of notes).
    ///
    /// Uses [`StopwordProfile::EnglishAndPortuguese`] by default.
    #[must_use]
    pub fn from_note_map(note_map: &NoteMap) -> Self {
        Self::from_note_map_with_profile(note_map, StopwordProfile::default())
    }

    /// Builds an [`NgramLexicalIndex`] with an explicit [`StopwordProfile`].
    #[must_use]
    pub fn from_note_map_with_profile(note_map: &NoteMap, profile: StopwordProfile) -> Self {
        let mut postings: HashMap<String, HashMap<NoteId, usize>> = HashMap::new();
        let mut notes: HashMap<NoteId, IndexedNoteMeta> = HashMap::with_capacity(note_map.len());

        for (note_id, note) in note_map.iter() {
            notes.insert(
                note_id,
                IndexedNoteMeta {
                    rel_path: note.rel_path.clone(),
                    title: note.title.clone(),
                    snippet: build_snippet(&note.raw_note.raw_content, SNIPPET_MAX_CHARS),
                },
            );

            let tokens: Vec<&str> = note
                .chunks
                .values()
                .flat_map(|chunk| chunk.keywords.iter().map(String::as_str))
                .collect();

            for phrase in extract_ngrams(&tokens) {
                *postings
                    .entry(phrase)
                    .or_default()
                    .entry(note_id)
                    .or_insert(0) += 1;
            }
        }

        Self {
            postings,
            notes,
            profile,
        }
    }

    /// Returns the number of indexed notes.
    #[must_use]
    pub fn indexed_note_count(&self) -> usize {
        self.notes.len()
    }

    /// Returns the number of distinct n-gram phrases stored in the inverted index.
    #[must_use]
    pub fn term_count(&self) -> usize {
        self.postings.len()
    }
}

impl LexicalIndex for NgramLexicalIndex {
    type Error = StorageError;

    fn search(&self, query: &SearchQuery) -> Result<Vec<SearchHit>, Self::Error> {
        let raw_tokens = tokenize(query.text());
        let filtered_tokens = remove_stopwords_with_profile(&raw_tokens, self.profile);
        let active_tokens = if filtered_tokens.is_empty() {
            &raw_tokens
        } else {
            &filtered_tokens
        };

        let token_refs: Vec<&str> = active_tokens.iter().map(String::as_str).collect();
        let query_ngrams = extract_ngrams(&token_refs);

        let mut scores: HashMap<NoteId, f64> = HashMap::new();
        for phrase in query_ngrams {
            let phrase_word_count = phrase.split_whitespace().count();
            // Multi-word exact phrases carry quadratically stronger signal than single terms.
            let phrase_boost = u32::try_from(phrase_word_count.saturating_mul(phrase_word_count))
                .map_or(16.0, f64::from);

            if let Some(doc_freqs) = self.postings.get(&phrase) {
                for (&note_id, &count) in doc_freqs {
                    let tf = u32::try_from(count).map_or_else(|_| f64::from(u32::MAX), f64::from);
                    let score_entry = scores.entry(note_id).or_insert(0.0);
                    *score_entry = tf.mul_add(phrase_boost, *score_entry);
                }
            }
        }

        let mut hits: Vec<SearchHit> = scores
            .into_iter()
            .filter_map(|(note_id, lexical_score)| {
                let meta = self.notes.get(&note_id)?;
                Some(SearchHit {
                    note_id,
                    chunk_id: None,
                    rel_path: meta.rel_path.clone(),
                    title: meta.title.clone(),
                    snippet: meta.snippet.clone(),
                    score: lexical_score,
                    breakdown: ScoreBreakdown {
                        lexical: lexical_score,
                        ..ScoreBreakdown::default()
                    },
                })
            })
            .collect();

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.rel_path.cmp(&b.rel_path))
        });

        hits.truncate(query.top_k());
        Ok(hits)
    }
}

/// Extracts contiguous n-grams of length `1..=MAX_NGRAM_LEN` from `tokens`.
fn extract_ngrams(tokens: &[&str]) -> Vec<String> {
    let mut phrases = Vec::new();
    for start in 0..tokens.len() {
        let max_end = (start + MAX_NGRAM_LEN).min(tokens.len());
        for end in (start + 1)..=max_end {
            phrases.push(tokens[start..end].join(" "));
        }
    }
    phrases
}

/// Safely truncates `content` to at most `max_chars` Unicode scalar values without panicking
/// on multibyte UTF-8 characters.
fn build_snippet(content: &str, max_chars: usize) -> String {
    let collapsed = content.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = collapsed.chars();
    let preview: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{preview}...")
    } else {
        preview
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_content_hash;
    use agrag_core::{Note, RawNote};
    use chrono::Utc;

    fn add_sample_note(map: &mut NoteMap, path: &str, content: &str, profile: StopwordProfile) {
        let now = Utc::now();
        let hash = compute_content_hash(content).unwrap();
        let raw = RawNote::new(content.to_owned(), hash, now, now);
        let note = Note::from_raw(raw, VaultPath::new(path).unwrap(), profile);
        map.add_note(note);
    }

    #[test]
    fn search_ranks_exact_phrase_match_above_partial_token_match() {
        let profile = StopwordProfile::English;
        let mut map = NoteMap::new();
        add_sample_note(
            &mut map,
            "notes/bible.md",
            "Why do you kick at my sacrifice and at my offering in the temple",
            profile,
        );
        add_sample_note(
            &mut map,
            "notes/other.md",
            "A random note mentioning sacrifice once without offering",
            profile,
        );

        let index = NgramLexicalIndex::from_note_map_with_profile(&map, profile);
        assert_eq!(index.indexed_note_count(), 2);
        assert!(index.term_count() > 0);

        let query = SearchQuery::new("kick at my sacrifice and offering", 2).unwrap();
        let hits = index.search(&query).unwrap();

        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].rel_path.as_str(), "notes/bible.md");
        assert!(hits[0].score > hits[1].score);
        assert!((hits[0].breakdown.lexical - hits[0].score).abs() < f64::EPSILON);
    }

    #[test]
    fn search_supports_single_word_queries_and_portuguese_unicode() {
        let profile = StopwordProfile::EnglishAndPortuguese;
        let mut map = NoteMap::new();
        add_sample_note(
            &mut map,
            "rpg/dragao.md",
            "O dragão ancião guarda a cidadela vulcânica.",
            profile,
        );
        add_sample_note(
            &mut map,
            "rpg/taverna.md",
            "A taverna fica na praça central.",
            profile,
        );

        let index = NgramLexicalIndex::from_note_map(&map);
        let query = SearchQuery::new("dragão", 5).unwrap();
        let hits = index.search(&query).unwrap();

        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].title, "dragao");
    }

    #[test]
    fn search_respects_top_k_and_breaks_ties_deterministically_by_path() {
        let profile = StopwordProfile::English;
        let mut map = NoteMap::new();
        add_sample_note(&mut map, "z_note.md", "obsidian graph engine", profile);
        add_sample_note(&mut map, "a_note.md", "obsidian graph engine", profile);
        add_sample_note(&mut map, "m_note.md", "obsidian graph engine", profile);

        let index = NgramLexicalIndex::from_note_map_with_profile(&map, profile);
        let query = SearchQuery::new("obsidian graph", 2).unwrap();
        let hits = index.search(&query).unwrap();

        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].rel_path.as_str(), "a_note.md");
        assert_eq!(hits[1].rel_path.as_str(), "m_note.md");
    }

    #[test]
    fn search_on_empty_index_or_unmatched_query_returns_empty_vec() {
        let empty = NgramLexicalIndex::from_note_map(&NoteMap::new());
        let query = SearchQuery::new("nonexistent term", 5).unwrap();
        assert!(empty.search(&query).unwrap().is_empty());
    }

    #[test]
    fn build_snippet_truncates_multibyte_unicode_cleanly_with_ellipsis() {
        let long_pt = "ação ".repeat(80);
        let snippet = build_snippet(&long_pt, 20);
        assert!(snippet.ends_with("..."));
        assert_eq!(snippet.chars().count(), 23);
    }
}
