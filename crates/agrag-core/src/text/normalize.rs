//! Text normalization, tokenization, and static multilingual stopword filtering.

use std::collections::HashSet;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

/// Language profile controlling stopword removal during lexical indexing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopwordProfile {
    /// Filters common English stopwords.
    English,
    /// Filters common Portuguese stopwords.
    Portuguese,
    /// Filters both English and Portuguese stopwords (recommended for bilingual vaults).
    #[default]
    EnglishAndPortuguese,
    /// Disables stopword filtering completely.
    None,
}

/// Punctuation stripped during basic normalization.
const BASIC_PUNCTUATION: &[char] = &[',', '.', ';', '!', '?'];

/// Common English stopwords (Spark-compatible core set), compiled once per process.
static ENGLISH_STOPWORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    ]
    .into_iter()
    .collect()
});

/// Common Portuguese stopwords, compiled once per process.
static PORTUGUESE_STOPWORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "a", "ao", "aos", "aquela", "aquelas", "aquele", "aqueles", "aquilo", "as", "ate", "até",
        "com", "como", "da", "das", "de", "dela", "delas", "dele", "deles", "depois", "do", "dos",
        "e", "ela", "elas", "ele", "eles", "em", "entre", "era", "eram", "essa", "essas", "esse",
        "esses", "esta", "está", "estamos", "estao", "estão", "estas", "este", "estes", "eu",
        "foi", "fomos", "for", "foram", "ha", "há", "isso", "isto", "ja", "já", "lhe", "lhes",
        "mais", "mas", "me", "mesmo", "meu", "meus", "minha", "minhas", "muito", "na", "nao",
        "não", "nas", "nem", "no", "nos", "nós", "nossa", "nossas", "nosso", "nossos", "num",
        "numa", "o", "os", "ou", "para", "pela", "pelas", "pelo", "pelos", "por", "qual", "quando",
        "que", "quem", "se", "seja", "sem", "ser", "seu", "seus", "so", "só", "somos", "sao",
        "são", "sua", "suas", "tambem", "também", "te", "tem", "têm", "tenho", "ter", "teu",
        "teus", "tu", "tua", "tuas", "um", "uma", "umas", "uns", "voce", "você", "voces", "vocês",
    ]
    .into_iter()
    .collect()
});

/// Lowercases `text` and strips basic sentence punctuation (`, . ; ! ?`).
///
/// # Examples
///
/// ```
/// use agrag_core::normalize;
///
/// assert_eq!(normalize("Hello, World!"), "hello world");
/// ```
#[must_use]
pub fn normalize(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .filter(|ch| !BASIC_PUNCTUATION.contains(ch))
        .collect()
}

/// Normalizes `text` and splits it on Unicode whitespace boundaries.
///
/// # Examples
///
/// ```
/// use agrag_core::tokenize;
///
/// assert_eq!(tokenize("  Café, Rust!  "), vec!["café", "rust"]);
/// ```
#[must_use]
pub fn tokenize(text: &str) -> Vec<String> {
    normalize(text)
        .split_whitespace()
        .map(str::to_owned)
        .collect()
}

/// Removes English stopwords from `tokens` using case-insensitive matching while preserving
/// original token casing.
///
/// Prefer [`remove_stopwords_with_profile`] for multilingual vaults.
#[must_use]
pub fn remove_stopwords(tokens: &[String]) -> Vec<String> {
    remove_stopwords_with_profile(tokens, StopwordProfile::English)
}

/// Filters stopwords from `tokens` according to `profile`, preserving original casing.
///
/// # Examples
///
/// ```
/// use agrag_core::{StopwordProfile, remove_stopwords_with_profile};
///
/// let tokens = vec!["o".to_owned(), "dragão".to_owned(), "de".to_owned(), "fogo".to_owned()];
/// let filtered = remove_stopwords_with_profile(&tokens, StopwordProfile::Portuguese);
/// assert_eq!(filtered, vec!["dragão", "fogo"]);
/// ```
#[must_use]
pub fn remove_stopwords_with_profile(tokens: &[String], profile: StopwordProfile) -> Vec<String> {
    if profile == StopwordProfile::None {
        return tokens.to_vec();
    }

    tokens
        .iter()
        .filter(|token| !is_stopword(token, profile))
        .cloned()
        .collect()
}

fn is_stopword(token: &str, profile: StopwordProfile) -> bool {
    let lower = token.to_lowercase();
    match profile {
        StopwordProfile::English => ENGLISH_STOPWORDS.contains(lower.as_str()),
        StopwordProfile::Portuguese => PORTUGUESE_STOPWORDS.contains(lower.as_str()),
        StopwordProfile::EnglishAndPortuguese => {
            ENGLISH_STOPWORDS.contains(lower.as_str())
                || PORTUGUESE_STOPWORDS.contains(lower.as_str())
        }
        StopwordProfile::None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_strings(words: &[&str]) -> Vec<String> {
        words.iter().map(|w| (*w).to_owned()).collect()
    }

    #[test]
    fn normalize_empty_string_returns_empty() {
        assert_eq!(normalize(""), "");
    }

    #[test]
    fn normalize_converts_unicode_to_lowercase() {
        assert_eq!(normalize("Hello ÆSOP Café"), "hello æsop café");
    }

    #[test]
    fn normalize_removes_basic_punctuation() {
        assert_eq!(normalize("Hello, world."), "hello world");
        assert_eq!(normalize("a;b,c."), "abc");
        assert_eq!(normalize("Hello,; ??world.!"), "hello world");
    }

    #[test]
    fn tokenize_splits_simple_and_extra_whitespace_with_punctuation() {
        assert_eq!(tokenize("Hello world"), to_strings(&["hello", "world"]));
        assert_eq!(tokenize("Hello, world!"), to_strings(&["hello", "world"]));
        assert_eq!(
            tokenize("  Hello   world  "),
            to_strings(&["hello", "world"])
        );
        assert_eq!(tokenize("Hello,; world."), to_strings(&["hello", "world"]));
    }

    #[test]
    fn tokenize_preserves_non_ascii_characters() {
        assert_eq!(tokenize("café"), to_strings(&["café"]));
        assert_eq!(tokenize("Æsop"), to_strings(&["æsop"]));
        assert_eq!(
            tokenize("Ação e coração!"),
            to_strings(&["ação", "e", "coração"])
        );
    }

    #[test]
    fn remove_stopwords_filters_english_case_insensitively() {
        let tokens = to_strings(&["The", "Cat", "sat", "on", "the", "mat"]);
        assert_eq!(
            remove_stopwords(&tokens),
            to_strings(&["Cat", "sat", "mat"])
        );
    }

    #[test]
    fn remove_stopwords_handles_empty_and_no_matches() {
        assert!(remove_stopwords(&[]).is_empty());
        let tokens = to_strings(&["cat", "sat"]);
        assert_eq!(remove_stopwords(&tokens), tokens);
    }

    #[test]
    fn remove_stopwords_with_portuguese_profile_filters_pt_words() {
        let tokens = to_strings(&["O", "mago", "está", "na", "torre", "de", "marfim"]);
        let filtered = remove_stopwords_with_profile(&tokens, StopwordProfile::Portuguese);
        assert_eq!(filtered, to_strings(&["mago", "torre", "marfim"]));
    }

    #[test]
    fn remove_stopwords_with_combined_profile_filters_both_languages() {
        let tokens = to_strings(&["the", "dragão", "and", "para", "rust"]);
        let filtered =
            remove_stopwords_with_profile(&tokens, StopwordProfile::EnglishAndPortuguese);
        assert_eq!(filtered, to_strings(&["dragão", "rust"]));
    }

    #[test]
    fn remove_stopwords_with_none_profile_preserves_all_tokens() {
        let tokens = to_strings(&["the", "de", "and"]);
        let filtered = remove_stopwords_with_profile(&tokens, StopwordProfile::None);
        assert_eq!(filtered, tokens);
    }
}
