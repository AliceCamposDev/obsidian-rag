//! Text normalization, tokenization, and static multilingual stopword filtering.

use std::collections::HashSet;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

/// Configuration for [`TextAnalyzer`] controlling stopword filtering,
/// optional diacritics folding, and technical identifier preservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextAnalyzerConfig {
    /// Language profile used when filtering stopwords.
    pub stopword_profile: StopwordProfile,
    /// When `true`, folds Latin diacritics (e.g., `"ação"` -> `"acao"`).
    pub fold_diacritics: bool,
    /// When `true`, preserves technical identifiers such as `snake_case`, `kebab-case`,
    /// `v2.0`, `rust_1.98`, `c++`, and `c#`.
    pub preserve_technical_terms: bool,
}

impl Default for TextAnalyzerConfig {
    fn default() -> Self {
        Self::with_profile(StopwordProfile::default())
    }
}

impl TextAnalyzerConfig {
    /// Creates a configuration with the given [`StopwordProfile`] and default options.
    #[must_use]
    pub const fn with_profile(stopword_profile: StopwordProfile) -> Self {
        Self {
            stopword_profile,
            fold_diacritics: false,
            preserve_technical_terms: true,
        }
    }

    /// Enables or disables Latin diacritics folding.
    #[must_use]
    pub const fn with_fold_diacritics(mut self, fold_diacritics: bool) -> Self {
        self.fold_diacritics = fold_diacritics;
        self
    }

    /// Enables or disables preservation of technical identifiers.
    #[must_use]
    pub const fn with_preserve_technical_terms(mut self, preserve_technical_terms: bool) -> Self {
        self.preserve_technical_terms = preserve_technical_terms;
        self
    }
}

/// Punctuation stripped from token boundaries when technical term preservation is enabled.
const SURROUNDING_PUNCTUATION: &[char] =
    &[',', ';', '!', '?', '.', ':', '"', '\'', '(', ')', '[', ']'];

/// Configurable, allocation-conscious multilingual text analyzer.
///
/// Reuses static stopword tables without per-call `HashSet` allocations.
///
/// # Examples
///
/// ```
/// use agrag_core::{StopwordProfile, TextAnalyzer, TextAnalyzerConfig};
///
/// let analyzer = TextAnalyzer::new(
///     TextAnalyzerConfig::with_profile(StopwordProfile::Portuguese)
///         .with_fold_diacritics(true),
/// );
/// let tokens = analyzer.analyze("A ação do rust_1.98 não falha!");
/// assert_eq!(tokens, vec!["acao", "rust_1.98", "falha"]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TextAnalyzer {
    config: TextAnalyzerConfig,
}

impl TextAnalyzer {
    /// Creates a [`TextAnalyzer`] from the given [`TextAnalyzerConfig`].
    #[must_use]
    pub const fn new(config: TextAnalyzerConfig) -> Self {
        Self { config }
    }

    /// Returns the active [`TextAnalyzerConfig`].
    #[must_use]
    pub const fn config(&self) -> &TextAnalyzerConfig {
        &self.config
    }

    /// Normalizes `text` according to this analyzer's configuration.
    #[must_use]
    pub fn normalize(&self, text: &str) -> String {
        if self.config.preserve_technical_terms {
            self.tokenize(text).join(" ")
        } else {
            normalize_with_diacritics(text, self.config.fold_diacritics)
        }
    }

    /// Tokenizes `text` without removing stopwords.
    #[must_use]
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        if !self.config.preserve_technical_terms {
            return normalize_with_diacritics(text, self.config.fold_diacritics)
                .split_whitespace()
                .map(str::to_owned)
                .collect();
        }

        text.split_whitespace()
            .filter_map(|raw| {
                let trimmed = raw.trim_matches(SURROUNDING_PUNCTUATION);
                if trimmed.is_empty() {
                    return None;
                }
                let normalized = lowercase_and_fold(trimmed, self.config.fold_diacritics);
                let final_token = normalized.trim_matches(SURROUNDING_PUNCTUATION);
                if final_token.is_empty() {
                    None
                } else {
                    Some(final_token.to_owned())
                }
            })
            .collect()
    }

    /// Normalizes, tokenizes, and filters stopwords from `text`.
    #[must_use]
    pub fn analyze(&self, text: &str) -> Vec<String> {
        let tokens = self.tokenize(text);
        if self.config.stopword_profile == StopwordProfile::None {
            return tokens;
        }
        tokens
            .into_iter()
            .filter(|token| !is_stopword(token, self.config.stopword_profile))
            .collect()
    }
}

fn normalize_with_diacritics(text: &str, fold_diacritics: bool) -> String {
    let lowered = lowercase_and_fold(text, fold_diacritics);
    lowered
        .chars()
        .filter(|ch| !BASIC_PUNCTUATION.contains(ch))
        .collect()
}

fn lowercase_and_fold(text: &str, fold_diacritics: bool) -> String {
    let lowered = text.to_lowercase();
    if !fold_diacritics {
        return lowered;
    }

    lowered
        .chars()
        .filter(|ch| !is_combining_diacritic(*ch))
        .map(fold_latin_char)
        .collect()
}

const fn is_combining_diacritic(ch: char) -> bool {
    matches!(ch, '\u{0300}'..='\u{036F}')
}

const fn fold_latin_char(ch: char) -> char {
    match ch {
        'á' | 'à' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'ç' => 'c',
        'é' | 'è' | 'ê' | 'ë' => 'e',
        'í' | 'ì' | 'î' | 'ï' => 'i',
        'ñ' => 'n',
        'ó' | 'ò' | 'ô' | 'õ' | 'ö' | 'ø' => 'o',
        'ú' | 'ù' | 'û' | 'ü' => 'u',
        'ý' | 'ÿ' => 'y',
        other => other,
    }
}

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
