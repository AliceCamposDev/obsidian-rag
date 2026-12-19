//! Strongly typed TOML configuration and schema validation for **AGRAG**.

use std::fs;
use std::path::{Path, PathBuf};

use agrag_core::StopwordProfile;
use agrag_llm::PrivacyPolicy;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

/// Root configuration loaded from `agrag.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgragConfig {
    /// Vault path, local index directory, and language settings.
    pub general: GeneralConfig,
    /// Network privacy guardrails (Safe Mode enabled by default).
    #[serde(default)]
    pub privacy: PrivacyPolicy,
    /// Markdown chunking parameters.
    #[serde(default)]
    pub chunking: ChunkingConfig,
    /// Hybrid retrieval weighting and top-k limits.
    #[serde(default)]
    pub retrieval: RetrievalConfig,
    /// Embedding model and local endpoint settings.
    #[serde(default)]
    pub embedding: EmbeddingConfig,
    /// Generation model, prompt template, and sampling settings.
    #[serde(default)]
    pub query: QueryConfig,
    /// Auditable interaction logging settings.
    #[serde(default)]
    pub audit: AuditConfig,
}

/// Vault location and global indexing behavior.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneralConfig {
    /// Path to the Obsidian vault directory on disk.
    pub vault_path: PathBuf,
    /// Directory where AGRAG stores its SQLite database, indices, and logs.
    #[serde(default = "default_data_dir")]
    pub data_dir: PathBuf,
    /// Stopword language profile applied during lexical preprocessing.
    #[serde(default)]
    pub language_profile: StopwordProfile,
    /// Directory names ignored while scanning the vault.
    #[serde(default = "default_ignored_dirs")]
    pub ignored_dirs: Vec<String>,
}

/// Hierarchical Markdown chunking configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkingConfig {
    /// Maximum characters per chunk.
    #[serde(default = "default_max_chars")]
    pub max_chars: usize,
    /// Character overlap between consecutive chunks in the same section.
    #[serde(default = "default_overlap_chars")]
    pub overlap_chars: usize,
    /// Keep fenced code blocks intact whenever they fit within `max_chars`.
    #[serde(default = "default_true")]
    pub preserve_code_blocks: bool,
}

impl Default for ChunkingConfig {
    fn default() -> Self {
        Self {
            max_chars: default_max_chars(),
            overlap_chars: default_overlap_chars(),
            preserve_code_blocks: true,
        }
    }
}

/// Hybrid retrieval ranking and graph-expansion settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalConfig {
    /// Candidate pool size fetched from each retrieval signal before fusion.
    #[serde(default = "default_top_k_pool")]
    pub top_k_pool: usize,
    /// Final number of hits returned to the caller or LLM prompt.
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    /// Weight applied to lexical (BM25/phrase) scores.
    #[serde(default = "default_lexical_weight")]
    pub lexical_weight: f64,
    /// Weight applied to dense vector similarity scores.
    #[serde(default = "default_semantic_weight")]
    pub semantic_weight: f64,
    /// Weight applied to Obsidian graph neighborhood expansion.
    #[serde(default = "default_graph_weight")]
    pub graph_weight: f64,
    /// Maximum hops traversed in the note graph during expansion.
    #[serde(default = "default_graph_max_hops")]
    pub graph_max_hops: usize,
    /// Minimum score threshold below which guardrails decline to fabricate an answer.
    #[serde(default = "default_min_score_threshold")]
    pub min_score_threshold: f64,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            top_k_pool: default_top_k_pool(),
            top_k: default_top_k(),
            lexical_weight: default_lexical_weight(),
            semantic_weight: default_semantic_weight(),
            graph_weight: default_graph_weight(),
            graph_max_hops: default_graph_max_hops(),
            min_score_threshold: default_min_score_threshold(),
        }
    }
}

/// Embedding endpoint and model settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingConfig {
    /// Base URL for the embedding server (defaults to local Ollama).
    #[serde(default = "default_ollama_endpoint")]
    pub endpoint: String,
    /// Embedding model identifier.
    #[serde(default = "default_embedding_model")]
    pub model: String,
    /// HTTP timeout in seconds.
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            endpoint: default_ollama_endpoint(),
            model: default_embedding_model(),
            timeout_secs: default_timeout_secs(),
        }
    }
}

/// LLM generation model, prompt template, and decoding parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryConfig {
    /// Base URL for the LLM generation server (defaults to local Ollama).
    #[serde(default = "default_ollama_endpoint")]
    pub endpoint: String,
    /// Generation model identifier.
    #[serde(default = "default_query_model")]
    pub model: String,
    /// Named prompt template inside `prompts_file`.
    #[serde(default = "default_prompt_template")]
    pub prompt_template: String,
    /// Path to JSON prompt registry file.
    #[serde(default = "default_prompts_file")]
    pub prompts_file: PathBuf,
    /// Path to JSON blacklist guardrails file.
    #[serde(default = "default_blacklist_file")]
    pub blacklist_file: PathBuf,
    /// Sampling temperature (`>= 0.0`).
    #[serde(default)]
    pub temperature: f64,
    /// Nucleus sampling `top_p`.
    #[serde(default = "default_top_p")]
    pub top_p: f64,
    /// Top-K token sampling cap.
    #[serde(default = "default_sampling_top_k")]
    pub top_k: usize,
    /// Repetition penalty.
    #[serde(default = "default_repeat_penalty")]
    pub repeat_penalty: f64,
    /// Maximum context characters injected into a prompt.
    #[serde(default = "default_max_context_chars")]
    pub max_context_chars: usize,
}

impl Default for QueryConfig {
    fn default() -> Self {
        Self {
            endpoint: default_ollama_endpoint(),
            model: default_query_model(),
            prompt_template: default_prompt_template(),
            prompts_file: default_prompts_file(),
            blacklist_file: default_blacklist_file(),
            temperature: 0.0,
            top_p: default_top_p(),
            top_k: default_sampling_top_k(),
            repeat_penalty: default_repeat_penalty(),
            max_context_chars: default_max_context_chars(),
        }
    }
}

/// Audit logging configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditConfig {
    /// Whether structured JSONL audit logging is enabled.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Destination path for append-only JSONL audit records.
    #[serde(default = "default_audit_log_path")]
    pub log_path: PathBuf,
}

impl Default for AuditConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            log_path: default_audit_log_path(),
        }
    }
}

impl AgragConfig {
    /// Parses and validates an [`AgragConfig`] from a TOML string.
    ///
    /// # Errors
    ///
    /// Returns an error if the TOML syntax is invalid or if [`AgragConfig::validate`] fails.
    pub fn from_toml_str(raw: &str) -> Result<Self> {
        let config: Self = toml::from_str(raw).context("failed to parse TOML configuration")?;
        config.validate()?;
        Ok(config)
    }

    /// Loads, parses, and validates an [`AgragConfig`] from a file on disk.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, parsed, or validated.
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path)
            .with_context(|| format!("failed to read config file {}", path.display()))?;
        Self::from_toml_str(&content)
    }

    /// Validates all domain and privacy invariants on this configuration.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error for invalid chunk sizes, retrieval weights, sampling
    /// parameters, or endpoints blocked by [`PrivacyPolicy`].
    pub fn validate(&self) -> Result<()> {
        if self.general.vault_path.as_os_str().is_empty() {
            bail!("general.vault_path cannot be empty");
        }
        if self.chunking.max_chars == 0 {
            bail!("chunking.max_chars must be greater than zero");
        }
        if self.chunking.overlap_chars >= self.chunking.max_chars {
            bail!(
                "chunking.overlap_chars ({}) must be strictly less than chunking.max_chars ({})",
                self.chunking.overlap_chars,
                self.chunking.max_chars
            );
        }
        if self.retrieval.top_k == 0 {
            bail!("retrieval.top_k must be greater than zero");
        }
        if self.retrieval.top_k_pool < self.retrieval.top_k {
            bail!(
                "retrieval.top_k_pool ({}) must be greater than or equal to retrieval.top_k ({})",
                self.retrieval.top_k_pool,
                self.retrieval.top_k
            );
        }
        let weights = [
            self.retrieval.lexical_weight,
            self.retrieval.semantic_weight,
            self.retrieval.graph_weight,
        ];
        if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            bail!("retrieval weights must be finite and non-negative");
        }
        if weights.iter().sum::<f64>() <= 0.0 {
            bail!("sum of retrieval weights must be greater than zero");
        }
        if !self.query.temperature.is_finite() || self.query.temperature < 0.0 {
            bail!("query.temperature must be finite and non-negative");
        }

        self.privacy
            .validate_endpoint(&self.embedding.endpoint)
            .context("embedding.endpoint failed privacy policy validation")?;
        self.privacy
            .validate_endpoint(&self.query.endpoint)
            .context("query.endpoint failed privacy policy validation")?;

        Ok(())
    }
}

fn default_data_dir() -> PathBuf {
    PathBuf::from("./.agrag")
}

fn default_ignored_dirs() -> Vec<String> {
    vec![
        ".obsidian".to_owned(),
        ".trash".to_owned(),
        ".git".to_owned(),
    ]
}

const fn default_max_chars() -> usize {
    1500
}

const fn default_overlap_chars() -> usize {
    200
}

const fn default_true() -> bool {
    true
}

const fn default_top_k_pool() -> usize {
    15
}

const fn default_top_k() -> usize {
    5
}

const fn default_lexical_weight() -> f64 {
    0.45
}

const fn default_semantic_weight() -> f64 {
    0.45
}

const fn default_graph_weight() -> f64 {
    0.10
}

const fn default_graph_max_hops() -> usize {
    2
}

const fn default_min_score_threshold() -> f64 {
    0.01
}

fn default_ollama_endpoint() -> String {
    "http://localhost:11434".to_owned()
}

fn default_embedding_model() -> String {
    "bge-m3:567m".to_owned()
}

const fn default_timeout_secs() -> u64 {
    60
}

fn default_query_model() -> String {
    "qwen3.5:9b".to_owned()
}

fn default_prompt_template() -> String {
    "general".to_owned()
}

fn default_prompts_file() -> PathBuf {
    PathBuf::from("./prompts/query_prompt.json")
}

fn default_blacklist_file() -> PathBuf {
    PathBuf::from("./prompts/black_list.json")
}

const fn default_top_p() -> f64 {
    0.9
}

const fn default_sampling_top_k() -> usize {
    40
}

const fn default_repeat_penalty() -> f64 {
    1.1
}

const fn default_max_context_chars() -> usize {
    12_000
}

fn default_audit_log_path() -> PathBuf {
    PathBuf::from("./.agrag/logs/audit.jsonl")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_toml_in_repository_parses_and_validates_cleanly() {
        let raw = include_str!("../../../agrag.example.toml");
        let cfg = AgragConfig::from_toml_str(raw).unwrap();

        assert_eq!(cfg.chunking.max_chars, 1500);
        assert_eq!(cfg.retrieval.top_k, 5);
        assert!(!cfg.privacy.allow_external_providers);
        assert_eq!(
            cfg.general.language_profile,
            StopwordProfile::EnglishAndPortuguese
        );
    }

    #[test]
    fn minimal_config_applies_sensible_defaults() {
        let minimal = r#"
[general]
vault_path = "./my-vault"
"#;
        let cfg = AgragConfig::from_toml_str(minimal).unwrap();

        assert_eq!(cfg.general.data_dir, PathBuf::from("./.agrag"));
        assert_eq!(cfg.embedding.endpoint, "http://localhost:11434");
        assert!(cfg.audit.enabled);
    }

    #[test]
    fn config_validation_rejects_invalid_chunk_overlap_and_weights() {
        let bad_overlap = r#"
[general]
vault_path = "./vault"

[chunking]
max_chars = 500
overlap_chars = 500
"#;
        assert!(AgragConfig::from_toml_str(bad_overlap).is_err());

        let zero_weights = r#"
[general]
vault_path = "./vault"

[retrieval]
lexical_weight = 0.0
semantic_weight = 0.0
graph_weight = 0.0
"#;
        assert!(AgragConfig::from_toml_str(zero_weights).is_err());

        let bad_pool = r#"
[general]
vault_path = "./vault"

[retrieval]
top_k_pool = 2
top_k = 5
"#;
        assert!(AgragConfig::from_toml_str(bad_pool).is_err());
    }

    #[test]
    fn config_validation_enforces_safe_mode_on_endpoints() {
        let external_blocked = r#"
[general]
vault_path = "./vault"

[query]
endpoint = "https://api.openai.com/v1"
"#;
        assert!(AgragConfig::from_toml_str(external_blocked).is_err());

        let bad_temp = r#"
[general]
vault_path = "./vault"

[query]
temperature = -0.5
"#;
        assert!(AgragConfig::from_toml_str(bad_temp).is_err());

        let empty_vault = r#"
[general]
vault_path = ""
"#;
        assert!(AgragConfig::from_toml_str(empty_vault).is_err());
    }
}
