//! Error definitions for `agrag-llm`.

use thiserror::Error;

/// Errors produced by privacy policy checks, prompt templates, or LLM adapters.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LlmError {
    /// A configured endpoint URL could not be parsed or uses a forbidden scheme.
    #[error("invalid endpoint URL '{endpoint}': {reason}")]
    InvalidEndpoint {
        /// Raw endpoint string that failed parsing.
        endpoint: String,
        /// Explanation of why the URL was rejected.
        reason: String,
    },

    /// Safe Mode blocked an outbound request to a non-local host without explicit opt-in.
    #[error(
        "privacy violation: endpoint '{endpoint}' targets host '{host}', which is blocked by Safe Mode"
    )]
    PrivacyViolation {
        /// Endpoint URL that attempted to leave localhost.
        endpoint: String,
        /// Resolved host extracted from the URL.
        host: String,
    },

    /// Prompt templates JSON could not be deserialized or was structurally invalid.
    #[error("invalid prompt registry JSON: {reason}")]
    InvalidPromptRegistry {
        /// Description of the parsing or validation failure.
        reason: String,
    },

    /// Requested prompt template name was not present in the registry.
    #[error("prompt template '{name}' not found (available: {available})")]
    PromptNotFound {
        /// Requested template identifier.
        name: String,
        /// Comma-separated list of available templates.
        available: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llm_error_display_messages_are_clear_and_specific() {
        let violation = LlmError::PrivacyViolation {
            endpoint: "https://api.example.com/v1".to_owned(),
            host: "api.example.com".to_owned(),
        };
        assert!(violation.to_string().contains("Safe Mode"));
        assert!(violation.to_string().contains("api.example.com"));

        let missing = LlmError::PromptNotFound {
            name: "unknown".to_owned(),
            available: "general, phi3-rpg-pt".to_owned(),
        };
        assert!(missing.to_string().contains("general, phi3-rpg-pt"));
    }
}
