//! Prompt template registry compatible with `prompts/query_prompt.json`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::LlmError;

/// Placeholder token replaced with retrieved vault context during prompt rendering.
const CONTEXT_PLACEHOLDER: &str = "{context}";

/// Placeholder token replaced with the user's question during prompt rendering.
const QUERY_PLACEHOLDER: &str = "{query}";

/// A single named prompt template containing `{context}` and `{query}` placeholders.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptTemplate {
    /// Raw template string containing `{context}` and `{query}` markers.
    pub template: String,
}

impl PromptTemplate {
    /// Renders the template by substituting `{context}` and `{query}` placeholders.
    ///
    /// # Examples
    ///
    /// ```
    /// use agrag_llm::PromptTemplate;
    ///
    /// let tpl = PromptTemplate {
    ///     template: "CTX:{context}\nQ:{query}".to_owned(),
    /// };
    /// assert_eq!(tpl.render("note 1", "who?"), "CTX:note 1\nQ:who?");
    /// ```
    #[must_use]
    pub fn render(&self, context: &str, query: &str) -> String {
        self.template
            .replace(CONTEXT_PLACEHOLDER, context)
            .replace(QUERY_PLACEHOLDER, query)
    }
}

/// Collection of named [`PromptTemplate`] definitions loaded from JSON.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PromptRegistry {
    templates: BTreeMap<String, PromptTemplate>,
}

impl PromptRegistry {
    /// Parses a [`PromptRegistry`] from JSON matching `prompts/query_prompt.json`.
    ///
    /// Every template is validated to ensure it contains both `{context}` and `{query}`
    /// placeholders.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::InvalidPromptRegistry`] if JSON deserialization fails or if
    /// any template omits `{context}` or `{query}`.
    pub fn from_json_str(raw: &str) -> Result<Self, LlmError> {
        let templates: BTreeMap<String, PromptTemplate> =
            serde_json::from_str(raw).map_err(|err| LlmError::InvalidPromptRegistry {
                reason: err.to_string(),
            })?;

        for (name, tpl) in &templates {
            if !tpl.template.contains(CONTEXT_PLACEHOLDER)
                || !tpl.template.contains(QUERY_PLACEHOLDER)
            {
                return Err(LlmError::InvalidPromptRegistry {
                    reason: format!(
                        "template '{name}' must include both '{CONTEXT_PLACEHOLDER}' and '{QUERY_PLACEHOLDER}' placeholders"
                    ),
                });
            }
        }

        Ok(Self { templates })
    }

    /// Looks up a prompt template by name.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::PromptNotFound`] listing all available template names when
    /// `name` is absent.
    pub fn get(&self, name: &str) -> Result<&PromptTemplate, LlmError> {
        self.templates.get(name).ok_or_else(|| {
            let available = self
                .templates
                .keys()
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            LlmError::PromptNotFound {
                name: name.to_owned(),
                available,
            }
        })
    }

    /// Returns the number of registered templates.
    #[must_use]
    pub fn len(&self) -> usize {
        self.templates.len()
    }

    /// Returns `true` if no templates are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.templates.is_empty()
    }
}
