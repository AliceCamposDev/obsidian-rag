//! Privacy-first LLM boundary (`SafeMode`), prompt templates, and provider adapters for **AGRAG**.

pub mod error;
pub mod privacy;
pub mod prompt;

pub use error::LlmError;
pub use privacy::PrivacyPolicy;
pub use prompt::{PromptRegistry, PromptTemplate};
