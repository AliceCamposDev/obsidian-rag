//! Extensive tests for `PromptRegistry` and `PromptTemplate`.

use agrag_llm::{LlmError, PromptRegistry, PromptTemplate};

#[test]
fn prompt_registry_loads_and_renders_all_workspace_templates() {
    let json = include_str!("../../../prompts/query_prompt.json");
    let registry = PromptRegistry::from_json_str(json).unwrap();

    assert_eq!(registry.len(), 4);
    assert!(!registry.is_empty());

    for name in [
        "mistral-vault-only",
        "phi3-vault-only",
        "general",
        "phi3-rpg-pt",
    ] {
        let tpl = registry.get(name).unwrap();
        let rendered = tpl.render("Dragão vermelho na caverna", "Onde está o dragão?");
        assert!(rendered.contains("Dragão vermelho na caverna"));
        assert!(rendered.contains("Onde está o dragão?"));
    }
}

#[test]
fn prompt_registry_rejects_malformed_json_and_missing_placeholders() {
    assert!(matches!(
        PromptRegistry::from_json_str("{invalid json"),
        Err(LlmError::InvalidPromptRegistry { .. })
    ));

    let missing_context = r#"{ "broken": { "template": "Only {query} here" } }"#;
    assert!(matches!(
        PromptRegistry::from_json_str(missing_context),
        Err(LlmError::InvalidPromptRegistry { .. })
    ));

    let missing_query = r#"{ "broken": { "template": "Only {context} here" } }"#;
    assert!(matches!(
        PromptRegistry::from_json_str(missing_query),
        Err(LlmError::InvalidPromptRegistry { .. })
    ));
}

#[test]
fn prompt_registry_returns_available_templates_when_lookup_misses() {
    let json = r#"{
        "alpha": { "template": "{context} {query}" },
        "beta": { "template": "{context} {query}" }
    }"#;
    let registry = PromptRegistry::from_json_str(json).unwrap();

    let err = registry.get("gamma").unwrap_err();
    assert_eq!(
        err,
        LlmError::PromptNotFound {
            name: "gamma".to_owned(),
            available: "alpha, beta".to_owned(),
        }
    );
}

#[test]
fn prompt_template_renders_repeated_placeholders_and_unicode_cleanly() {
    let tpl = PromptTemplate {
        template: "CTX1:{context}|CTX2:{context}|Q:{query}".to_owned(),
    };
    let rendered = tpl.render("Nota Café ☕", "Qual é o preço?");
    assert_eq!(
        rendered,
        "CTX1:Nota Café ☕|CTX2:Nota Café ☕|Q:Qual é o preço?"
    );
}
