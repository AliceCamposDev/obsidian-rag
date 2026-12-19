//! Extensive tests for `AgragConfig` TOML parsing, defaults, and domain/privacy validation.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use agrag_cli::config::AgragConfig;
use agrag_core::StopwordProfile;

static COUNTER: AtomicU64 = AtomicU64::new(0);

#[test]
fn example_toml_in_repository_parses_and_validates_cleanly() {
    let raw = include_str!("../../../agrag.example.toml");
    let cfg = AgragConfig::from_toml_str(raw).unwrap();

    assert_eq!(cfg.chunking.max_chars, 1500);
    assert_eq!(cfg.chunking.overlap_chars, 200);
    assert!(cfg.chunking.preserve_code_blocks);
    assert_eq!(cfg.retrieval.top_k, 5);
    assert_eq!(cfg.retrieval.top_k_pool, 15);
    assert!(!cfg.privacy.allow_external_providers);
    assert_eq!(
        cfg.general.language_profile,
        StopwordProfile::EnglishAndPortuguese
    );
}

#[test]
fn minimal_config_applies_all_sensible_defaults() {
    let minimal = r#"
[general]
vault_path = "./my-vault"
"#;
    let cfg = AgragConfig::from_toml_str(minimal).unwrap();

    assert_eq!(cfg.general.data_dir, PathBuf::from("./.agrag"));
    assert_eq!(cfg.embedding.endpoint, "http://localhost:11434");
    assert_eq!(cfg.query.endpoint, "http://localhost:11434");
    assert!(cfg.audit.enabled);
}

#[test]
fn config_from_file_reads_disk_and_errors_for_missing_file() {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("agrag_cfg_test_{}_{id}.toml", std::process::id()));
    fs::write(&path, include_str!("../../../agrag.example.toml")).unwrap();

    let cfg = AgragConfig::from_file(&path).unwrap();
    assert_eq!(cfg.retrieval.top_k, 5);
    let _ = fs::remove_file(&path);

    let missing = std::env::temp_dir().join("agrag_missing_cfg_999999.toml");
    assert!(AgragConfig::from_file(&missing).is_err());
}

#[test]
fn config_validation_rejects_invalid_chunking_retrieval_temperature_and_endpoints() {
    let cases = [
        "[general]\nvault_path = \"\"\n",
        "[general]\nvault_path = \"./v\"\n[chunking]\nmax_chars = 0\n",
        "[general]\nvault_path = \"./v\"\n[chunking]\nmax_chars = 500\noverlap_chars = 500\n",
        "[general]\nvault_path = \"./v\"\n[retrieval]\ntop_k = 0\n",
        "[general]\nvault_path = \"./v\"\n[retrieval]\ntop_k_pool = 2\ntop_k = 5\n",
        "[general]\nvault_path = \"./v\"\n[retrieval]\nlexical_weight = -0.1\n",
        "[general]\nvault_path = \"./v\"\n[retrieval]\nlexical_weight = 0.0\nsemantic_weight = 0.0\ngraph_weight = 0.0\n",
        "[general]\nvault_path = \"./v\"\n[query]\ntemperature = -0.5\n",
        "[general]\nvault_path = \"./v\"\n[embedding]\nendpoint = \"https://api.openai.com\"\n",
        "[general]\nvault_path = \"./v\"\n[query]\nendpoint = \"https://api.openai.com\"\n",
    ];

    for raw in cases {
        assert!(
            AgragConfig::from_toml_str(raw).is_err(),
            "expected invalid TOML to be rejected:\n{raw}"
        );
    }
}
