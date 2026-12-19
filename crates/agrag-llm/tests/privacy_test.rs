//! Extensive tests for `PrivacyPolicy` (Safe Mode) and `LlmError`.

use agrag_llm::{LlmError, PrivacyPolicy};

#[test]
fn safe_mode_allows_all_standard_loopback_endpoints() {
    let policy = PrivacyPolicy::safe_mode();
    assert!(!policy.allow_external_providers);
    assert_eq!(policy.allowed_hosts, Vec::<String>::new());

    for local in [
        "http://localhost:11434",
        "http://LOCALHOST:11434/api/generate",
        "http://127.0.0.1:11434/api/embeddings",
        "http://127.0.0.42:8080",
        "http://[::1]:11434",
        "https://127.0.0.1:8443/v1",
    ] {
        assert!(
            policy.validate_endpoint(local).is_ok(),
            "expected loopback endpoint '{local}' to be allowed"
        );
    }
}

#[test]
fn safe_mode_blocks_external_lan_wildcard_and_spoofed_localhost_hosts() {
    let policy = PrivacyPolicy::safe_mode();

    for external in [
        "https://api.openai.com/v1",
        "https://api.anthropic.com/v1/messages",
        "http://192.168.1.50:11434",
        "http://10.0.0.5:11434",
        "http://localhost.evil.com:11434",
        "http://evil-localhost.com:11434",
        "http://0.0.0.0:11434",
        "http://[2001:db8::1]:11434",
    ] {
        let err = policy.validate_endpoint(external).unwrap_err();
        assert!(
            matches!(err, LlmError::PrivacyViolation { .. }),
            "expected '{external}' to be blocked by Safe Mode"
        );
        assert!(err.to_string().contains("Safe Mode"));
    }
}

#[test]
fn external_provider_opt_in_only_permits_explicitly_listed_hosts() {
    let policy = PrivacyPolicy {
        allow_external_providers: true,
        allowed_hosts: vec![
            "  ollama.internal.lan  ".to_owned(),
            "192.168.1.10".to_owned(),
            String::new(),
        ],
    };

    assert!(
        policy
            .validate_endpoint("http://OLLAMA.INTERNAL.LAN:11434")
            .is_ok()
    );
    assert!(
        policy
            .validate_endpoint("http://192.168.1.10:11434")
            .is_ok()
    );
    assert!(matches!(
        policy.validate_endpoint("https://unlisted.example.com"),
        Err(LlmError::PrivacyViolation { .. })
    ));
}

#[test]
fn policy_rejects_malformed_urls_and_unsupported_schemes() {
    let policy = PrivacyPolicy::safe_mode();

    for bad in [
        "",
        "not-a-url",
        "file:///etc/passwd",
        "ftp://localhost:21",
        "ws://localhost:11434",
        "javascript:alert(1)",
    ] {
        assert!(
            matches!(
                policy.validate_endpoint(bad),
                Err(LlmError::InvalidEndpoint { .. })
            ),
            "expected '{bad}' to return InvalidEndpoint"
        );
    }
}
