//! Safe Mode privacy guard enforcing local-only network access by default.

use std::collections::HashSet;
use std::net::IpAddr;

use serde::{Deserialize, Serialize};
use url::{Host, Url};

use crate::error::LlmError;

/// Network privacy policy governing which model provider endpoints AGRAG may contact.
///
/// By default ([`PrivacyPolicy::safe_mode`]), **only loopback hosts** (`localhost`,
/// `127.0.0.1`, `[::1]`) are allowed. Contacting external providers requires both
/// `allow_external_providers = true` and listing the exact host in `allowed_hosts`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PrivacyPolicy {
    /// When `false` (default), all non-loopback endpoints are strictly rejected.
    pub allow_external_providers: bool,
    /// Explicit host allowlist checked when `allow_external_providers` is `true`.
    pub allowed_hosts: Vec<String>,
}

impl PrivacyPolicy {
    /// Constructs the default local-only Safe Mode policy.
    #[must_use]
    pub const fn safe_mode() -> Self {
        Self {
            allow_external_providers: false,
            allowed_hosts: Vec::new(),
        }
    }

    /// Validates `endpoint` against this [`PrivacyPolicy`] and returns the parsed [`Url`].
    ///
    /// # Errors
    ///
    /// - Returns [`LlmError::InvalidEndpoint`] if `endpoint` is not a valid `http`/`https` URL
    ///   with a non-empty host.
    /// - Returns [`LlmError::PrivacyViolation`] if the target host is not loopback and is not
    ///   explicitly allowed by this policy.
    ///
    /// # Examples
    ///
    /// ```
    /// use agrag_llm::PrivacyPolicy;
    ///
    /// let policy = PrivacyPolicy::safe_mode();
    /// assert!(policy.validate_endpoint("http://localhost:11434").is_ok());
    /// assert!(policy.validate_endpoint("https://api.openai.com").is_err());
    /// ```
    pub fn validate_endpoint(&self, endpoint: &str) -> Result<Url, LlmError> {
        let parsed = Url::parse(endpoint).map_err(|err| LlmError::InvalidEndpoint {
            endpoint: endpoint.to_owned(),
            reason: err.to_string(),
        })?;

        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(LlmError::InvalidEndpoint {
                endpoint: endpoint.to_owned(),
                reason: format!("unsupported URL scheme '{}'", parsed.scheme()),
            });
        }

        let Some(host) = parsed.host() else {
            return Err(LlmError::InvalidEndpoint {
                endpoint: endpoint.to_owned(),
                reason: "endpoint must specify a host".to_owned(),
            });
        };

        if is_loopback_host(&host) {
            return Ok(parsed);
        }

        let normalized_host = normalize_host(&host);
        if self.allow_external_providers {
            let allowlist: HashSet<String> = self
                .allowed_hosts
                .iter()
                .map(|entry| entry.trim().to_ascii_lowercase())
                .filter(|entry| !entry.is_empty())
                .collect();

            if allowlist.contains(&normalized_host) {
                return Ok(parsed);
            }
        }

        Err(LlmError::PrivacyViolation {
            endpoint: endpoint.to_owned(),
            host: normalized_host,
        })
    }
}

fn is_loopback_host(host: &Host<&str>) -> bool {
    match host {
        Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        Host::Ipv4(ip) => IpAddr::V4(*ip).is_loopback(),
        Host::Ipv6(ip) => IpAddr::V6(*ip).is_loopback(),
    }
}

fn normalize_host(host: &Host<&str>) -> String {
    match host {
        Host::Domain(domain) => domain.to_ascii_lowercase(),
        Host::Ipv4(ip) => ip.to_string(),
        Host::Ipv6(ip) => ip.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_mode_allows_standard_loopback_endpoints() {
        let policy = PrivacyPolicy::safe_mode();

        for local in [
            "http://localhost:11434",
            "http://LOCALHOST:11434/api/generate",
            "http://127.0.0.1:11434/api/embeddings",
            "http://[::1]:11434",
            "https://127.0.0.1:8443",
        ] {
            assert!(
                policy.validate_endpoint(local).is_ok(),
                "expected local endpoint '{local}' to be allowed"
            );
        }
    }

    #[test]
    fn safe_mode_blocks_external_lan_and_spoofed_localhost_domains() {
        let policy = PrivacyPolicy::safe_mode();

        for external in [
            "https://api.openai.com/v1",
            "http://192.168.1.50:11434",
            "http://localhost.evil.com:11434",
            "http://0.0.0.0:11434",
            "http://[2001:db8::1]:11434",
        ] {
            assert!(
                matches!(
                    policy.validate_endpoint(external),
                    Err(LlmError::PrivacyViolation { .. })
                ),
                "expected external endpoint '{external}' to be blocked"
            );
        }
    }

    #[test]
    fn external_provider_opt_in_only_allows_explicitly_listed_hosts() {
        let policy = PrivacyPolicy {
            allow_external_providers: true,
            allowed_hosts: vec!["ollama.internal.lan".to_owned(), "192.168.1.10".to_owned()],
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
    fn policy_rejects_malformed_urls_and_non_http_schemes() {
        let policy = PrivacyPolicy::safe_mode();

        for bad in ["not-a-url", "file:///etc/passwd", "ftp://localhost:21"] {
            assert!(
                matches!(
                    policy.validate_endpoint(bad),
                    Err(LlmError::InvalidEndpoint { .. })
                ),
                "expected invalid endpoint '{bad}' to return InvalidEndpoint"
            );
        }
    }
}
