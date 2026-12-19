//! Extraction of Obsidian `[[wikilinks]]` and relative Markdown links.

use std::sync::LazyLock;

use percent_encoding::percent_decode_str;
use regex::Regex;

/// Compiled once per process; matches `[[target]]` without nested closing brackets.
static WIKI_LINK_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"\[\[([^\]]+)\]\]").ok());

/// Compiled once per process; matches `[label](target)` Markdown links.
static MARKDOWN_LINK_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"\[[^\]]+\]\(([^)]+)\)").ok());

/// Extracts internal Obsidian `[[wikilinks]]` and relative Markdown `[text](path)` link targets.
///
/// - Strips `#section` anchors and `|alias` display labels from wikilinks.
/// - Strips trailing `.md` extensions (case-insensitively).
/// - Decodes valid UTF-8 percent-encoding (e.g., `%20` -> space), preserving malformed sequences.
/// - Skips external URLs containing `://`.
///
/// # Examples
///
/// ```
/// use agrag_core::extract_wiki_links;
///
/// let content = "See [[Lore/City#Districts|Capital]] and [Map](./map.md).";
/// assert_eq!(extract_wiki_links(content), vec!["Lore/City", "./map"]);
/// ```
#[must_use]
pub fn extract_wiki_links(content: &str) -> Vec<String> {
    let mut links = Vec::new();

    if let Some(wiki_re) = WIKI_LINK_RE.as_ref() {
        for cap in wiki_re.captures_iter(content) {
            if let Some(raw_match) = cap.get(1) {
                let target = raw_match
                    .as_str()
                    .split(['#', '|'])
                    .next()
                    .unwrap_or(raw_match.as_str());
                if !target.trim().is_empty() {
                    links.push(clean_link_target(target));
                }
            }
        }
    }

    if let Some(md_re) = MARKDOWN_LINK_RE.as_ref() {
        for cap in md_re.captures_iter(content) {
            if let Some(raw_match) = cap.get(1) {
                let target = raw_match.as_str();
                if target.contains("://") || target.trim().is_empty() {
                    continue;
                }
                links.push(clean_link_target(target));
            }
        }
    }

    links
}

fn clean_link_target(target: &str) -> String {
    let without_ext = strip_md_extension(target);
    percent_decode_strict(without_ext)
}

fn strip_md_extension(target: &str) -> &str {
    if target.len() >= 3 && target[target.len() - 3..].eq_ignore_ascii_case(".md") {
        &target[..target.len() - 3]
    } else {
        target
    }
}

/// Decodes valid percent-encoded UTF-8 sequences; returns the original string unchanged
/// when any `%` sequence is incomplete, non-hex, or yields invalid UTF-8.
fn percent_decode_strict(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len()
                || !bytes[i + 1].is_ascii_hexdigit()
                || !bytes[i + 2].is_ascii_hexdigit()
            {
                return input.to_owned();
            }
            i += 3;
        } else {
            i += 1;
        }
    }

    percent_decode_str(input)
        .decode_utf8()
        .map_or_else(|_| input.to_owned(), std::borrow::Cow::into_owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wiki_links_simple_section_pipe_and_combined() {
        assert_eq!(extract_wiki_links("[[Page]]"), vec!["Page"]);
        assert_eq!(extract_wiki_links("[[Page#section]]"), vec!["Page"]);
        assert_eq!(extract_wiki_links("[[Page|display]]"), vec!["Page"]);
        assert_eq!(extract_wiki_links("[[Page#section|display]]"), vec!["Page"]);
    }

    #[test]
    fn wiki_links_strip_md_extension_and_decode_percent_encoding() {
        assert_eq!(extract_wiki_links("[[Page.md]]"), vec!["Page"]);
        assert_eq!(extract_wiki_links("[[Page.MD]]"), vec!["Page"]);
        assert_eq!(extract_wiki_links("[[Page%20Name]]"), vec!["Page Name"]);
        assert_eq!(extract_wiki_links("[[Page%ZZ]]"), vec!["Page%ZZ"]);
        assert_eq!(extract_wiki_links("[[Page%2]]"), vec!["Page%2"]);
    }

    #[test]
    fn markdown_links_extract_relative_and_skip_external_urls() {
        assert_eq!(extract_wiki_links("[text](Page)"), vec!["Page"]);
        assert_eq!(extract_wiki_links("[text](./sub/Page)"), vec!["./sub/Page"]);
        assert_eq!(extract_wiki_links("[text](Page.md)"), vec!["Page"]);
        assert_eq!(extract_wiki_links("[text](Page%20Name)"), vec!["Page Name"]);
        assert_eq!(extract_wiki_links("[text](Page%ZZ)"), vec!["Page%ZZ"]);
        assert!(extract_wiki_links("[text](https://example.com)").is_empty());
    }

    #[test]
    fn mixed_duplicate_empty_and_malformed_links_behave_predictably() {
        assert_eq!(
            extract_wiki_links("Start [[Wiki]] and [text](Markdown) end."),
            vec!["Wiki", "Markdown"]
        );
        assert_eq!(
            extract_wiki_links("[[Page]] [[Page]]"),
            vec!["Page", "Page"]
        );
        assert!(extract_wiki_links("Just plain text without brackets.").is_empty());
        assert!(extract_wiki_links("").is_empty());
        assert!(extract_wiki_links("[[Unclosed").is_empty());
        assert!(extract_wiki_links("[[#only-section]]").is_empty());
        assert!(extract_wiki_links("[text](   )").is_empty());
    }
}
