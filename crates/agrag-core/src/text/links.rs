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
    let bytes = target.as_bytes();
    if bytes.len() >= 3 && bytes[bytes.len() - 3..].eq_ignore_ascii_case(b".md") {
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
