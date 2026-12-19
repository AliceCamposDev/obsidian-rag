//! Extensive tests for Obsidian `[[wikilink]]` and relative Markdown link extraction.

use agrag_core::extract_wiki_links;

#[test]
fn extracts_simple_and_nested_wikilinks() {
    assert_eq!(extract_wiki_links("[[Page]]"), vec!["Page"]);
    assert_eq!(
        extract_wiki_links("[[Campaign/Lore/City of Brass]]"),
        vec!["Campaign/Lore/City of Brass"]
    );
    assert_eq!(
        extract_wiki_links("[[Anotações/Café & Pão]]"),
        vec!["Anotações/Café & Pão"]
    );
}

#[test]
fn strips_section_anchors_block_refs_and_display_aliases_from_wikilinks() {
    assert_eq!(extract_wiki_links("[[Page#section]]"), vec!["Page"]);
    assert_eq!(extract_wiki_links("[[Page#Sub#Deep]]"), vec!["Page"]);
    assert_eq!(extract_wiki_links("[[Page#^block-123]]"), vec!["Page"]);
    assert_eq!(extract_wiki_links("[[Page|display]]"), vec!["Page"]);
    assert_eq!(
        extract_wiki_links("[[Page#section|Custom Alias]]"),
        vec!["Page"]
    );
}

#[test]
fn strips_md_extension_case_insensitively_and_decodes_percent_encoding() {
    assert_eq!(extract_wiki_links("[[Page.md]]"), vec!["Page"]);
    assert_eq!(extract_wiki_links("[[Page.MD]]"), vec!["Page"]);
    assert_eq!(extract_wiki_links("[[Page.Md]]"), vec!["Page"]);
    assert_eq!(extract_wiki_links("[[Nota com í]]"), vec!["Nota com í"]);
    assert_eq!(extract_wiki_links("[[Café]]"), vec!["Café"]);
    assert_eq!(extract_wiki_links("[[Ação]]"), vec!["Ação"]);
    assert_eq!(extract_wiki_links("[[Page%20Name]]"), vec!["Page Name"]);
    assert_eq!(extract_wiki_links("[[A%C3%A7%C3%A3o.md]]"), vec!["Ação"]);
    assert_eq!(extract_wiki_links("[[Page%ZZ]]"), vec!["Page%ZZ"]);
    assert_eq!(extract_wiki_links("[[Page%2]]"), vec!["Page%2"]);
}

#[test]
fn extracts_relative_markdown_links_and_ignores_external_schemes() {
    assert_eq!(extract_wiki_links("[text](Page)"), vec!["Page"]);
    assert_eq!(extract_wiki_links("[text](./sub/Page)"), vec!["./sub/Page"]);
    assert_eq!(
        extract_wiki_links("[text](../parent/Note.md)"),
        vec!["../parent/Note"]
    );
    assert_eq!(extract_wiki_links("[text](Page.md)"), vec!["Page"]);
    assert_eq!(extract_wiki_links("[text](Page%20Name)"), vec!["Page Name"]);
    assert_eq!(extract_wiki_links("[text](Page%ZZ)"), vec!["Page%ZZ"]);

    assert_eq!(
        extract_wiki_links("[site](https://example.com)"),
        Vec::<String>::new()
    );
    assert_eq!(
        extract_wiki_links("[site](http://localhost:11434)"),
        Vec::<String>::new()
    );
    assert_eq!(
        extract_wiki_links("[file](ftp://files.local/doc.md)"),
        Vec::<String>::new()
    );
}

#[test]
fn handles_mixed_duplicate_multiline_and_malformed_links_safely() {
    let note = "\
# Sessão 01
Visitamos [[Taverna do Dragão|Taverna]] e consultamos [o mapa](./mapas/cidade.md).
Mais tarde voltamos à [[Taverna do Dragão]].
Vazio: [[]] e [txt](   ) e [[#only-section]].
Link quebrado: [[Unclosed
";
    assert_eq!(
        extract_wiki_links(note),
        vec!["Taverna do Dragão", "Taverna do Dragão", "./mapas/cidade",]
    );

    assert_eq!(extract_wiki_links(""), Vec::<String>::new());
    assert_eq!(
        extract_wiki_links("Plain text without any links."),
        Vec::<String>::new()
    );
    assert_eq!(
        extract_wiki_links("[[   ]] [lbl]() [[|alias]]"),
        Vec::<String>::new()
    );
}
