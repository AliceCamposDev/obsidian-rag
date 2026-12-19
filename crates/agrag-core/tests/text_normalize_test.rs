//! Extensive tests for multilingual normalization, tokenization, stopwords,
//! diacritics folding, and technical identifier preservation.

use agrag_core::{
    StopwordProfile, TextAnalyzer, TextAnalyzerConfig, normalize, remove_stopwords,
    remove_stopwords_with_profile, tokenize,
};

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

#[test]
fn normalize_handles_empty_whitespace_unicode_and_punctuation() {
    assert_eq!(normalize(""), "");
    assert_eq!(normalize("   \t\n "), "   \t\n ");
    assert_eq!(normalize("Hello"), "hello");
    assert_eq!(normalize("Hello ÆSOP Café"), "hello æsop café");
    assert_eq!(normalize("Hello, world."), "hello world");
    assert_eq!(normalize("a;b,c."), "abc");
    assert_eq!(normalize("Hello,; ??world.!"), "hello world");
    assert_eq!(normalize("Ação & Coração!"), "ação & coração");
}

#[test]
fn tokenize_handles_whitespace_punctuation_and_multilingual_scripts() {
    assert_eq!(tokenize(""), Vec::<String>::new());
    assert_eq!(tokenize("   \n\t   "), Vec::<String>::new());
    assert_eq!(tokenize(",.;!?"), Vec::<String>::new());
    assert_eq!(tokenize("Hello world"), strs(&["hello", "world"]));
    assert_eq!(tokenize("Hello, world!"), strs(&["hello", "world"]));
    assert_eq!(tokenize("  Hello   world  "), strs(&["hello", "world"]));
    assert_eq!(tokenize("Hello,; world."), strs(&["hello", "world"]));
    assert_eq!(tokenize("café"), strs(&["café"]));
    assert_eq!(tokenize("Æsop"), strs(&["æsop"]));
    assert_eq!(tokenize("Ação e coração!"), strs(&["ação", "e", "coração"]));
    assert_eq!(tokenize("🦀 Rust 日本語"), strs(&["🦀", "rust", "日本語"]));
}

#[test]
fn remove_stopwords_preserves_original_casing_and_handles_edge_cases() {
    assert_eq!(remove_stopwords(&[]), Vec::<String>::new());

    let no_stops = strs(&["cat", "sat"]);
    assert_eq!(remove_stopwords(&no_stops), no_stops);

    let mixed_case = strs(&["The", "Cat", "sat", "on", "THE", "mat"]);
    assert_eq!(remove_stopwords(&mixed_case), strs(&["Cat", "sat", "mat"]));
}

#[test]
fn remove_stopwords_with_profile_supports_all_language_profiles() {
    let sample = strs(&[
        "The", "dragão", "está", "na", "caverna", "and", "para", "Rust",
    ]);

    assert_eq!(
        remove_stopwords_with_profile(&sample, StopwordProfile::English),
        strs(&["dragão", "está", "na", "caverna", "para", "Rust"])
    );
    assert_eq!(
        remove_stopwords_with_profile(&sample, StopwordProfile::Portuguese),
        strs(&["The", "dragão", "caverna", "and", "Rust"])
    );
    assert_eq!(
        remove_stopwords_with_profile(&sample, StopwordProfile::EnglishAndPortuguese),
        strs(&["dragão", "caverna", "Rust"])
    );
    assert_eq!(
        remove_stopwords_with_profile(&sample, StopwordProfile::None),
        sample
    );
}

#[test]
fn analyzer_folds_all_portuguese_and_latin_diacritics_in_nfc_form() {
    let analyzer = TextAnalyzer::new(
        TextAnalyzerConfig::with_profile(StopwordProfile::Portuguese).with_fold_diacritics(true),
    );

    let input = "A ação do coração não está em falta; já temos até você, nós e órgãos públicos.";
    let tokens = analyzer.analyze(input);
    assert_eq!(
        tokens,
        strs(&["acao", "coracao", "falta", "temos", "orgaos", "publicos"])
    );
}

#[test]
fn analyzer_folds_extended_latin_diacritic_families_cleanly() {
    let analyzer = TextAnalyzer::new(
        TextAnalyzerConfig::with_profile(StopwordProfile::None).with_fold_diacritics(true),
    );

    assert_eq!(
        analyzer.normalize("ÁÀÂÃÄÅ Ç ÉÈÊË ÍÌÎÏ Ñ ÓÒÔÕÖØ ÚÙÛÜ ÝŸ"),
        "aaaaaa c eeee iiii n oooooo uuuu yy"
    );
}

#[test]
fn analyzer_folds_nfd_decomposed_combining_diacritics() {
    let analyzer = TextAnalyzer::new(
        TextAnalyzerConfig::with_profile(StopwordProfile::None).with_fold_diacritics(true),
    );

    let nfd = "ac\u{0327}a\u{0303}o corac\u{0327}a\u{0303}o e\u{0301} u\u{0308}ber";
    assert_eq!(analyzer.normalize(nfd), "acao coracao e uber");
}

#[test]
fn analyzer_preserves_portuguese_diacritics_when_folding_disabled() {
    let analyzer = TextAnalyzer::new(
        TextAnalyzerConfig::with_profile(StopwordProfile::Portuguese).with_fold_diacritics(false),
    );

    let tokens = analyzer.analyze("A ação do coração não está em falta!");
    assert_eq!(tokens, strs(&["ação", "coração", "falta"]));
}

#[test]
fn analyzer_preserves_diverse_technical_identifiers_and_strips_sentence_punctuation() {
    let analyzer = TextAnalyzer::new(
        TextAnalyzerConfig::with_profile(StopwordProfile::English)
            .with_preserve_technical_terms(true),
    );

    let input = "Use my_var, http-2, kebab-case-id, rust_1.98, v2.0, v1.2.3-rc1, C#, F#, (f32), \
                 c++, std::io::Error, 127.0.0.1, and 'quoted_token'!";
    let tokens = analyzer.analyze(input);

    assert_eq!(
        tokens,
        strs(&[
            "use",
            "my_var",
            "http-2",
            "kebab-case-id",
            "rust_1.98",
            "v2.0",
            "v1.2.3-rc1",
            "c#",
            "f#",
            "f32",
            "c++",
            "std::io::error",
            "127.0.0.1",
            "quoted_token",
        ])
    );
}

#[test]
fn analyzer_strips_internal_dots_when_technical_preservation_disabled() {
    let analyzer = TextAnalyzer::new(
        TextAnalyzerConfig::with_profile(StopwordProfile::None)
            .with_preserve_technical_terms(false),
    );

    assert_eq!(
        analyzer.tokenize("v2.0, rust_1.98!"),
        strs(&["v20", "rust_198"])
    );
    assert_eq!(analyzer.normalize("v2.0, Café!"), "v20 café");
}

#[test]
fn analyzer_handles_empty_punctuation_only_emojis_cyrillic_and_cjk_unicode() {
    let analyzer = TextAnalyzer::new(TextAnalyzerConfig::with_profile(
        StopwordProfile::EnglishAndPortuguese,
    ));

    assert_eq!(analyzer.analyze(""), Vec::<String>::new());
    assert_eq!(analyzer.analyze("   \t\r\n  "), Vec::<String>::new());
    assert_eq!(analyzer.analyze("...,;!?()[]\"':"), Vec::<String>::new());
    assert_eq!(analyzer.tokenize("..."), Vec::<String>::new());

    let multilingual = analyzer.analyze("🚀 Rust 日本語 Привет café!");
    assert_eq!(
        multilingual,
        strs(&["🚀", "rust", "日本語", "привет", "café"])
    );
}

#[test]
fn analyzer_handles_large_repetitive_input_without_overflow_or_panic() {
    let analyzer = TextAnalyzer::default();
    let large = "dragão rust_1.98 e ".repeat(2_000);
    let tokens = analyzer.analyze(&large);
    assert_eq!(tokens.len(), 4_000);
    assert_eq!(tokens[0], "dragão");
    assert_eq!(tokens[1], "rust_1.98");
}

#[test]
fn analyzer_config_supports_serde_roundtrip_and_inspection() {
    let cfg = TextAnalyzerConfig::with_profile(StopwordProfile::Portuguese)
        .with_fold_diacritics(true)
        .with_preserve_technical_terms(false);
    let json = serde_json::to_string(&cfg).unwrap();
    let restored: TextAnalyzerConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(restored, cfg);

    let analyzer = TextAnalyzer::new(restored);
    assert_eq!(analyzer.config(), &cfg);
}
