//! Multilingual text normalization, tokenization, stopwords, and Obsidian link extraction.

mod links;
mod normalize;

pub use links::extract_wiki_links;
pub use normalize::{
    StopwordProfile, normalize, remove_stopwords, remove_stopwords_with_profile, tokenize,
};
