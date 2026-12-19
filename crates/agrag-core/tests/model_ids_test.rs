//! Extensive tests for domain identifier newtypes (`NoteId`, `ChunkId`, `ContentHash`, `VaultPath`).

use std::collections::HashSet;
use std::path::Path;

use agrag_core::{ChunkId, ContentHash, CoreError, NoteId, VaultPath};

#[test]
fn note_id_and_chunk_id_preserve_uuid_ordering_hashing_and_serde() {
    let raw = uuid::Uuid::new_v4();
    let note_id = NoteId::from_uuid(raw);
    let chunk_id = ChunkId::from_uuid(raw);

    assert_eq!(note_id.as_uuid(), raw);
    assert_eq!(note_id.to_string(), raw.to_string());
    assert_eq!(chunk_id.as_uuid(), raw);
    assert_eq!(chunk_id.to_string(), raw.to_string());

    let n1 = NoteId::default();
    let n2 = NoteId::new();
    assert_ne!(n1, n2);

    let mut set = HashSet::new();
    set.insert(note_id);
    assert!(set.contains(&NoteId::from_uuid(raw)));

    let json = serde_json::to_string(&note_id).unwrap();
    let decoded: NoteId = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, note_id);
}

#[test]
fn content_hash_normalizes_case_trims_whitespace_and_roundtrips_json() {
    let upper = "ABCDEF0123456789".repeat(4);
    let padded = format!("  {upper}\n");
    let parsed = ContentHash::parse(&padded).unwrap();

    assert_eq!(parsed.as_str(), upper.to_ascii_lowercase());
    assert_eq!(parsed.to_string(), upper.to_ascii_lowercase());

    let json = serde_json::to_string(&parsed).unwrap();
    let decoded: ContentHash = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, parsed);
}

#[test]
fn content_hash_rejects_invalid_lengths_and_non_hex_characters() {
    for bad in [
        "",
        "deadbeef",
        &"a".repeat(63),
        &"a".repeat(65),
        &format!("{}g", "0".repeat(63)),
        &format!("{}!", "f".repeat(63)),
    ] {
        assert!(
            matches!(
                ContentHash::parse(bad),
                Err(CoreError::InvalidContentHash { .. })
            ),
            "expected '{bad}' to fail ContentHash validation"
        );
    }
}

#[test]
fn vault_path_normalizes_cross_platform_separators_unicode_and_dots() {
    let win = VaultPath::new(r".\Campaign\\Sessões\.\Nota Café 🚀.md").unwrap();
    assert_eq!(win.as_str(), "Campaign/Sessões/Nota Café 🚀.md");
    assert_eq!(win.to_string(), "Campaign/Sessões/Nota Café 🚀.md");
    assert_eq!(win.file_stem(), "Nota Café 🚀");

    let mixed = VaultPath::new(r"a/b\c//d/./file.md").unwrap();
    assert_eq!(mixed.as_str(), "a/b/c/d/file.md");
    assert_eq!(mixed.file_stem(), "file");
}

#[test]
fn vault_path_handles_hidden_multi_dot_and_extensionless_stems() {
    assert_eq!(
        VaultPath::new("notes/README").unwrap().file_stem(),
        "README"
    );
    assert_eq!(
        VaultPath::new("notes/.hidden").unwrap().file_stem(),
        ".hidden"
    );
    assert_eq!(
        VaultPath::new("archive/book.v2.final.md")
            .unwrap()
            .file_stem(),
        "book.v2.final"
    );
}

#[test]
fn vault_path_rejects_empty_absolute_drive_prefixed_and_traversal_paths() {
    for invalid in [
        "",
        "   ",
        ".",
        "././",
        "/",
        "/etc/passwd",
        r"\Windows\System32",
        r"C:\workspace\vault\note.md",
        "D:/vault/note.md",
        "../outside.md",
        "folder/../secret.md",
        r"folder\..\secret.md",
    ] {
        assert!(
            matches!(
                VaultPath::new(invalid),
                Err(CoreError::InvalidVaultPath { .. })
            ),
            "expected '{invalid}' to be rejected"
        );
    }
}

#[test]
fn vault_path_from_relative_std_path_and_serde_roundtrip() {
    let vp = VaultPath::from_relative_path(Path::new("lore/npc.md")).unwrap();
    assert_eq!(vp.as_str(), "lore/npc.md");

    let json = serde_json::to_string(&vp).unwrap();
    let restored: VaultPath = serde_json::from_str(&json).unwrap();
    assert_eq!(restored, vp);
}
