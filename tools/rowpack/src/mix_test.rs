use crate::layer::{donor_index, file_hash};
use crate::layer_test::{donor, noise};
use crate::mix::same_donor;
use serde_json::json;
use std::path::{Path, PathBuf};

/// Writes a donor under `root`. Returns path and hash.
fn pack(root: &Path) -> (PathBuf, String) {
    donor(root, noise(64, 1), noise(64, 2));
    let at = std::fs::canonicalize(root.join("donor")).unwrap();
    let hash = file_hash(&donor_index(&at, 3)).unwrap();
    (at, hash)
}

/// A moved donor matches, a changed donor does not.
#[test]
fn donor_by_content() {
    let dir = tessera_testkit::Scratch::new("rowpack-content");
    let (first, hash) = pack(&dir.join("a"));
    let (second, _) = pack(&dir.join("b"));
    let report = json!({"shared_donor": hash});
    assert!(same_donor(&report, &second, 3).is_ok());
    let index = donor_index(&first, 3);
    let mut bytes = std::fs::read(&index).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(&index, bytes).unwrap();
    let why = same_donor(&report, &first, 3).unwrap_err();
    assert!(why.contains("its shared expert is not from"), "{why}");
}

/// Reports written before the hash keep the path check.
#[test]
fn old_report_accepted() {
    let dir = tessera_testkit::Scratch::new("rowpack-old");
    let (at, _) = pack(&dir);
    let old = json!({"shared_from": at.display().to_string()});
    assert!(same_donor(&old, &at, 3).is_ok());
    let why = same_donor(&json!({"shared_from": "/somewhere/else"}), &at, 3).unwrap_err();
    assert!(why.contains("its shared expert is not from"), "{why}");
    let null = json!({"shared_donor": null, "shared_from": at.display().to_string()});
    assert!(same_donor(&null, &at, 3).is_err());
}
