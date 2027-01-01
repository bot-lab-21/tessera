use serde_json::{Value, json};
use sha2::Digest;
use std::fs;
use std::path::PathBuf;
use tessera_kv::Tag;
use tessera_kv::steering::{Mode, SteeringPlan};
use tessera_testkit::{steer_fixture, tools::sha256_hex as digest};

const ROW: [u8; 8] = [0, 0, 128, 63, 0, 0, 0, 0];

fn scratch(label: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("steer-{label}-{}", std::process::id()))
}

fn manifest(data: &[u8]) -> Value {
    let path = scratch("source");
    steer_fixture(&path, "example", "shared", "project", 2, 3);
    let file = fs::read(&path).unwrap();
    fs::remove_file(path).unwrap();
    let n = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&file[8..8 + n]).unwrap();
    let mut raw: Value =
        serde_json::from_str(header["__metadata__"]["tessera_manifest"].as_str().unwrap()).unwrap();
    raw.as_object_mut().unwrap().remove("mode");
    raw["layers"] = json!([1]);
    raw["alphas"] = json!([1.5]);
    raw["directions"]["sha256"] = json!(digest(data));
    raw["directions"]["byte_count"] = json!(data.len());
    raw
}

#[test]
fn directory_selection() {
    let dir = scratch("schema");
    fs::create_dir(&dir).unwrap();
    let path = dir.to_str().unwrap();
    let load = |paths: &str, force| SteeringPlan::load(paths, force, 2, 3, Some("r1"));
    let write = |data: &[u8], raw: &str| {
        fs::write(dir.join("directions.f32"), data).unwrap();
        fs::write(dir.join("manifest.json"), raw).unwrap();
    };
    let raw = manifest(&ROW).to_string();
    write(&ROW, &raw);
    let plan = load(path, None).unwrap();
    let name = Some("example");
    let stock = plan.resolve(None, None).unwrap();
    assert_eq!(stock.namespace.0, [0; 70]);
    assert_eq!(stock.namespace.tag(), Tag(0));
    for s in [-0.0, 0.0, 1e-100] {
        assert_eq!(plan.resolve(name, Some(s)).unwrap(), stock);
        assert!(load(path, Some(s)).is_err());
    }
    let first = plan.resolve(name, None).unwrap();
    let second = plan.resolve(name, Some(1.5)).unwrap();
    assert_eq!(first.namespace.0[66..], 1f32.to_le_bytes());
    assert_ne!(first.namespace.tag(), second.namespace.tag());
    assert_ne!(first.namespace.tag(), stock.namespace.tag());
    for s in [f64::NAN, f64::INFINITY, -1e-100, 4.00000001, 4.00001] {
        assert!(plan.resolve(name, Some(s)).is_err());
    }
    assert!(plan.resolve(None, Some(1e-100)).is_err());
    assert!(plan.resolve(Some("missing"), Some(0.0)).is_err());
    assert!(load("", None).unwrap().resolve(name, None).is_err());
    let forced = load(path, Some(1.5)).unwrap();
    assert_eq!(forced.resolve(None, None).unwrap(), second);
    assert_eq!(forced.resolve(name, Some(1.5)).unwrap(), second);
    assert!(forced.resolve(name, Some(0.0)).is_err());
    assert!(forced.resolve(None, Some(0.0)).is_err());
    assert!(load(&format!("{path},{path}"), None).is_err());
    assert!(load("", Some(1.0)).is_err());
    let mut array = manifest(&ROW);
    array["directions"] = json!(["directions.f32", "float32-le", 8, digest(&ROW)]);
    for invalid in [
        array.to_string(),
        raw.replace("\"shared\"", r#"{"shared":null}"#),
        raw.replacen('{', "{\"schema_version\":1,", 1),
        raw.replace("\"name\":", "\"extra\":0,\"name\":"),
        raw.replace("[1.5]", "[4.00000001]"),
        raw.replace("[1.5]", "[1e900]"),
        raw.replace("\"layers\":[1]", "\"layers\":[3]"),
        raw.replace("example", "-name"),
    ] {
        write(&ROW, &invalid);
        assert!(load(path, None).is_err(), "{invalid}");
    }
    write(&[0; 8], &raw);
    assert!(load(path, None).is_err());
    for value in [f32::NAN, 0.998, 1.002] {
        let mut row = ROW;
        row[..4].copy_from_slice(&value.to_le_bytes());
        write(&row, &manifest(&row).to_string());
        assert!(load(path, None).is_err());
    }
    let mut paths = Vec::new();
    for i in 0..9 {
        let sub = dir.join(i.to_string());
        fs::create_dir(&sub).unwrap();
        let renamed = raw.replace("example", &format!("p{i}"));
        fs::write(sub.join("manifest.json"), renamed).unwrap();
        fs::write(sub.join("directions.f32"), ROW).unwrap();
        paths.push(sub.to_str().unwrap().to_owned());
    }
    let paths = paths.join(",");
    let plan = load(&paths, None).unwrap();
    assert_eq!(plan.resolve(Some("p8"), None).unwrap().slot, 8);
    assert!(load(&paths, Some(1.0)).is_err());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn signed_add() {
    let dir = tessera_testkit::Scratch::new("signed");
    let load = |force| SteeringPlan::load(dir.to_str().unwrap(), force, 2, 3, None);
    let mut raw = manifest(&ROW);
    let write = |m: &Value| fs::write(dir.join("manifest.json"), m.to_string()).unwrap();
    fs::write(dir.join("directions.f32"), ROW).unwrap();
    write(&raw);
    assert!(load(Some(-1.0)).is_err());
    raw["alphas"] = json!([-4.0]);
    write(&raw);
    assert!(load(None).is_err());
    raw["mode"] = json!("add");
    write(&raw);
    let plan = load(Some(-4.0)).unwrap();
    assert_eq!(plan.profiles()[0].alphas, [-4.0]);
    let forced = plan.resolve(None, None).unwrap();
    assert_eq!(forced.scale_bits, (-4f32).to_bits());
    assert_eq!(plan.resolve(Some("example"), Some(-4.0)).unwrap(), forced);
    let rot = SteeringPlan::load_with_mode(
        dir.to_str().unwrap(),
        Some(-4.0),
        Some(Mode::Rotate),
        2,
        3,
        None,
    )
    .unwrap();
    assert_eq!(rot.profiles()[0].mode, Mode::Rotate);
    assert_ne!(forced.namespace, rot.resolve(None, None).unwrap().namespace,);
    raw["mode"] = json!("rotate");
    write(&raw);
    assert_eq!(load(None).unwrap().profiles()[0].mode, Mode::Rotate);
    assert_eq!(Mode::parse("rotate").unwrap(), Mode::Rotate);
    assert!(Mode::parse("invalid").is_err());
    for scale in [-4.00000001, -1e-100, 0.0, f64::NAN, f64::INFINITY] {
        assert!(load(Some(scale)).is_err());
    }
    raw["alphas"] = json!([-4.00000001]);
    write(&raw);
    assert!(load(None).is_err());
}

#[test]
fn packed_profile() {
    let path = scratch("packed");
    let data = ROW;
    let m = manifest(&data);
    let raw = m.to_string();
    let mut header = json!({
        "__metadata__":{"format":"gr8-steering-profile-v1","gr8_manifest":raw,
                         "manifest_sha256":digest(raw.as_bytes())},
        "directions":{"data_offsets":[0,data.len()], "dtype":"F32","shape":[1,2]}
    });
    let read = |header: &Value| {
        let raw = header.to_string();
        let mut file = (raw.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(raw.as_bytes());
        file.extend_from_slice(&data);
        fs::write(&path, file).unwrap();
        SteeringPlan::load(path.to_str().unwrap(), None, 2, 3, None)
    };
    let plan = read(&header).unwrap();
    let p = &plan.profiles()[0];
    assert_eq!(p.mode, Mode::Project);
    assert_eq!(p.directions, [1., 0.]);
    let ns = plan.resolve(Some("example"), None).unwrap().namespace.0;
    assert_eq!(ns[1..33], p.manifest_sha256);
    assert_eq!(ns[33], 1);
    let mut schedule = vec![1];
    schedule.extend(1u32.to_le_bytes());
    schedule.extend(1.5f32.to_le_bytes());
    assert_eq!(ns[34..66], sha2::Sha256::digest(schedule)[..]);
    header["directions"]["shape"] = json!([2, 1]);
    assert!(read(&header).is_err());
    header["directions"]["shape"] = json!([1, 2]);
    header["__metadata__"]["gr8_manifest"] = json!(format!("{raw} "));
    assert!(read(&header).is_err());
    fs::remove_file(path).unwrap();
}

fn text(data: &mut Vec<u8>, s: &str) {
    data.extend((s.len() as u64).to_le_bytes());
    data.extend(s.as_bytes());
}

#[test]
fn glp_controls() {
    let path = scratch("glp");
    let mut data = b"GGUF".to_vec();
    data.extend(3u32.to_le_bytes());
    data.extend(1u64.to_le_bytes());
    data.extend(10u64.to_le_bytes());
    let hash = digest(&ROW);
    for (key, s) in [
        ("general.name", "add profile"),
        ("glp.mode", "add"),
        ("glp.hook_point", "ffn_out_pre_residual"),
        ("glp.base_revision", "r1"),
        ("glp.content_sha256", &hash),
        ("glp.generator", "unit"),
    ] {
        text(&mut data, key);
        data.extend(8u32.to_le_bytes());
        text(&mut data, s);
    }
    for (key, kind, val) in [
        ("glp.spec_version", 4u32, 3u32),
        ("glp.rank", 4, 1),
        ("glp.alpha_default", 6, 2f32.to_bits()),
    ] {
        text(&mut data, key);
        data.extend(kind.to_le_bytes());
        data.extend(val.to_le_bytes());
    }
    let base = data.len() - 8;
    text(&mut data, "glp.layer_scales");
    data.extend(9u32.to_le_bytes());
    data.extend(6u32.to_le_bytes());
    data.extend(3u64.to_le_bytes());
    let scale = data.len() + 4;
    for n in [0f32, 1.5, 0.0] {
        data.extend(n.to_le_bytes());
    }
    text(&mut data, "direction.1");
    data.extend(1u32.to_le_bytes());
    data.extend(2u64.to_le_bytes());
    data.extend([0; 12]);
    data.resize(data.len().next_multiple_of(32), 0);
    data.extend(ROW);
    let load = |bytes: &[u8], rev| {
        fs::write(&path, bytes).unwrap();
        SteeringPlan::load(path.to_str().unwrap(), None, 2, 3, Some(rev))
    };
    let plan = load(&data, "r1").unwrap();
    assert_eq!(plan.profiles()[0].alphas, [3.0]);
    assert_eq!(plan.health(), load(&data, "r1").unwrap().health());
    assert!(plan.resolve(Some("add-profile"), Some(-4.0)).is_ok());
    assert!(plan.resolve(Some("add-profile"), Some(-4.000001)).is_err());
    assert!(load(&data, "r2").is_err());
    let mut signed = data.clone();
    signed[base..base + 4].copy_from_slice(&5u32.to_le_bytes());
    signed[base + 4..base + 8].copy_from_slice(&(-1i32).to_le_bytes());
    let tiny = 2f32.powi(-32);
    signed[scale..scale + 4].copy_from_slice(&tiny.to_le_bytes());
    assert_eq!(load(&signed, "r1").unwrap().profiles()[0].alphas, [-tiny]);
    signed[scale..scale + 4].copy_from_slice(&5f32.to_le_bytes());
    assert!(load(&signed, "r1").unwrap_err().contains("alphas"));
    for key in [
        "ffn_out_pre_residual",
        "direction.1",
        "glp.rank",
        "glp.spec_version",
        "glp.mode",
    ] {
        let mut bad = data.clone();
        let end = bad.windows(key.len()).position(|w| w == key.as_bytes());
        bad[end.unwrap() + key.len() - 1] = b'0';
        assert!(load(&bad, "r1").is_err());
    }
    *data.last_mut().unwrap() ^= 1;
    assert!(load(&data, "r1").is_err());
    fs::remove_file(path).unwrap();
}

#[test]
fn encode_and_decode_roundtrip() {
    use tessera_kv::steering::{Mode, Profile, Scope};
    let dir = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    for mode in [Mode::Project, Mode::Add, Mode::Rotate] {
        let p = Profile::from_parts(
            "roundtrip-v1".into(),
            Scope::Full,
            mode,
            4,
            4,
            vec![0, 2],
            vec![0.5, 1.0],
            &dir,
        )
        .unwrap();
        let bytes = p.encode_safetensors("test-model", None, None).unwrap();
        let back = Profile::from_bytes(&bytes, 4, 4, None).unwrap();
        assert_eq!(back.name, "roundtrip-v1");
        assert_eq!(back.mode, mode);
        assert_eq!(back.scope, Scope::Full);
        assert_eq!(back.layers, vec![0, 2]);
        assert_eq!(back.alphas, vec![0.5, 1.0]);
        assert_eq!(back.directions, dir);
    }
}
