//! External GPU tool runners and kernel compile digest caching.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

const JOB_ENV_VARS: [&str; 3] = [
    "TESSERA_COMPILE_JOBS",
    "CARGO_BUILD_JOBS",
    "NEXTEST_TEST_THREADS",
];

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Runs `program` in `dir`: whether it succeeded, and its output.
pub fn run(program: &str, args: &[&str], dir: &Path) -> (bool, String) {
    let out = Command::new(program)
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap_or_else(|e| panic!("{program}: {e}"));
    let text =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    (out.status.success(), text)
}

/// Whether `backend`'s GPU toolkit is installed. Prints when not.
pub fn toolkit(backend: &str) -> bool {
    let (program, flag, want) = match backend {
        "cuda" => ("nvcc", "--version", "nvcc"),
        "rocm" => ("clang++", "--print-targets", "amdgcn"),
        _ => ("xcrun", "--find", "metal-tt"),
    };
    let found = Command::new(program)
        .args([flag, want])
        .output()
        .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains(want));
    if !found {
        println!("{backend}: no toolkit here, skipped");
    }
    found
}

/// Streaming FIPS 180-4 SHA-256 hasher.
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    len: usize,
    bits: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0; 64],
            len: 0,
            bits: 0,
        }
    }

    pub fn update(&mut self, mut bytes: &[u8]) {
        self.bits = self.bits.wrapping_add((bytes.len() as u64) * 8);
        if self.len > 0 {
            let take = (64 - self.len).min(bytes.len());
            self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
            self.len += take;
            bytes = &bytes[take..];
            if self.len == 64 {
                let block = self.buf;
                self.len = 0;
                self.compress(&block);
            }
        }
        while bytes.len() >= 64 {
            let (head, tail) = bytes.split_at(64);
            self.compress(head.try_into().unwrap());
            bytes = tail;
        }
        if !bytes.is_empty() {
            self.buf[..bytes.len()].copy_from_slice(bytes);
            self.len = bytes.len();
        }
    }

    pub fn part(&mut self, bytes: &[u8]) {
        self.update(&(bytes.len() as u64).to_le_bytes());
        self.update(bytes);
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (slot, chunk) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *slot = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (k, word) in SHA256_K.into_iter().zip(w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(word);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(delta);
        }
    }

    pub fn finish_hex(mut self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let bits = self.bits;
        self.buf[self.len] = 0x80;
        self.len += 1;
        if self.len > 56 {
            self.buf[self.len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.len = 0;
        }
        self.buf[self.len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);
        let mut out = String::with_capacity(64);
        for word in self.state {
            for byte in word.to_be_bytes() {
                out.push(HEX[(byte >> 4) as usize] as char);
                out.push(HEX[(byte & 0x0f) as usize] as char);
            }
        }
        out
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finish_hex()
}

pub fn sha256_parts(parts: &[&[u8]]) -> String {
    let mut h = Sha256::new();
    for part in parts {
        h.part(part);
    }
    h.finish_hex()
}

/// Digests compiler version, flags, and optional header.
pub fn compiler_id(version: &str, flags: &str, header: Option<&str>) -> String {
    let mut h = Sha256::new();
    h.part(b"compiler-v1");
    h.part(version.as_bytes());
    h.part(flags.as_bytes());
    if let Some(text) = header {
        h.part(text.as_bytes());
    }
    h.finish_hex()
}

/// Digests compiler id, target architecture, and kernel source.
pub fn job_digest(compiler: &str, target: &str, text: &str) -> String {
    sha256_parts(&[
        b"kernel-v1",
        compiler.as_bytes(),
        target.as_bytes(),
        text.as_bytes(),
    ])
}

/// Digests ptxas id, target, and stripped PTX instructions.
pub fn ptx_digest(ptxas: &str, target: &str, ptx: &str) -> String {
    let mut h = Sha256::new();
    h.part(b"ptx-v1");
    h.part(ptxas.as_bytes());
    h.part(target.as_bytes());
    for line in ptx.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with("//") || s.starts_with(".file ") {
            continue;
        }
        h.update(s.as_bytes());
        h.update(b"\n");
    }
    h.finish_hex()
}

pub type CacheEntries = BTreeMap<String, BTreeSet<String>>;

pub struct CacheConfig {
    pub path: PathBuf,
    pub write: bool,
}

pub fn parse_cache_config(path: Option<&str>, write: Option<&str>) -> Option<CacheConfig> {
    let raw = path?.trim();
    if raw.is_empty() {
        return None;
    }
    let write = match write.map(str::trim) {
        None | Some("" | "0" | "false") => false,
        Some("1" | "true") => true,
        Some(other) => panic!("TESSERA_KERNEL_COMPILE_CACHE_WRITE={other}: expected 1 or 0"),
    };
    Some(CacheConfig {
        path: PathBuf::from(raw),
        write,
    })
}

#[allow(
    clippy::disallowed_methods,
    reason = "test harness reads CI cache and job settings"
)]
fn env_var(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

pub fn cache_config() -> Option<CacheConfig> {
    let path = env_var("TESSERA_KERNEL_COMPILE_CACHE");
    let write = env_var("TESSERA_KERNEL_COMPILE_CACHE_WRITE");
    parse_cache_config(path.as_deref(), write.as_deref())
}

fn is_digest(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn parse_cache(text: &str) -> CacheEntries {
    let mut out: CacheEntries = BTreeMap::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(tag), Some(digest), None) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        if is_digest(digest) {
            out.entry(tag.into()).or_default().insert(digest.into());
        }
    }
    out
}

/// Reads cache entries, returning empty when file is absent.
pub fn read_cache(path: &Path) -> CacheEntries {
    match std::fs::read_to_string(path) {
        Ok(text) => parse_cache(&text),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
        Err(err) => panic!("read {}: {err}", path.display()),
    }
}

pub fn known_digests(entries: &CacheEntries) -> HashSet<String> {
    let mut out = HashSet::new();
    for digests in entries.values() {
        for digest in digests {
            out.insert(digest.clone());
        }
    }
    out
}

fn sibling_path(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

/// Updates `tag` entries in `path` under a file lock.
fn save_cache(path: &Path, tag: &str, digests: BTreeSet<String>, replace: bool) {
    static LOCK: Mutex<()> = Mutex::new(());
    static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);
    let _guard = LOCK.lock().unwrap();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .unwrap_or_else(|e| panic!("create {}: {e}", parent.display()));
    }
    let lock_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(sibling_path(path, ".lock"))
        .unwrap_or_else(|e| panic!("open lock for {}: {e}", path.display()));
    lock_file
        .lock()
        .unwrap_or_else(|e| panic!("lock {}: {e}", path.display()));
    let mut entries = read_cache(path);
    if replace {
        if digests.is_empty() {
            entries.remove(tag);
        } else {
            entries.insert(tag.into(), digests);
        }
    } else if !digests.is_empty() {
        entries.entry(tag.into()).or_default().extend(digests);
    }
    let mut out = String::new();
    for (entry_tag, set) in &entries {
        for digest in set {
            out.push_str(entry_tag);
            out.push(' ');
            out.push_str(digest);
            out.push('\n');
        }
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = sibling_path(path, &format!(".tmp.{}.{seq}", std::process::id()));
    std::fs::write(&tmp, out).unwrap_or_else(|e| panic!("write {}: {e}", tmp.display()));
    std::fs::rename(&tmp, path).unwrap_or_else(|e| {
        let _ = std::fs::remove_file(&tmp);
        panic!("rename {} -> {}: {e}", tmp.display(), path.display());
    });
    drop(lock_file);
}

/// Resolves worker count from job env vars or `fallback`.
pub fn resolve_jobs(mut get: impl FnMut(&str) -> Option<String>, fallback: usize) -> usize {
    for key in JOB_ENV_VARS {
        if let Some(raw) = get(key)
            && let Ok(n) = raw.trim().parse::<usize>()
            && n > 0
        {
            return n;
        }
    }
    fallback.max(1)
}

/// Worker thread count for parallel kernel compiles.
pub fn compile_jobs() -> usize {
    let fallback = std::thread::available_parallelism()
        .expect("available parallelism")
        .get();
    resolve_jobs(env_var, fallback)
}

/// The macOS SDK version and its default Metal language version.
pub fn metal_sdk() -> String {
    let sdk = tool_version("xcrun", &["-sdk", "macosx", "--show-sdk-version"]);
    let args = "-sdk macosx metal -x metal -E -dM /dev/null".split(' ');
    let macros = tool_version("xcrun", &args.collect::<Vec<_>>());
    let language = macros
        .lines()
        .find_map(|l| l.strip_prefix("#define __METAL_VERSION__ "))
        .expect("metal defines __METAL_VERSION__");
    format!("SDK {}, __METAL_VERSION__ {language}", sdk.trim())
}

/// Captures compiler version output for cache keying.
pub fn tool_version(program: &str, args: &[&str]) -> String {
    let (ok, out) = run(program, args, Path::new("."));
    assert!(ok, "{program} {} failed:\n{out}", args.join(" "));
    out
}

#[derive(Clone)]
pub struct CompileJob {
    pub text: String,
    pub target: String,
    pub extras: Vec<String>,
}

#[derive(Clone, Copy)]
enum ArchCmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl ArchCmp {
    fn eval(self, arch: u32, rhs: u32) -> bool {
        match self {
            Self::Eq => arch == rhs,
            Self::Ne => arch != rhs,
            Self::Lt => arch < rhs,
            Self::Le => arch <= rhs,
            Self::Gt => arch > rhs,
            Self::Ge => arch >= rhs,
        }
    }
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_space(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    i
}

/// Extracts `__CUDA_ARCH*` predicates, or `None` when ungrouped.
fn scan_cuda_arch(text: &str) -> Option<(bool, Vec<(ArchCmp, u32)>)> {
    let bytes = text.as_bytes();
    let (mut i, mut uses_specific) = (0, false);
    let mut preds = Vec::new();
    let mut prev = 0u8; // 0 = other, 1 = defined, 2 = defined(
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if b == b'"' || b == b'\'' {
            let q = b;
            i += 1;
            while i < bytes.len() && bytes[i] != q {
                i += if bytes[i] == b'\\' { 2 } else { 1 };
            }
            i = (i + 1).min(bytes.len());
            prev = 0;
            continue;
        }
        if b == b'#' {
            let j = skip_space(bytes, i + 1);
            if bytes[j..].starts_with(b"include")
                && !bytes.get(j + 7).copied().is_some_and(is_ident)
            {
                return None;
            }
            prev = 0;
            i += 1;
            continue;
        }
        if b == b'(' {
            prev = if prev == 1 { 2 } else { 0 };
            i += 1;
            continue;
        }
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && is_ident(bytes[i]) {
                i += 1;
            }
            let tok = &text[start..i];
            if tok == "defined" {
                prev = 1;
                continue;
            }
            if tok.starts_with("__CUDA_ARCH") {
                if prev != 0 {
                    match tok {
                        "__CUDA_ARCH__" => {}
                        "__CUDA_ARCH_SPECIFIC__" => uses_specific = true,
                        _ => return None,
                    }
                    prev = 0;
                    continue;
                }
                if tok != "__CUDA_ARCH__" {
                    return None;
                }
                let j = skip_space(bytes, i);
                let (op, step) = if bytes[j..].starts_with(b"==") {
                    (ArchCmp::Eq, 2)
                } else if bytes[j..].starts_with(b"!=") {
                    (ArchCmp::Ne, 2)
                } else if bytes[j..].starts_with(b"<=") {
                    (ArchCmp::Le, 2)
                } else if bytes[j..].starts_with(b">=") {
                    (ArchCmp::Ge, 2)
                } else if bytes.get(j) == Some(&b'<') {
                    (ArchCmp::Lt, 1)
                } else if bytes.get(j) == Some(&b'>') {
                    (ArchCmp::Gt, 1)
                } else {
                    return None;
                };
                let k = skip_space(bytes, j + step);
                let mut end = k;
                while end < bytes.len() && bytes[end].is_ascii_digit() {
                    end += 1;
                }
                if end == k {
                    return None;
                }
                let val: u32 = text[k..end].parse().ok()?;
                let mut suf = end;
                while suf < bytes.len() && matches!(bytes[suf], b'u' | b'U' | b'l' | b'L') {
                    suf += 1;
                }
                if bytes.get(suf).copied().is_some_and(is_ident) {
                    return None;
                }
                preds.push((op, val));
                i = suf;
                prev = 0;
                continue;
            }
            prev = 0;
            continue;
        }
        prev = 0;
        i += 1;
    }
    Some((uses_specific, preds))
}

fn sm_parts(target: &str, suffix_min: u32) -> (u32, bool) {
    let raw = target.trim_start_matches("sm_");
    let has_suf = raw.ends_with('a') || raw.ends_with('f');
    let digits = raw.trim_end_matches(['a', 'f']);
    let num: u32 = digits.parse().unwrap_or(0);
    let major = num / 10;
    (num * 10, has_suf || major >= suffix_min)
}

/// Partitions CUDA targets with identical `__CUDA_ARCH*` behavior.
pub fn cuda_arch_groups(
    text: &str,
    targets: &BTreeSet<String>,
    suffix_min: u32,
) -> Vec<Vec<String>> {
    let mut ordered: Vec<String> = targets.iter().cloned().collect();
    ordered.sort_by_key(|t| (sm_parts(t, suffix_min).0, t.clone()));
    let Some((uses_specific, preds)) = scan_cuda_arch(text) else {
        return ordered.into_iter().map(|t| vec![t]).collect();
    };
    let mut keys: Vec<(bool, Vec<bool>)> = Vec::new();
    let mut groups: Vec<Vec<String>> = Vec::new();
    for target in ordered {
        let (val, specific) = sm_parts(&target, suffix_min);
        let key = (
            uses_specific && specific,
            preds.iter().map(|&(op, n)| op.eval(val, n)).collect(),
        );
        if let Some(pos) = keys.iter().position(|k| k == &key) {
            groups[pos].push(target);
        } else {
            keys.push(key);
            groups.push(vec![target]);
        }
    }
    groups
}

pub struct JobOutcome {
    pub ok: bool,
    pub log: String,
    pub ptx_digest: Option<String>,
    pub ptx_cached: bool,
    pub retried: bool,
}

impl JobOutcome {
    pub fn plain((ok, log): (bool, String)) -> Self {
        Self {
            ok,
            log,
            ptx_digest: None,
            ptx_cached: false,
            retried: false,
        }
    }
}

pub struct RunStats {
    pub compiled: usize,
    pub ptx_builds: usize,
    pub cached: usize,
    pub ptx_cached: usize,
    pub retried: usize,
    pub failed: Vec<String>,
}

/// Assembles PTX at `-O1`, retrying `-O3` on failure.
pub fn assemble_ptx(
    ptx_digest: Option<String>,
    has_ptx: impl Fn(&str) -> bool,
    mut run_opt: impl FnMut(&str) -> (bool, String),
) -> JobOutcome {
    if ptx_digest.as_deref().is_some_and(has_ptx) {
        return JobOutcome {
            ok: true,
            log: String::new(),
            ptx_digest,
            ptx_cached: true,
            retried: false,
        };
    }
    let (ok, log) = run_opt("-O1");
    if ok {
        return JobOutcome {
            ok: true,
            log,
            ptx_digest,
            ptx_cached: false,
            retried: false,
        };
    }
    let (ok3, log3) = run_opt("-O3");
    let log = if ok3 {
        log3
    } else {
        format!("ptxas -O1:\n{log}\nptxas -O3:\n{log3}")
    };
    JobOutcome {
        ok: ok3,
        log,
        ptx_digest: ok3.then_some(ptx_digest).flatten(),
        ptx_cached: false,
        retried: true,
    }
}

/// Executes `jobs` in parallel with source and PTX digest caches.
pub fn run_jobs(
    jobs: &[CompileJob],
    (tag, ptx_tag, ext): (&str, Option<&str>, &str),
    compiler: Option<&str>,
    cache: Option<&CacheConfig>,
    width: usize,
    compile: impl Fn(usize, &CompileJob, &[&str], &dyn Fn(&str) -> bool) -> Vec<JobOutcome> + Sync,
) -> RunStats {
    let known = cache.map_or_else(HashSet::new, |cfg| known_digests(&read_cache(&cfg.path)));
    let compiled = AtomicUsize::new(0);
    let ptx_builds = AtomicUsize::new(0);
    let cached = AtomicUsize::new(0);
    let ptx_cached = AtomicUsize::new(0);
    let retried = AtomicUsize::new(0);
    let failed = Mutex::new(Vec::new());
    let active = Mutex::new(BTreeSet::new());
    let ptx_active = Mutex::new(BTreeSet::new());
    // Threads take the next job, so slow ones spread out.
    let next = AtomicUsize::new(0);
    let threads = width.max(1).min(jobs.len());
    std::thread::scope(|s| {
        let compile = &compile;
        for worker in 0..threads {
            let (known, ptx_active) = (&known, &ptx_active);
            let (failed, active) = (&failed, &active);
            let (compiled, ptx_builds, cached, ptx_cached, retried, next) = (
                &compiled,
                &ptx_builds,
                &cached,
                &ptx_cached,
                &retried,
                &next,
            );
            s.spawn(move || {
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(idx) else {
                        break;
                    };
                    let mut pending: Vec<(&str, Option<String>)> = Vec::new();
                    for target in std::iter::once(job.target.as_str())
                        .chain(job.extras.iter().map(String::as_str))
                    {
                        let digest = compiler.map(|id| job_digest(id, target, &job.text));
                        if let Some(ref d) = digest
                            && known.contains(d)
                        {
                            cached.fetch_add(1, Ordering::Relaxed);
                            active.lock().unwrap().insert(d.clone());
                        } else {
                            pending.push((target, digest));
                        }
                    }
                    if pending.is_empty() {
                        continue;
                    }
                    ptx_builds.fetch_add(1, Ordering::Relaxed);
                    let targets: Vec<&str> = pending.iter().map(|(t, _)| *t).collect();
                    let has_ptx =
                        |d: &str| known.contains(d) || ptx_active.lock().unwrap().contains(d);
                    let outcomes = compile(worker, job, &targets, &has_ptx);
                    assert_eq!(outcomes.len(), pending.len());
                    let keep = |slot: &Mutex<BTreeSet<String>>, t: &str, d: String| {
                        if let Some(cfg) = cache
                            && cfg.write
                        {
                            save_cache(&cfg.path, t, BTreeSet::from([d.clone()]), false);
                        }
                        slot.lock().unwrap().insert(d);
                    };
                    for ((target, digest), out) in pending.into_iter().zip(outcomes) {
                        if !out.ok {
                            failed
                                .lock()
                                .unwrap()
                                .push(format!("k{idx}.{ext} {target}:\n{}", out.log));
                            continue;
                        }
                        if out.ptx_cached {
                            ptx_cached.fetch_add(1, Ordering::Relaxed);
                        } else {
                            compiled.fetch_add(1, Ordering::Relaxed);
                        }
                        if out.retried {
                            retried.fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some(d) = digest {
                            keep(active, tag, d);
                        }
                        if let Some(pd) = out.ptx_digest {
                            if let Some(pt) = ptx_tag {
                                keep(ptx_active, pt, pd);
                            } else {
                                ptx_active.lock().unwrap().insert(pd);
                            }
                        }
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().unwrap();
    let active = active.into_inner().unwrap();
    let ptx_active = ptx_active.into_inner().unwrap();
    let cached = cached.into_inner();
    if let Some(cfg) = cache
        && cfg.write
    {
        save_cache(&cfg.path, tag, active, failed.is_empty());
        let replace_ptx = failed.is_empty() && cached == 0;
        if let Some(pt) = ptx_tag
            && (!ptx_active.is_empty() || replace_ptx)
        {
            save_cache(&cfg.path, pt, ptx_active, replace_ptx);
        }
    }
    RunStats {
        compiled: compiled.into_inner(),
        ptx_builds: ptx_builds.into_inner(),
        cached,
        ptx_cached: ptx_cached.into_inner(),
        retried: retried.into_inner(),
        failed,
    }
}

/// The directory that holds every model's reference files.
#[allow(clippy::disallowed_methods, reason = "the cache lies under home")]
pub fn references() -> Option<PathBuf> {
    Some(std::env::home_dir()?.join(".cache/tessera/references"))
}

/// `model`'s reference files, when this host keeps them.
pub fn reference(model: &str) -> Option<PathBuf> {
    let dir = references()?.join(model);
    dir.is_dir().then_some(dir)
}

/// The header hiprtc gives each kernel.
pub const HIPRTC_H: &str = include_str!("../../../models/dense/src/hiprtc.h");
/// nvcc flags that emit PTX.
pub const CUDA_FLAGS: &str = "nvcc --std=c++17 --diag-suppress=177 -ptx";
/// From this major version, nvcc targets take the `a` suffix.
pub const CUDA_SUFFIX_MIN: u32 = 12;
/// clang flags that build HIP assembly as hiprtc would.
pub const ROCM_FLAGS: &str = "clang++ -x hip -std=c++17 --cuda-device-only -nogpulib -nogpuinc \
    -D__HIPCC_RTC__ -include __clang_hip_runtime_wrapper.h -include hiprtc.h -O3 -S";

/// The nvcc architecture name of `target`.
pub fn cuda_sm(target: &str) -> String {
    let version = target.trim_start_matches("sm_");
    let major: u32 = version[..version.len() - 1].parse().unwrap();
    let suffix = if major >= CUDA_SUFFIX_MIN { "a" } else { "" };
    format!("sm_{version}{suffix}")
}

/// Backends `TESSERA_PROOF_ASM` names. A missing compiler panics.
pub fn proof_backends() -> Vec<String> {
    let Some(list) = env_var("TESSERA_PROOF_ASM") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for backend in list.split(',').filter(|b| !b.is_empty()) {
        assert!(
            matches!(backend, "cuda" | "rocm"),
            "TESSERA_PROOF_ASM: unknown backend {backend}"
        );
        assert!(toolkit(backend), "TESSERA_PROOF_ASM: no {backend} compiler");
        out.push(backend.to_string());
    }
    out
}

/// Normalised assembly of `entry` in `text`, built for `target`.
pub fn entry_asm(backend: &str, target: &str, text: &str, entry: &str) -> String {
    let (flags, version, out) = match backend {
        "cuda" => (CUDA_FLAGS, "nvcc", "kernel.ptx"),
        "rocm" => (ROCM_FLAGS, "clang++", "kernel.s"),
        _ => panic!("no assembly for {backend}"),
    };
    let compiler = compiler_id(
        &tool_version(version, &["--version"]),
        flags,
        Some(HIPRTC_H),
    );
    let dir = crate::scratch(&format!("proof-{}", job_digest(&compiler, target, text)));
    let path = dir.join(out);
    if !path.exists() {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("hiprtc.h"), HIPRTC_H).unwrap();
        std::fs::write(dir.join("kernel.cu"), text).unwrap();
        let mut args: Vec<String> = flags.split_whitespace().map(String::from).collect();
        let arch = match backend {
            "cuda" => format!("--gpu-architecture={}", cuda_sm(target)),
            _ => format!("--offload-arch={target}"),
        };
        args.extend([arch, "-o".into(), "part".into(), "kernel.cu".into()]);
        let rest: Vec<&str> = args[1..].iter().map(String::as_str).collect();
        let (ok, log) = run(&args[0], &rest, &dir);
        assert!(ok, "{backend} {target} {entry}:\n{log}");
        std::fs::rename(dir.join("part"), &path).unwrap();
    }
    normal_asm(&std::fs::read_to_string(&path).unwrap(), entry)
}

/// `entry`'s body and descriptor, with module-wide names made plain.
fn normal_asm(asm: &str, entry: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for line in asm.lines() {
        let s = line.trim();
        let opens = s.starts_with(&format!("{entry}:"))
            || s.starts_with(&format!(".amdhsa_kernel {entry}"))
            || s.starts_with(&format!(".visible .entry {entry}("));
        inside |= opens;
        if !inside || s.is_empty() || s.starts_with("//") || s.starts_with(';') {
            continue;
        }
        let mut words = Vec::new();
        for word in s.split_inclusive(|c: char| !(c.is_alphanumeric() || c == '_')) {
            words.push(plain_word(word, entry));
        }
        out.push_str(&words.concat());
        out.push('\n');
        inside = !(s == "}" || s.starts_with(".Lfunc_end") || s == ".end_amdhsa_kernel");
    }
    assert!(!out.is_empty(), "no {entry} in the assembly");
    out
}

/// `word` with entry, mangled and block names made plain.
fn plain_word(word: &str, entry: &str) -> String {
    let name = word.trim_end_matches(|c: char| !(c.is_alphanumeric() || c == '_'));
    let tail = &word[name.len()..];
    if name == entry || name.starts_with(&format!("{entry}_param_")) {
        return format!("{}{tail}", name.replacen(entry, "ENTRY", 1));
    }
    if name.starts_with("_Z") {
        return format!("MANGLED{tail}");
    }
    for label in ["L__BB", "LBB", "Lfunc_end"] {
        let Some(rest) = name.strip_prefix(label) else {
            continue;
        };
        return match rest.split_once('_') {
            Some((_, block)) => format!("{label}_{block}{tail}"),
            None => format!("{label}{tail}"),
        };
    }
    word.into()
}

/// Checks each target's site records, one thread per target.
pub fn proof_sites<T: Sync>(targets: &[T], records: impl Fn(&T) -> Vec<(String, String)> + Sync) {
    let mut differ = Vec::new();
    std::thread::scope(|s| {
        let runs: Vec<_> = targets.iter().map(|t| s.spawn(|| records(t))).collect();
        for run in runs {
            for (site, record) in run.join().unwrap() {
                if !proof_check(&site, &record) {
                    differ.push(site);
                }
            }
        }
    });
    assert!(differ.is_empty(), "records differ: {differ:?}");
}

/// Writes or compares `record` in `TESSERA_PROOF`. Keeps differences as `.new`.
fn proof_check(site: &str, record: &str) -> bool {
    let Some(dir) = env_var("TESSERA_PROOF") else {
        return true;
    };
    let path = Path::new(&dir).join(format!("{site}.txt"));
    if !path.exists() {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, record).unwrap();
        return true;
    }
    let base = std::fs::read_to_string(&path).unwrap();
    if base == record {
        return true;
    }
    std::fs::write(sibling_path(&path, ".new"), record).unwrap();
    let mut line = 1;
    for (a, b) in base.lines().zip(record.lines()) {
        if a != b {
            break;
        }
        line += 1;
    }
    println!("{site} differs from {} at line {line}", path.display());
    false
}
