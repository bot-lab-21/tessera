//! Host CPU checks for the `qsa_keys` row arithmetic.

use std::path::Path;
use std::process::Command;

const SHIM_C: &str = r#"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef uint8_t uchar;
typedef uint16_t ushort;
typedef uint32_t uint;
typedef uint64_t ulong;

static inline uint as_uint(float f) { uint u; memcpy(&u, &f, 4); return u; }
static inline float as_float(uint u) { float f; memcpy(&f, &u, 4); return f; }
#define rsqrt(x) (1.0f / sqrtf(x))
#define global
#define local
#define kernel
#define __private
#define intel_reqd_sub_group_size(n)
#define CLK_LOCAL_MEM_FENCE 0

static inline uint get_local_id(uint d) { (void)d; return 0u; }
static inline uint get_group_id(uint d) { (void)d; return 0u; }
static inline uint get_sub_group_id(void) { return 0u; }
static inline uint get_sub_group_local_id(void) { return 0u; }
static inline float sub_group_shuffle_xor(float v, uint m) { (void)m; return v; }
static inline void barrier(int f) { (void)f; }
"#;

const MAIN_C: &str = r#"
int main(void) {
    uint table[4] = { 0x3FFFFFF0u, 0x3FFFFFF1u, 0x3FFFFFF2u, 0x3FFFFFF3u };
    // Mode 1 widens the page before the shift.
    if (qk_row(1u, 1u, 4u, 15u, table, 0u, 5u) != 0x3FFFFFF05ul) return 1;
    // Mode 1 widens the page-table index.
    const uint *shifted = table - (size_t)((ulong)0x10001u * 0x10000ul);
    if (qk_row(1u, 0x10000u, 4u, 15u, shifted, 0x10001u, 0x35u)
        != (((ulong)0x3FFFFFF3u << 4) | 5ul)) return 2;
    // A 32-bit shift stays defined once the index is widened.
    if (qk_row(1u, 1u, 32u, 0xffffffffu, table, 0u, 0x35u)
        != (((ulong)0x3FFFFFF0u << 32) | 0x35ul)) return 7;
    if (qk_row(1u, 0x10000u, 32u, 0xffffffffu, shifted, 0x10001u, 0x35u)
        != (((ulong)0x3FFFFFF0u << 32) | 0x35ul)) return 8;
    // Modes 2, 3 and the default widen their products.
    if (qk_row(2u, 0x10000u, 0u, 0u, table, 0x10000u, 0x1234u) != 0x100001234ul) return 3;
    if (qk_row(3u, 0x10000u, 0u, 0u, table, 3u, 0x10000u) != 0x100000003ul) return 4;
    if (qk_row(0u, 0x10000u, 0u, 0u, table, 0x10000u, 7u) != 0x100000007ul) return 5;
    // M-RoPE rows widen the same way.
    if (qk_mrow(0x10000u, 0x10001u, 9u) != 0x100010009ul) return 6;
    return 0;
}
"#;

fn cc_path() -> Option<&'static str> {
    ["clang", "cc", "gcc"]
        .into_iter()
        .find(|c| Command::new(c).arg("--version").output().is_ok())
}

/// Checks `qsa_keys.kernel` row helpers past `UINT_MAX` on the host.
pub fn row_overflow_host() -> Result<(), String> {
    let cc = cc_path().ok_or("no C compiler available")?;
    let dir = Path::new("/tmp").join(format!("tessera-qk-rows-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("kernel.cl"), include_str!("../qsa_keys.kernel"))
        .map_err(|e| e.to_string())?;
    let driver = dir.join("rows.c");
    std::fs::write(
        &driver,
        format!("#define QK_DIM 128u\n#define QK_THREADS 128u\n{SHIM_C}\n#include \"kernel.cl\"\n{MAIN_C}"),
    )
    .map_err(|e| e.to_string())?;
    let bin = dir.join("run");
    let build = Command::new(cc)
        .args(["-O2", "-Wno-unknown-pragmas", "-I"])
        .arg(&dir)
        .arg(&driver)
        .args(["-lm", "-o"])
        .arg(&bin)
        .output()
        .map_err(|e| e.to_string())?;
    if !build.status.success() {
        return Err(format!(
            "cc failed:\n{}",
            String::from_utf8_lossy(&build.stderr)
        ));
    }
    let out = Command::new(&bin).output().map_err(|e| e.to_string())?;
    let _ = std::fs::remove_dir_all(&dir);
    if !out.status.success() {
        return Err(format!(
            "row overflow checks failed: {:?}\n{}{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}
