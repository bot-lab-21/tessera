#!/usr/bin/env bash
# Computes change-aware CI job triggers and Cargo/nextest scopes.
# Reads git diff, lint.toml, and cargo metadata with zero Rust compilation.
# The rules live in ci-plan.jq. Prints key=value lines for GITHUB_OUTPUT.
# Env: BASE, HEAD (default HEAD), EVENT (default GITHUB_EVENT_NAME or
# pull_request), PR_LABELS (JSON array or comma/newline list).
# Test flags: --files <path> --diff <path> --metadata <path> --guards <dir>.
# The guards directory holds one path list per guard: aarch64, macos, cuda, rocm.
set -euo pipefail

BASE=${BASE:-}
HEAD=${HEAD:-HEAD}
EVENT=${EVENT:-${GITHUB_EVENT_NAME:-pull_request}}
PR_LABELS=${PR_LABELS:-}

files_arg=""
diff_arg=""
meta_arg=""
guards_arg=""

need_path() {
    [ $# -ge 2 ] || { echo "ci-plan: $1 requires a path" >&2; exit 2; }
}

while [ $# -gt 0 ]; do
    case "$1" in
    --files) need_path "$@"; files_arg=$2 ;;
    --diff) need_path "$@"; diff_arg=$2 ;;
    --metadata) need_path "$@"; meta_arg=$2 ;;
    --guards) need_path "$@"; guards_arg=$2 ;;
    *) echo "ci-plan: unknown argument: $1" >&2; exit 2 ;;
    esac
    shift 2
done

script_dir=$(cd "$(dirname "$0")" && pwd)
repo_root=$(git rev-parse --show-toplevel)
lint_toml="$repo_root/lint.toml"
ext_re=""
allow_path=""
if [ -f "$lint_toml" ]; then
    ext_re=$(awk '
      /^[[:space:]]*extensions[[:space:]]*=/ { in_ext = 1 }
      in_ext {
        sub(/#.*$/, "")
        buf = buf $0
        if (index($0, "]") > 0) {
          sub(/^[^[]*\[/, "", buf)
          sub(/\].*$/, "", buf)
          gsub(/"|[[:space:]]/, "", buf)
          gsub(/,+/, "|", buf)
          sub(/^\|/, "", buf)
          sub(/\|$/, "", buf)
          print buf
          exit
        }
      }
    ' "$lint_toml")
    allow_path=$(awk '
      /^[[:space:]]*similar_allow[[:space:]]*=/ {
        sub(/#.*$/, "")
        sub(/^[^=]*=[[:space:]]*"/, "")
        sub(/"[[:space:]]*$/, "")
        print
        exit
      }
    ' "$lint_toml")
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

base_missing=false
if [ -n "$files_arg" ]; then
    cp "$files_arg" "$tmp/files"
elif ! git cat-file -e "$HEAD^{commit}" 2>/dev/null; then
    echo "ci-plan: invalid HEAD commit: $HEAD" >&2
    exit 1
elif [ -z "$BASE" ] || ! git cat-file -e "$BASE^{commit}" 2>/dev/null; then
    base_missing=true
    : >"$tmp/files"
else
    git diff --no-renames --name-only "$BASE...$HEAD" >"$tmp/files"
fi

if [ -n "$diff_arg" ]; then
    cp "$diff_arg" "$tmp/diff"
elif [ -n "$files_arg" ] || [ "$base_missing" = true ]; then
    : >"$tmp/diff"
else
    git diff --no-renames "$BASE...$HEAD" -- '*.rs' '*Cargo.toml' >"$tmp/diff"
fi

if [ -n "$meta_arg" ]; then
    meta_file=$meta_arg
else
    meta_file="$tmp/meta.json"
    cargo metadata --no-deps --format-version 1 >"$meta_file"
fi

# cfg guards that tie a crate to a platform job.
feature='feature[[:space:]]*=[[:space:]]*'
re_aarch64='target_arch|std::arch::aarch64|is_aarch64_feature_detected'
re_macos='target_os[[:space:]]*=[[:space:]]*"'
re_cuda="$feature\"cuda\""
re_rocm="$feature\"rocm\""
re_intel="$feature\"intel\""
re_tern="$feature\"tern\""
re_grammar="$feature\"(llguidance|guided)\""

# Lists the Rust sources that hold a guard. No match is not an error.
scan_sources() {
    if [ -n "$guards_arg" ]; then
        cp "$guards_arg/$1" "$tmp/src_$1"
        return
    fi
    git -C "$repo_root" grep -lE "$2" -- '*.rs' >"$tmp/src_$1" || [ $? -eq 1 ]
}
scan_sources aarch64 "$re_aarch64"
scan_sources macos "$re_macos"
scan_sources cuda "$re_cuda"
scan_sources rocm "$re_rocm"

jq -rn -f "$script_dir/ci-plan.jq" \
    --slurpfile meta "$meta_file" \
    --rawfile files_raw "$tmp/files" \
    --rawfile diff_raw "$tmp/diff" \
    --rawfile src_aarch64 "$tmp/src_aarch64" \
    --rawfile src_macos "$tmp/src_macos" \
    --rawfile src_cuda "$tmp/src_cuda" \
    --rawfile src_rocm "$tmp/src_rocm" \
    --arg event "$EVENT" \
    --arg labels "$PR_LABELS" \
    --arg ext_re "$ext_re" \
    --arg allow_path "$allow_path" \
    --arg re_aarch64 "$re_aarch64" \
    --arg re_macos "$re_macos" \
    --arg re_cuda "$re_cuda" \
    --arg re_rocm "$re_rocm" \
    --arg re_intel "$re_intel" \
    --arg re_tern "$re_tern" \
    --arg re_grammar "$re_grammar" \
    --argjson base_missing "$base_missing"
