#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/4] Verifying zero .github/workflows files..."
if [[ -d ".github/workflows" ]] && [[ -n "$(find .github/workflows -maxdepth 2 -type f 2>/dev/null)" ]]; then
    echo "ERROR: .github/workflows must not contain any files (CI is local-only)." >&2
    find .github/workflows -type f >&2
    exit 1
fi

echo "[2/4] Checking rustfmt formatting..."
cargo fmt --all -- --check

echo "[3/4] Running clippy across workspace..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[4/4] Running release test suite across workspace..."
cargo test --workspace --release

echo "All local verification gates passed."
