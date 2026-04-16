#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./export_anonymous_snapshot.sh DEST_DIR [SNAPSHOT_NAME]

Examples:
  ./export_anonymous_snapshot.sh /tmp anonymous_code
  ./export_anonymous_snapshot.sh /tmp/submission

Behavior:
  - copies the current repository working tree into DEST_DIR/SNAPSHOT_NAME
    or into DEST_DIR if SNAPSHOT_NAME is omitted and DEST_DIR does not exist
  - removes git metadata recursively (.git, .gitmodules)
  - removes the copied exporter script from the snapshot itself
  - runs a lightweight leak scan for common identity strings
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -lt 1 || $# -gt 2 ]]; then
  usage
  exit 1
fi

SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_RELATIVE="${SCRIPT_PATH#${REPO_ROOT}/}"

DEST_BASE="$1"
SNAPSHOT_NAME="${2:-}"

if [[ -n "$SNAPSHOT_NAME" ]]; then
  TARGET_DIR="${DEST_BASE%/}/${SNAPSHOT_NAME}"
else
  TARGET_DIR="$DEST_BASE"
fi

TARGET_DIR="$(python - <<'PY' "$TARGET_DIR"
import os, sys
print(os.path.abspath(sys.argv[1]))
PY
)"

if [[ "$TARGET_DIR" == "$REPO_ROOT" ]]; then
  echo "Refusing to export into the repository root."
  exit 1
fi

if [[ "$TARGET_DIR" == "$REPO_ROOT/"* ]]; then
  echo "Refusing to export inside the repository tree."
  exit 1
fi

mkdir -p "$(dirname "$TARGET_DIR")"
rm -rf "$TARGET_DIR"
mkdir -p "$TARGET_DIR"

rsync -a \
  --exclude '.git/' \
  --exclude '.gitmodules' \
  --exclude '.codex' \
  --exclude 'CHANGE_LOG.txt' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude '.mypy_cache/' \
  --exclude '.DS_Store' \
  "${REPO_ROOT}/" "$TARGET_DIR/"

# Remove any nested git metadata left by submodules or unusual repo layouts.
find "$TARGET_DIR" \( -type d -name .git -o -type f -name .git -o -type f -name .gitmodules \) -print0 |
  while IFS= read -r -d '' path; do
    rm -rf "$path"
  done

# Remove the copied exporter from the snapshot itself.
if [[ -f "$TARGET_DIR/$SCRIPT_RELATIVE" ]]; then
  rm -f "$TARGET_DIR/$SCRIPT_RELATIVE"
fi

# Remove local project history notes that can leak roadmap intent.
rm -f "$TARGET_DIR/CHANGE_LOG.txt"

echo "Anonymous snapshot created at:"
echo "  $TARGET_DIR"
echo
echo "Leak scan (common identity strings):"
PATTERN='QuaPyPrivate|AlexMoreo|github\\.com|git@|gitea|isti\\.cnr'
if command -v rg >/dev/null 2>&1; then
  if ! rg -n -i "$PATTERN" "$TARGET_DIR"; then
    echo "  no matches found"
  fi
else
  if ! grep -RInE "$PATTERN" "$TARGET_DIR"; then
    echo "  no matches found"
  fi
fi
