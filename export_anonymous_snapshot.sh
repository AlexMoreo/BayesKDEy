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
if [[ -e "$TARGET_DIR" ]]; then
  echo "Removing existing output directory:"
  echo "  $TARGET_DIR"
fi
rm -rf "$TARGET_DIR"
mkdir -p "$TARGET_DIR"

rsync -a \
  --exclude '.git/' \
  --exclude '.gitmodules' \
  --exclude '.codex' \
  --exclude 'CHANGE_LOG.txt' \
  --exclude 'TODO.txt' \
  --exclude 'docs/' \
  --exclude 'examples/' \
  --exclude 'logo/' \
  --exclude 'LICENSE' \
  --exclude 'setup.py' \
  --exclude 'prepare_svmperf.sh' \
  --exclude 'svm-perf-quantification-ext.patch' \
  --exclude 'data/' \
  --exclude 'figures/' \
  --exclude 'plots/' \
  --exclude 'results/' \
  --exclude 'results (copy)/' \
  --exclude 'experimental_non_aggregative/' \
  --exclude 'BayesianKDEy/data/' \
  --exclude 'BayesianKDEy/figures/' \
  --exclude 'BayesianKDEy/plots/' \
  --exclude 'BayesianKDEy/results/' \
  --exclude 'BayesianKDEy/results (copy)/' \
  --exclude 'BayesianKDEy/rlls.py' \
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
rm -f "$TARGET_DIR/TODO.txt"
rm -rf "$TARGET_DIR/docs"
rm -rf "$TARGET_DIR/examples"
rm -rf "$TARGET_DIR/logo"
rm -f "$TARGET_DIR/LICENSE"
rm -f "$TARGET_DIR/setup.py"
rm -f "$TARGET_DIR/prepare_svmperf.sh"
rm -f "$TARGET_DIR/svm-perf-quantification-ext.patch"
rm -rf "$TARGET_DIR/experimental_non_aggregative"
rm -f "$TARGET_DIR/BayesianKDEy/rlls.py"
rm -rf "$TARGET_DIR/data"
rm -rf "$TARGET_DIR/figures"
rm -rf "$TARGET_DIR/plots"
rm -rf "$TARGET_DIR/results"
rm -rf "$TARGET_DIR/results (copy)"
rm -rf "$TARGET_DIR/BayesianKDEy/data"
rm -rf "$TARGET_DIR/BayesianKDEy/figures"
rm -rf "$TARGET_DIR/BayesianKDEy/plots"
rm -rf "$TARGET_DIR/BayesianKDEy/results"
rm -rf "$TARGET_DIR/BayesianKDEy/results (copy)"

# Replace the generic project README with the submission-specific overview.
if [[ -f "$TARGET_DIR/READMEBayes.md" ]]; then
  rm -f "$TARGET_DIR/README.md"
  mv "$TARGET_DIR/READMEBayes.md" "$TARGET_DIR/README.md"
fi

echo "Anonymous snapshot created at:"
echo "  $TARGET_DIR"
echo

if command -v conda >/dev/null 2>&1; then
  if conda env export 2>/dev/null | sed '/^prefix:/d' > "$TARGET_DIR/environment.yml"; then
    echo "Environment file written to:"
    echo "  $TARGET_DIR/environment.yml"
    echo
  else
    rm -f "$TARGET_DIR/environment.yml"
    echo "Warning: failed to export conda environment."
    echo
  fi
else
  echo "Warning: conda not found; skipping environment export."
  echo
fi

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
