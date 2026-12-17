#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM_DIR="${ROOT_DIR}/upstream/aiperf"
REF_FILE="${ROOT_DIR}/upstream/UPSTREAM_REF"

if [[ ! -d "${UPSTREAM_DIR}/.git" && ! -f "${UPSTREAM_DIR}/.git" ]]; then
  echo "Error: ${UPSTREAM_DIR} is not initialized as a git submodule/repo." >&2
  exit 1
fi

if [[ -n "$(git -C "${UPSTREAM_DIR}" status --short)" ]]; then
  echo "Error: ${UPSTREAM_DIR} has uncommitted local changes. Keep upstream unmodified." >&2
  exit 1
fi

TARGET_REF="${1:-origin/main}"
echo "Fetching upstream ai-dynamo/aiperf..."
git -C "${UPSTREAM_DIR}" fetch --depth 1 origin main
git -C "${UPSTREAM_DIR}" checkout "${TARGET_REF}"

SHA="$(git -C "${UPSTREAM_DIR}" rev-parse HEAD)"
DATE="$(git -C "${UPSTREAM_DIR}" log -1 --format=%ci HEAD)"
VERSION="$(python3 - <<'PY' "${UPSTREAM_DIR}/pyproject.toml"
import sys, tomllib
with open(sys.argv[1], "rb") as f:
    print(tomllib.load(f)["project"]["version"])
PY
)"

cat > "${REF_FILE}" <<EOF
repo=https://github.com/ai-dynamo/aiperf
commit=${SHA}
date=${DATE}
version=${VERSION}
EOF

echo "Updated ${REF_FILE}:"
cat "${REF_FILE}"

if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  echo "Re-installing upstream aiperf (--no-deps) and running tests..."
  "${ROOT_DIR}/.venv/bin/pip" install --no-deps --ignore-requires-python -e "${UPSTREAM_DIR}"
  "${ROOT_DIR}/.venv/bin/python" -m pytest "${ROOT_DIR}/tests" -q
fi
