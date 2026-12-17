#!/usr/bin/env bash
set -euo pipefail

# Gateway Bench Ultra — cross-platform installer (Termux ARM64, Linux, macOS, WSL)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/amp-gh/LLM-Tester/main/install.sh | bash
#   bash install.sh [--update | --uninstall | --no-run | --local <path>]

GBU_REPO="${GBU_REPO:-amp-gh/LLM-Tester}"
GBU_REF="${GBU_REF:-main}"
INSTALL_ROOT="${GBU_HOME:-$HOME/.gateway-bench-ultra}"
SRC_DIR="${INSTALL_ROOT}/repo"
VENV_DIR="${INSTALL_ROOT}/.venv"

ACTION="install"
AUTO_RUN=1
LOCAL_DIR=""

usage() {
  cat <<'EOF'
Gateway Bench Ultra Installer

Options:
  --update        Update existing installation and verify checksums
  --uninstall     Remove ~/.gateway-bench-ultra and CLI symlinks
  --no-run        Install/update without launching interactive CLI
  --local <dir>   Install from a local repository checkout (skips git clone)
  --repo <o/r>    GitHub owner/repo (default: env GBU_REPO)
  --ref <ref>     Git branch or tag (default: main)
  -h, --help      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --update)
      ACTION="update"
      shift
      ;;
    --uninstall)
      ACTION="uninstall"
      shift
      ;;
    --no-run)
      AUTO_RUN=0
      shift
      ;;
    --local)
      LOCAL_DIR="${2:-}"
      if [[ -z "${LOCAL_DIR}" ]]; then
        echo "Error: --local requires a directory argument." >&2
        exit 1
      fi
      shift 2
      ;;
    --repo)
      GBU_REPO="${2:-}"
      shift 2
      ;;
    --ref)
      GBU_REF="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

detect_platform() {
  local uname_s uname_m
  uname_s="$(uname -s 2>/dev/null || echo unknown)"
  uname_m="$(uname -m 2>/dev/null || echo unknown)"
  OS_KIND="linux"
  IS_TERMUX=0
  IS_WSL=0

  if [[ -n "${TERMUX_VERSION:-}" || "${PREFIX:-}" == *"com.termux"* || -d "/data/data/com.termux" ]]; then
    OS_KIND="termux"
    IS_TERMUX=1
  elif [[ "${uname_s}" == "Darwin" ]]; then
    OS_KIND="macos"
  elif grep -qiE "microsoft|wsl" /proc/version 2>/dev/null; then
    OS_KIND="wsl"
    IS_WSL=1
  fi

  case "${uname_m}" in
    aarch64|arm64|armv8l) ARCH="arm64" ;;
    x86_64|amd64)         ARCH="x86_64" ;;
    *)                    ARCH="${uname_m}" ;;
  esac

  if [[ "${IS_TERMUX}" -eq 1 && -n "${PREFIX:-}" ]]; then
    BIN_DIR="${PREFIX}/bin"
  else
    BIN_DIR="${HOME}/.local/bin"
  fi
}

do_uninstall() {
  echo "Uninstalling Gateway Bench Ultra..."
  rm -f "${BIN_DIR}/gateway-bench-ultra" "${BIN_DIR}/gbu"
  rm -rf "${SRC_DIR}" "${VENV_DIR}"
  echo "Removed binaries and virtual environment under ${INSTALL_ROOT}."
  echo "Saved run reports (if any) remain in ${INSTALL_ROOT}/runs (delete manually if desired)."
}

find_compatible_python() {
  local candidate ver major minor
  for candidate in python3 python python3.14 python3.13 python3.12 python3.11; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      ver="$("${candidate}" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null || true)"
      major="${ver%%.*}"
      minor="${ver#*.}"
      if [[ "${major}" =~ ^[0-9]+$ && "${minor}" =~ ^[0-9]+$ ]]; then
        if [[ "${major}" -gt 3 || ( "${major}" -eq 3 && "${minor}" -ge 11 ) ]]; then
          echo "${candidate}"
          return 0
        fi
      fi
    fi
  done
  return 1
}

ensure_system_deps() {
  if [[ "${IS_TERMUX}" -eq 1 ]]; then
    # Termux requires no root; install only missing packages
    local need_pkgs=()
    command -v git >/dev/null 2>&1 || need_pkgs+=("git")
    command -v curl >/dev/null 2>&1 || need_pkgs+=("curl")
    find_compatible_python >/dev/null 2>&1 || need_pkgs+=("python")
    if [[ ${#need_pkgs[@]} -gt 0 ]]; then
      echo "Termux detected (${ARCH}): installing missing packages (${need_pkgs[*]})..."
      pkg update -y >/dev/null 2>&1 || true
      pkg install -y "${need_pkgs[@]}"
    fi
  else
    local missing=()
    command -v git >/dev/null 2>&1 || missing+=("git")
    command -v curl >/dev/null 2>&1 || missing+=("curl")
    if ! find_compatible_python >/dev/null 2>&1; then
      missing+=("python3 (>=3.11)")
    fi
    if [[ ${#missing[@]} -gt 0 ]]; then
      echo "Missing required dependencies: ${missing[*]}" >&2
      echo "Please install them using your OS package manager and re-run." >&2
      exit 1
    fi
  fi

  PYTHON_BIN="$(find_compatible_python || true)"
  if [[ -z "${PYTHON_BIN}" ]]; then
    echo "Error: Python >=3.11 is required." >&2
    exit 1
  fi
}

verify_checksums() {
  local target_dir="$1"
  local manifest="${target_dir}/checksums.sha256"
  if [[ ! -f "${manifest}" ]]; then
    echo "Error: integrity manifest missing (${manifest})." >&2
    exit 1
  fi

  echo "Verifying SHA-256 checksums..."
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "${target_dir}" && sha256sum -c checksums.sha256 --quiet)
  elif command -v shasum >/dev/null 2>&1; then
    (cd "${target_dir}" && shasum -a 256 -c checksums.sha256 --quiet)
  else
    "${PYTHON_BIN}" - "${target_dir}" "${manifest}" <<'PY'
import hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
manifest = pathlib.Path(sys.argv[2])
for line in manifest.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    expected, rel = line.split(None, 1)
    rel = rel.lstrip("*").strip()
    fp = root / rel
    if not fp.is_file():
        raise SystemExit(f"Missing file in checksum manifest: {rel}")
    actual = hashlib.sha256(fp.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Checksum mismatch for {rel}: expected {expected}, got {actual}")
PY
  fi

  if [[ -f "${target_dir}/upstream/UPSTREAM_REF" && ( -d "${target_dir}/upstream/aiperf/.git" || -f "${target_dir}/upstream/aiperf/.git" ) ]]; then
    local expected_sha actual_sha
    expected_sha="$(grep -E '^commit=' "${target_dir}/upstream/UPSTREAM_REF" | cut -d= -f2)"
    actual_sha="$(git -C "${target_dir}/upstream/aiperf" rev-parse HEAD 2>/dev/null || true)"
    if [[ -n "${expected_sha}" && -n "${actual_sha}" && "${expected_sha}" != "${actual_sha}" ]]; then
      echo "Error: upstream/aiperf commit (${actual_sha}) != UPSTREAM_REF (${expected_sha})." >&2
      exit 1
    fi
  fi
  echo "Integrity verification passed."
}

fetch_or_update_repo() {
  mkdir -p "${INSTALL_ROOT}"
  if [[ -n "${LOCAL_DIR}" ]]; then
    LOCAL_DIR="$(cd "${LOCAL_DIR}" && pwd)"
    echo "Installing from local directory: ${LOCAL_DIR}"
    WORK_REPO="${LOCAL_DIR}"
    return 0
  fi

  local repo_url="https://github.com/${GBU_REPO}.git"
  if [[ -d "${SRC_DIR}/.git" ]]; then
    echo "Updating repository in ${SRC_DIR}..."
    git -C "${SRC_DIR}" fetch --depth 1 origin "${GBU_REF}"
    git -C "${SRC_DIR}" checkout -f FETCH_HEAD
  else
    echo "Cloning ${repo_url} (${GBU_REF})..."
    rm -rf "${SRC_DIR}"
    git clone --depth 1 --branch "${GBU_REF}" "${repo_url}" "${SRC_DIR}"
  fi

  echo "Syncing NVIDIA AIPerf upstream submodule..."
  git -C "${SRC_DIR}" submodule update --init --depth 1 upstream/aiperf
  WORK_REPO="${SRC_DIR}"
}

install_python_env() {
  local repo_dir="$1"
  if [[ ! -d "${VENV_DIR}" ]]; then
    echo "Creating virtual environment (${PYTHON_BIN})..."
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  fi

  local pip_bin="${VENV_DIR}/bin/pip"
  local py_bin="${VENV_DIR}/bin/python"
  "${py_bin}" -m pip install --upgrade pip wheel >/dev/null

  echo "Installing slim core dependencies..."
  "${pip_bin}" install \
    "aiohttp>=3.11,<4" \
    "aiofiles>=24.1" \
    "cyclopts>=4,<5" \
    "jinja2>=3.1.5" \
    "pydantic>=2.10,<3" \
    "pydantic-settings>=2.10,<3" \
    "pyyaml>=6.0" \
    "ruamel.yaml>=0.18" \
    "rich>=13.0" \
    "yarl>=1.9"

  # Best-effort optional speed accelerators; Termux compat shims cover any missing wheel
  for pkg in "orjson>=3.10" "tiktoken>=0.7" "msgspec>=0.19,<1" "psutil>=6.0" "numpy>=1.26"; do
    "${pip_bin}" install --only-binary=:all: "${pkg}" >/dev/null 2>&1 || echo "Optional accelerator skipped (${pkg}) — Termux compatibility adapter will handle it."
  done
  if [[ "${OS_KIND}" == "linux" || "${OS_KIND}" == "wsl" || "${OS_KIND}" == "macos" ]]; then
    "${pip_bin}" install --only-binary=:all: "uvloop>=0.21" >/dev/null 2>&1 || true
  fi

  echo "Installing NVIDIA AIPerf core engine (--no-deps)..."
  "${pip_bin}" install --no-deps --ignore-requires-python --no-build-isolation -e "${repo_dir}/upstream/aiperf" 2>/dev/null || \
    "${pip_bin}" install --no-deps --ignore-requires-python -e "${repo_dir}/upstream/aiperf"

  echo "Installing Gateway Bench Ultra..."
  "${pip_bin}" install --no-deps --no-build-isolation -e "${repo_dir}" 2>/dev/null || \
    "${pip_bin}" install --no-deps -e "${repo_dir}"

  mkdir -p "${BIN_DIR}"
  ln -sf "${VENV_DIR}/bin/gateway-bench-ultra" "${BIN_DIR}/gateway-bench-ultra"
  ln -sf "${VENV_DIR}/bin/gbu" "${BIN_DIR}/gbu"

  echo "Verifying installation..."
  "${VENV_DIR}/bin/gateway-bench-ultra" --check-compat
}

detect_platform
echo "Detected platform: ${OS_KIND} (${ARCH})"

if [[ "${ACTION}" == "uninstall" ]]; then
  do_uninstall
  exit 0
fi

ensure_system_deps
fetch_or_update_repo
verify_checksums "${WORK_REPO}"
install_python_env "${WORK_REPO}"

if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
  echo "Note: Add ${BIN_DIR} to your PATH to run 'gateway-bench-ultra' or 'gbu' directly."
fi

if [[ "${AUTO_RUN}" -eq 1 ]]; then
  if [[ -r /dev/tty && -w /dev/tty ]]; then
    exec "${VENV_DIR}/bin/gateway-bench-ultra" </dev/tty >/dev/tty 2>&1
  elif [[ -t 0 && -t 1 ]]; then
    exec "${VENV_DIR}/bin/gateway-bench-ultra"
  else
    echo "Installation complete. Run: ${BIN_DIR}/gateway-bench-ultra"
  fi
fi
