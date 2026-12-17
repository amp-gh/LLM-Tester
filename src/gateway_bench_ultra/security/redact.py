"""Secret scrubbing and safe URL formatting built on NVIDIA AIPerf redaction."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from gateway_bench_ultra.compat.termux import install_compat_shims

install_compat_shims()

from aiperf.common.redact import REDACTED_VALUE, redact_headers, redact_string  # noqa: E402

_GENERIC_KEY_PATTERN = re.compile(
    r"\b(?:sk|rk|pk|gsk|xai|nvapi|hf)_[A-Za-z0-9_\-]{8,}\b|\bsk-[A-Za-z0-9_\-]{8,}\b"
)


def sanitize_url(url: str) -> str:
    """Strip any embedded userinfo or sensitive query parameters from a URL."""
    parts = urlsplit(url.strip())
    netloc = parts.netloc.rsplit("@", 1)[-1] if "@" in parts.netloc else parts.netloc
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


class SecretScrubber:
    """Redacts API keys and auth tokens from logs, exceptions, checkpoints, and reports."""

    def __init__(self, api_key: str | None = None) -> None:
        self._secrets: list[str] = []
        if api_key and api_key.strip():
            self._secrets.append(api_key.strip())

    def scrub_text(self, text: str) -> str:
        """Redact known API key, Bearer headers, and common API token patterns."""
        if not text:
            return text
        cleaned = redact_string(text)
        for secret in self._secrets:
            if secret in cleaned:
                cleaned = cleaned.replace(secret, REDACTED_VALUE)
        cleaned = _GENERIC_KEY_PATTERN.sub(REDACTED_VALUE, cleaned)
        return cleaned

    def scrub_headers(self, headers: dict[str, str] | list[tuple[str, str]]) -> Any:
        """Delegate header redaction to NVIDIA AIPerf's redact_headers."""
        return redact_headers(headers)

    def scrub_structure(self, value: Any) -> Any:
        """Recursively redact secrets from nested dicts/lists/strings."""
        if isinstance(value, str):
            return self.scrub_text(value)
        if isinstance(value, dict):
            out: dict[str, Any] = {}
            for k, v in value.items():
                key_lower = str(k).lower()
                if any(
                    tok in key_lower
                    for tok in ("api_key", "apikey", "authorization", "secret", "password", "token")
                ) and isinstance(v, str) and v:
                    # Preserve numeric token counts / names like 'token_budget', redact actual secrets
                    if any(
                        count_hint in key_lower
                        for count_hint in (
                            "tokens",
                            "budget",
                            "tps",
                            "consumed",
                            "limit",
                            "count",
                            "approx",
                            "tokenizer",
                        )
                    ):
                        out[k] = self.scrub_structure(v)
                    else:
                        out[k] = REDACTED_VALUE
                else:
                    out[k] = self.scrub_structure(v)
            return out
        if isinstance(value, list):
            return [self.scrub_structure(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.scrub_structure(item) for item in value)
        return value
