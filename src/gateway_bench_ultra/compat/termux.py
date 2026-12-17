"""Termux ARM64 & minimal-environment compatibility adapter for NVIDIA AIPerf.

Allows AIPerf's async HTTP transport, OpenAI Chat endpoint, Usage model,
and synthetic PromptGenerator to run cleanly on Termux (Android ARM64),
Linux, macOS, and WSL without requiring GPU, pyzmq, pyarrow, or C-heavy
telemetry/plotting dependencies.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import platform
import random
import re
import sys
import threading
import types
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PlatformInfo:
    """Detected host runtime platform metadata."""

    os_name: str
    arch: str
    is_termux: bool
    is_wsl: bool
    is_android_arm64: bool
    python_version: str
    ulimit_nofile: int | None


@dataclass(frozen=True)
class CompatStatus:
    """Summary of active compatibility shims and available optional accelerators."""

    shims_active: tuple[str, ...] = field(default_factory=tuple)
    has_orjson: bool = False
    has_tiktoken: bool = False
    has_numpy: bool = False
    has_psutil: bool = False
    has_uvloop: bool = False
    has_msgspec: bool = False
    aiperf_version: str = "unknown"
    platform: PlatformInfo | None = None


def detect_platform() -> PlatformInfo:
    """Detect OS, CPU architecture, Termux/Android ARM64, WSL, and fd limit."""
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    prefix = os.environ.get("PREFIX", "")
    termux_ver = os.environ.get("TERMUX_VERSION", "")
    android_root = os.environ.get("ANDROID_ROOT", "")
    is_termux = bool(
        termux_ver
        or "com.termux" in prefix
        or (android_root and os.path.isdir("/data/data/com.termux"))
    )

    is_wsl = False
    if sys_name == "linux":
        try:
            with open("/proc/version", encoding="utf-8", errors="ignore") as f:
                ver_text = f.read().lower()
            is_wsl = "microsoft" in ver_text or "wsl" in ver_text
        except OSError:
            is_wsl = bool(os.environ.get("WSL_DISTRO_NAME"))

    is_arm64 = machine in {"aarch64", "arm64", "armv8l"}
    is_android_arm64 = (is_termux or bool(android_root)) and is_arm64

    ulimit_nofile: int | None = None
    try:
        import resource  # POSIX only

        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        ulimit_nofile = int(soft)
    except Exception:
        ulimit_nofile = None

    return PlatformInfo(
        os_name=sys_name,
        arch=machine,
        is_termux=is_termux,
        is_wsl=is_wsl,
        is_android_arm64=is_android_arm64,
        python_version=platform.python_version(),
        ulimit_nofile=ulimit_nofile,
    )


def get_safe_connection_limit(requested: int, plat: PlatformInfo | None = None) -> int:
    """Bound aiohttp TCPConnector limit safely for Termux/Android fd limits."""
    plat = plat or detect_platform()
    bounded = max(1, int(requested))
    if plat.ulimit_nofile is not None and plat.ulimit_nofile > 0:
        # Reserve headroom for stdin/stdout/files/DNS sockets
        headroom_cap = max(8, plat.ulimit_nofile // 2)
        bounded = min(bounded, headroom_cap)
    if plat.is_termux or plat.is_android_arm64:
        bounded = min(bounded, 128)
    return bounded


def _can_import(module_name: str) -> bool:
    """Return True if a module can be imported without triggering an active shim."""
    if module_name in sys.modules:
        mod = sys.modules[module_name]
        return not getattr(mod, "__gbu_shim__", False)
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ValueError):
        return False
    if spec is None:
        return False
    try:
        __import__(module_name)
        return True
    except Exception:
        sys.modules.pop(module_name, None)
        return False


def _make_orjson_shim() -> types.ModuleType:
    """Minimal stdlib-backed replacement for orjson when native wheel is missing."""
    mod = types.ModuleType("orjson")
    mod.__gbu_shim__ = True  # type: ignore[attr-defined]
    mod.OPT_INDENT_2 = 1  # type: ignore[attr-defined]
    mod.OPT_SORT_KEYS = 2  # type: ignore[attr-defined]
    mod.OPT_NON_STR_KEYS = 4  # type: ignore[attr-defined]
    mod.OPT_SERIALIZE_NUMPY = 8  # type: ignore[attr-defined]
    mod.OPT_APPEND_NEWLINE = 16  # type: ignore[attr-defined]
    mod.JSONDecodeError = json.JSONDecodeError  # type: ignore[attr-defined]
    mod.JSONEncodeError = TypeError  # type: ignore[attr-defined]

    def _default(obj: Any) -> Any:
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        raise TypeError(f"Type is not JSON serializable: {type(obj).__name__}")

    def dumps(obj: Any, default: Any = None, option: int = 0) -> bytes:
        indent = 2 if (option & mod.OPT_INDENT_2) else None
        sort_keys = bool(option & mod.OPT_SORT_KEYS)
        text = json.dumps(
            obj,
            default=default or _default,
            indent=indent,
            sort_keys=sort_keys,
            ensure_ascii=False,
        )
        if option & mod.OPT_APPEND_NEWLINE:
            text += "\n"
        return text.encode("utf-8")

    def loads(data: bytes | bytearray | memoryview | str) -> Any:
        if isinstance(data, (bytes, bytearray, memoryview)):
            data = bytes(data).decode("utf-8")
        return json.loads(data)

    mod.dumps = dumps  # type: ignore[attr-defined]
    mod.loads = loads  # type: ignore[attr-defined]
    return mod


def _make_psutil_shim() -> types.ModuleType:
    """Minimal SELinux-safe psutil shim when native psutil is unavailable on Termux."""
    mod = types.ModuleType("psutil")
    mod.__gbu_shim__ = True  # type: ignore[attr-defined]

    class _Proc:
        def __init__(self, pid: int | None = None) -> None:
            self.pid = pid or os.getpid()

        def cpu_times(self) -> Any:
            return types.SimpleNamespace(user=0.0, system=0.0)

        def num_ctx_switches(self) -> Any:
            return types.SimpleNamespace(voluntary=0, involuntary=0)

        def memory_info(self) -> Any:
            return types.SimpleNamespace(rss=0, vms=0)

    mod.Process = _Proc  # type: ignore[attr-defined]
    mod.cpu_count = lambda logical=True: os.cpu_count() or 1  # type: ignore[attr-defined]
    mod.virtual_memory = lambda: types.SimpleNamespace(total=0, available=0, percent=0.0)  # type: ignore[attr-defined]
    return mod


def _make_msgspec_shim() -> types.ModuleType:
    """Minimal pure-Python shim for msgspec.Struct used in aiperf.common.models."""
    mod = types.ModuleType("msgspec")
    mod.__gbu_shim__ = True  # type: ignore[attr-defined]

    class Struct:
        def __init_subclass__(cls, **kwargs: Any) -> None:
            super().__init_subclass__()

        def __init__(self, **kwargs: Any) -> None:
            annotations: dict[str, Any] = {}
            for base in reversed(type(self).__mro__):
                annotations.update(getattr(base, "__annotations__", {}))
            for name in annotations:
                if name in kwargs:
                    setattr(self, name, kwargs.pop(name))
                elif hasattr(type(self), name):
                    setattr(self, name, getattr(type(self), name))
                else:
                    raise TypeError(f"Missing required argument: {name}")
            for k, v in kwargs.items():
                setattr(self, k, v)

    mod.Struct = Struct  # type: ignore[attr-defined]
    mod.UNSET = object()  # type: ignore[attr-defined]
    mod.json = types.SimpleNamespace(  # type: ignore[attr-defined]
        encode=lambda obj: json.dumps(obj).encode("utf-8"),
        decode=lambda data: json.loads(
            bytes(data).decode("utf-8") if isinstance(data, (bytes, bytearray)) else data
        ),
    )
    return mod


def _make_pil_shim() -> tuple[types.ModuleType, types.ModuleType, types.ModuleType]:
    """Stub PIL modules so aiperf.dataset.generator.__init__ can import PromptGenerator."""
    pil_mod = types.ModuleType("PIL")
    pil_mod.__gbu_shim__ = True  # type: ignore[attr-defined]

    class UnidentifiedImageError(Exception):
        pass

    image_mod = types.ModuleType("PIL.Image")
    image_mod.__gbu_shim__ = True  # type: ignore[attr-defined]
    image_mod.Image = type("Image", (), {})  # type: ignore[attr-defined]
    image_mod.UnidentifiedImageError = UnidentifiedImageError  # type: ignore[attr-defined]

    draw_mod = types.ModuleType("PIL.ImageDraw")
    draw_mod.__gbu_shim__ = True  # type: ignore[attr-defined]
    draw_mod.ImageDraw = type("ImageDraw", (), {})  # type: ignore[attr-defined]

    pil_mod.Image = image_mod  # type: ignore[attr-defined]
    pil_mod.ImageDraw = draw_mod  # type: ignore[attr-defined]
    pil_mod.UnidentifiedImageError = UnidentifiedImageError  # type: ignore[attr-defined]
    return pil_mod, image_mod, draw_mod


def _make_ffmpeg_shim() -> types.ModuleType:
    mod = types.ModuleType("ffmpeg")
    mod.__gbu_shim__ = True  # type: ignore[attr-defined]
    mod.Error = RuntimeError  # type: ignore[attr-defined]
    mod.Stream = Any  # type: ignore[attr-defined]
    mod.input = lambda *a, **kw: None  # type: ignore[attr-defined]
    mod.output = lambda *a, **kw: None  # type: ignore[attr-defined]
    return mod


def _make_numpy_shim() -> tuple[types.ModuleType, types.ModuleType]:
    """Minimal numpy shim for aiperf.common.random_generator and dataset imports."""
    np_mod = types.ModuleType("numpy")
    np_mod.__gbu_shim__ = True  # type: ignore[attr-defined]
    np_mod.integer = int  # type: ignore[attr-defined]
    np_mod.floating = float  # type: ignore[attr-defined]
    np_mod.bool_ = bool  # type: ignore[attr-defined]
    np_mod.uint8 = int  # type: ignore[attr-defined]
    np_mod.int16 = int  # type: ignore[attr-defined]
    np_mod.int32 = int  # type: ignore[attr-defined]
    np_mod.int64 = int  # type: ignore[attr-defined]
    np_mod.float64 = float  # type: ignore[attr-defined]
    np_mod.inf = float("inf")  # type: ignore[attr-defined]
    np_mod.nan = float("nan")  # type: ignore[attr-defined]
    np_mod.pi = math.pi  # type: ignore[attr-defined]
    np_mod.e = math.e  # type: ignore[attr-defined]

    class _MiniArray(list):
        def tolist(self) -> list[Any]:
            return list(self)

        @property
        def size(self) -> int:
            return len(self)

    np_mod.ndarray = _MiniArray  # type: ignore[attr-defined]

    class _MiniGenerator:
        def __init__(self, seed: int | None = None) -> None:
            self._rng = random.Random(seed)

        def integers(self, low: int, high: int | None = None, size: int | None = None) -> Any:
            if high is None:
                high = low
                low = 0
            if size is None:
                return self._rng.randrange(low, high)
            return _MiniArray(self._rng.randrange(low, high) for _ in range(int(size)))

        def normal(self, loc: float = 0.0, scale: float = 1.0, size: Any = None) -> Any:
            if size is None:
                return self._rng.gauss(loc, scale)
            if isinstance(size, int):
                return _MiniArray(self._rng.gauss(loc, scale) for _ in range(size))
            n = 1
            for dim in size:
                n *= int(dim)
            return _MiniArray(self._rng.gauss(loc, scale) for _ in range(n))

        def uniform(self, low: float = 0.0, high: float = 1.0, size: Any = None) -> Any:
            if size is None:
                return self._rng.uniform(low, high)
            return _MiniArray(self._rng.uniform(low, high) for _ in range(int(size)))

        def choice(self, a: Any, size: int | None = None, replace: bool = True, p: Any = None) -> Any:
            seq = list(a)
            if size is None:
                if p is not None:
                    return self._rng.choices(seq, weights=p, k=1)[0]
                return self._rng.choice(seq)
            if replace:
                return _MiniArray(self._rng.choices(seq, weights=p, k=int(size)))
            return _MiniArray(self._rng.sample(seq, int(size)))

        def shuffle(self, x: Any) -> None:
            self._rng.shuffle(x)

    random_sub = types.ModuleType("numpy.random")
    random_sub.__gbu_shim__ = True  # type: ignore[attr-defined]
    random_sub.Generator = _MiniGenerator  # type: ignore[attr-defined]
    random_sub.default_rng = lambda seed=None: _MiniGenerator(seed)  # type: ignore[attr-defined]
    random_sub.seed = lambda s=None: None  # type: ignore[attr-defined]

    class _NDArrayType:
        def __class_getitem__(cls, item: Any) -> Any:
            return list

    typing_sub = types.ModuleType("numpy.typing")
    typing_sub.__gbu_shim__ = True  # type: ignore[attr-defined]
    typing_sub.NDArray = _NDArrayType  # type: ignore[attr-defined]
    typing_sub.DTypeLike = Any  # type: ignore[attr-defined]

    np_mod.random = random_sub  # type: ignore[attr-defined]
    np_mod.typing = typing_sub  # type: ignore[attr-defined]
    np_mod.array = lambda x, dtype=None: _MiniArray(x)  # type: ignore[attr-defined]
    np_mod.asarray = lambda x, dtype=None: _MiniArray(x)  # type: ignore[attr-defined]
    np_mod.zeros = lambda n, dtype=None: _MiniArray([0] * int(n))  # type: ignore[attr-defined]
    np_mod.ones = lambda n, dtype=None: _MiniArray([1] * int(n))  # type: ignore[attr-defined]
    np_mod.empty = lambda n, dtype=None: _MiniArray([0] * int(n))  # type: ignore[attr-defined]
    np_mod.full = lambda n, val, dtype=None: _MiniArray([val] * int(n))  # type: ignore[attr-defined]
    np_mod.isnan = lambda x: math.isnan(x) if isinstance(x, (int, float)) else [math.isnan(v) for v in x]  # type: ignore[attr-defined]
    np_mod.isscalar = lambda x: isinstance(x, (int, float, complex, bool, str, bytes))  # type: ignore[attr-defined]
    np_mod.isclose = lambda a, b, rtol=1e-5, atol=1e-8: abs(a - b) <= (atol + rtol * abs(b))  # type: ignore[attr-defined]
    np_mod.sqrt = math.sqrt  # type: ignore[attr-defined]
    np_mod.iinfo = lambda dt: types.SimpleNamespace(min=0, max=2**31 - 1)  # type: ignore[attr-defined]
    np_mod.clip = lambda x, a_min, a_max: (  # type: ignore[attr-defined]
        _MiniArray(min(max(v, a_min), a_max) for v in x)
        if isinstance(x, list)
        else min(max(x, a_min), a_max)
    )
    sys.modules["numpy.typing"] = typing_sub
    return np_mod, random_sub


_SHIM_STATE: CompatStatus | None = None


def install_compat_shims() -> CompatStatus:
    """Install minimal compatibility shims ONLY for missing optional packages.

    Must be called before importing `aiperf` modules on minimal platforms such
    as Termux ARM64. Native packages are always preferred when present.
    """
    global _SHIM_STATE
    shims: list[str] = []

    has_orjson = _can_import("orjson")
    if not has_orjson:
        sys.modules["orjson"] = _make_orjson_shim()
        shims.append("orjson->stdlib-json")

    has_psutil = _can_import("psutil")
    if not has_psutil:
        sys.modules["psutil"] = _make_psutil_shim()
        shims.append("psutil->termux-stub")

    has_msgspec = _can_import("msgspec")
    if not has_msgspec:
        sys.modules["msgspec"] = _make_msgspec_shim()
        shims.append("msgspec->pure-python")

    has_numpy = _can_import("numpy")
    if not has_numpy:
        np_mod, np_rand = _make_numpy_shim()
        sys.modules["numpy"] = np_mod
        sys.modules["numpy.random"] = np_rand
        shims.append("numpy->pure-python-rng")

    if not _can_import("PIL"):
        pil_mod, image_mod, draw_mod = _make_pil_shim()
        sys.modules["PIL"] = pil_mod
        sys.modules["PIL.Image"] = image_mod
        sys.modules["PIL.ImageDraw"] = draw_mod
        shims.append("PIL->stub")

    if not _can_import("ffmpeg"):
        sys.modules["ffmpeg"] = _make_ffmpeg_shim()
        shims.append("ffmpeg->stub")

    has_tiktoken = _can_import("tiktoken")
    has_uvloop = _can_import("uvloop")

    try:
        import aiperf

        aiperf_ver = getattr(aiperf, "__version__", "unknown")
    except Exception:
        aiperf_ver = "unavailable"

    _SHIM_STATE = CompatStatus(
        shims_active=tuple(shims),
        has_orjson=has_orjson,
        has_tiktoken=has_tiktoken,
        has_numpy=has_numpy,
        has_psutil=has_psutil,
        has_uvloop=has_uvloop,
        has_msgspec=has_msgspec,
        aiperf_version=aiperf_ver,
        platform=detect_platform(),
    )
    return _SHIM_STATE


class _TermuxWordBackend:
    """Deterministic subword-like reversible tokenizer backend for Termux fallback."""

    _TOKEN_RE = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._str_to_id: dict[str, int] = {"\n": 1, " ": 2}
        self._id_to_str: dict[int, str] = {1: "\n", 2: " "}
        self._next_id = 10

    @property
    def bos_token_id(self) -> int | None:
        return None

    @property
    def eos_token_id(self) -> int:
        return 0

    @property
    def vocab_size(self) -> int:
        return max(32768, self._next_id)

    @property
    def all_special_ids(self) -> list[int]:
        return [0]

    def get_vocab(self) -> dict[str, int]:
        return dict(self._str_to_id)

    def _intern(self, piece: str) -> int:
        with self._lock:
            tid = self._str_to_id.get(piece)
            if tid is None:
                tid = self._next_id
                self._next_id += 1
                self._str_to_id[piece] = tid
                self._id_to_str[tid] = piece
            return tid

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        ids: list[int] = []
        for piece in self._TOKEN_RE.findall(text):
            # Split long words into ~4-char subword chunks for realistic token ratios
            if len(piece) > 6 and piece.isalpha():
                for i in range(0, len(piece), 4):
                    ids.append(self._intern(piece[i : i + 4]))
            else:
                ids.append(self._intern(piece))
        return ids

    def decode(self, token_ids: list[int], **kwargs: Any) -> str:
        with self._lock:
            return "".join(self._id_to_str.get(int(tid), "") for tid in token_ids)

    def batch_decode(self, token_id_lists: list[list[int]], **kwargs: Any) -> list[str]:
        return [self.decode(seq) for seq in token_id_lists]

    def __call__(self, text: str | list[str], **kwargs: Any) -> dict[str, Any]:
        if isinstance(text, list):
            return {"input_ids": [self.encode(item) for item in text]}
        return {"input_ids": self.encode(text)}


class TermuxTokenizerAdapter:
    """Wrapper exposing AIPerf Tokenizer interface with an approximate local fallback."""

    is_approximate: bool = True

    def __init__(self) -> None:
        from aiperf.common.tokenizer import Tokenizer

        tok = Tokenizer()
        tok._tokenizer = _TermuxWordBackend()
        tok._resolved_name = "termux-approx"
        tok._call_args = {}
        tok._encode_args = {}
        tok._decode_args = {}
        self._inner = tok

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        return self._inner.encode(text, **kwargs)

    def decode(self, token_ids: list[int], **kwargs: Any) -> str:
        return self._inner.decode(token_ids, **kwargs)

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


def create_tokenizer() -> tuple[Any, bool]:
    """Return `(tokenizer, is_approximate)` preferring AIPerf's builtin tiktoken."""
    install_compat_shims()
    from aiperf.common.tokenizer import BUILTIN_TOKENIZER_NAME, Tokenizer

    if _can_import("tiktoken"):
        try:
            tok = Tokenizer.from_pretrained(BUILTIN_TOKENIZER_NAME)
            # Smoke test in case tiktoken cannot download BPE file offline
            tok.encode("ping")
            return tok, False
        except Exception:
            pass

    return TermuxTokenizerAdapter(), True
