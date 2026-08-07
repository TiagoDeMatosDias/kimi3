"""Parallel and incremental preprocessing for raw text directories.

Reading, quality filtering, and tokenising large text files is independent per
file.  The command-line training path also keeps a compact per-file cache so a
later run only processes new or changed files.  Exact SHA-256 deduplication is
the fast default; fuzzy deduplication remains available through compact
shingle sketches rather than large Python ``set`` objects.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import os
import zlib
from array import array
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, Literal, Sequence

from kimi3.data.sources import Document, quality_filter
from kimi3.data.tokenizer import Tokenizer, build_tokenizer

__all__ = ["parallel_text_token_lists", "resolve_preprocess_workers"]


DedupeMode = Literal["none", "exact", "fuzzy"]
_VALID_DEDUPE_MODES = frozenset(("none", "exact", "fuzzy"))
_CACHE_VERSION = 2
_SKETCH_SIZE = 256
_SKETCH_WIDTH = 5
_SKETCH_ANCHORS = 16
_FUZZY_THRESHOLD = 0.8

_WORKER_TOKENIZER: Tokenizer | None = None
_WORKER_ARRAY_CODE = "I"
_WORKER_DEDUPE_MODE: DedupeMode = "exact"


@dataclass(frozen=True)
class _PreprocessedText:
    digest: str
    tokens: array
    sketch: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _CacheEntry:
    size: int
    mtime_ns: int
    status: str
    digest: str | None = None
    token_file: str | None = None
    array_code: str | None = None
    token_count: int = 0
    sketch: tuple[int, ...] | None = None


def resolve_preprocess_workers(workers: int | None) -> int:
    """Return a safe worker count for the command-line training entry points."""
    if workers is not None:
        if workers < 1:
            raise ValueError("--workers must be at least 1")
        return workers
    return min(4, os.cpu_count() or 1)


def _discover_text_files(text_dirs: Sequence[str | os.PathLike[str]]) -> list[Path]:
    """Match ``TextDirectorySource``'s source and path ordering exactly."""
    paths: list[Path] = []
    for raw_root in text_dirs:
        root = Path(raw_root)
        for pattern in ("*.txt", "*.md"):
            paths.extend(sorted(root.rglob(pattern)))
    return paths


def _file_state(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


def _path_key(path: Path) -> str:
    return str(path.resolve())


def _cache_namespace(
    cache_dir: str | os.PathLike[str], data_cfg, vocab_size: int, dedupe_mode: DedupeMode
) -> tuple[Path, str]:
    tokenizer_path = data_cfg.tokenizer_path
    tokenizer_stat = None
    if tokenizer_path is not None:
        tokenizer_path = str(Path(tokenizer_path).resolve())
        state = _file_state(Path(tokenizer_path))
        tokenizer_stat = list(state) if state is not None else None
    identity = {
        "version": _CACHE_VERSION,
        "tokenizer": data_cfg.tokenizer,
        "tokenizer_path": tokenizer_path,
        "tokenizer_stat": tokenizer_stat,
        "vocab_size": vocab_size,
        "dedupe_mode": dedupe_mode,
        "sketch_size": _SKETCH_SIZE,
        "sketch_width": _SKETCH_WIDTH,
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    key = hashlib.sha256(encoded).hexdigest()[:20]
    root = Path(cache_dir) / f"v{_CACHE_VERSION}-{dedupe_mode}-{key}"
    return root, key


class _PreprocessCache:
    """Small JSON manifest plus compact raw token files, written atomically."""

    def __init__(self, root: Path, cache_key: str):
        self.root = root
        self.tokens_dir = root / "tokens"
        self.manifest_path = root / "manifest.json"
        self.cache_key = cache_key
        self.entries: dict[str, _CacheEntry] = {}
        self._pending_writes = 0
        self.root.mkdir(parents=True, exist_ok=True)
        self.tokens_dir.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if (
            payload.get("format") != "kimi3/preprocess-cache-v2"
            or payload.get("cache_key") != self.cache_key
        ):
            return
        for key, raw in payload.get("entries", {}).items():
            try:
                self.entries[key] = _CacheEntry(
                    size=int(raw["size"]),
                    mtime_ns=int(raw["mtime_ns"]),
                    status=str(raw["status"]),
                    digest=raw.get("digest"),
                    token_file=raw.get("token_file"),
                    array_code=raw.get("array_code"),
                    token_count=int(raw.get("token_count", 0)),
                    sketch=(tuple(int(v) for v in raw["sketch"])
                            if raw.get("sketch") is not None else None),
                )
            except (KeyError, TypeError, ValueError):
                continue

    def _save(self) -> None:
        payload = {
            "format": "kimi3/preprocess-cache-v2",
            "cache_key": self.cache_key,
            "entries": {
                key: {
                    "size": entry.size,
                    "mtime_ns": entry.mtime_ns,
                    "status": entry.status,
                    "digest": entry.digest,
                    "token_file": entry.token_file,
                    "array_code": entry.array_code,
                    "token_count": entry.token_count,
                    "sketch": list(entry.sketch) if entry.sketch is not None else None,
                }
                for key, entry in self.entries.items()
            },
        }
        temporary = self.manifest_path.with_name("manifest.json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(temporary, self.manifest_path)
        self._pending_writes = 0

    def lookup(self, path: Path) -> _CacheEntry | None:
        state = _file_state(path)
        if state is None:
            return None
        key = _path_key(path)
        entry = self.entries.get(key)
        if entry is None or (entry.size, entry.mtime_ns) != state:
            return None
        if entry.status == "skip":
            return entry
        if entry.status != "ok" or not entry.token_file or not entry.array_code:
            return None
        token_path = self.root / entry.token_file
        try:
            itemsize = array(entry.array_code).itemsize
            if token_path.stat().st_size != entry.token_count * itemsize:
                return None
        except (OSError, TypeError, ValueError):
            return None
        return entry

    def load(self, entry: _CacheEntry) -> _PreprocessedText | None:
        if entry.status == "skip":
            return None
        if not entry.token_file or not entry.array_code or entry.digest is None:
            raise ValueError("invalid preprocessing cache entry")
        tokens = array(entry.array_code)
        with (self.root / entry.token_file).open("rb") as fh:
            tokens.frombytes(fh.read())
        if len(tokens) != entry.token_count:
            raise ValueError("preprocessing cache token length mismatch")
        return _PreprocessedText(entry.digest, tokens, entry.sketch)

    def store(self, path: Path, result: _PreprocessedText | None) -> None:
        state = _file_state(path)
        if state is None:
            return
        key = _path_key(path)
        size, mtime_ns = state
        if result is None:
            entry = _CacheEntry(size, mtime_ns, "skip")
        else:
            token_name = f"{hashlib.sha256(key.encode()).hexdigest()}.bin"
            token_path = self.tokens_dir / token_name
            temporary = token_path.with_name(f".{token_name}.{os.getpid()}.tmp")
            with temporary.open("wb") as fh:
                result.tokens.tofile(fh)
            os.replace(temporary, token_path)
            entry = _CacheEntry(
                size=size,
                mtime_ns=mtime_ns,
                status="ok",
                digest=result.digest,
                token_file=f"tokens/{token_name}",
                array_code=result.tokens.typecode,
                token_count=len(result.tokens),
                sketch=result.sketch,
            )
        self.entries[key] = entry
        self._pending_writes += 1
        if self._pending_writes >= 16:
            self._save()

    def flush(self) -> None:
        if self._pending_writes:
            self._save()


def _shingle_sketch(text: str, width: int = _SKETCH_WIDTH, size: int = _SKETCH_SIZE) -> tuple[int, ...]:
    """Return the ``size`` smallest stable shingle hashes.

    This bottom-k sketch estimates shingle overlap while using fixed memory.
    The old implementation retained a Python set containing every shingle for
    every document, which was the parent-process memory and CPU bottleneck.
    """
    words = text.split()
    selected: set[int] = set()
    heap: list[int] = []  # negative values; heap[0] is the largest selected hash
    for i in range(0, max(1, len(words) - width + 1)):
        value = zlib.crc32(" ".join(words[i : i + width]).encode("utf-8"))
        if value in selected:
            continue
        if len(heap) < size:
            heapq.heappush(heap, -value)
            selected.add(value)
        elif value < -heap[0]:
            old = -heapq.heapreplace(heap, -value)
            selected.remove(old)
            selected.add(value)
    return tuple(sorted(selected))


def _sketch_similarity(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    """Approximate Jaccard overlap for two sorted bottom-k sketches."""
    i = j = common = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            common += 1
            i += 1
            j += 1
        elif left[i] < right[j]:
            i += 1
        else:
            j += 1
    return common / max(1, min(len(left), len(right)))


class _Dedupe:
    def __init__(self, mode: DedupeMode, threshold: float = _FUZZY_THRESHOLD):
        self.mode = mode
        self.threshold = threshold
        self.seen_exact: set[str] = set()
        self.sketches: list[tuple[int, ...]] = []
        self.anchor_index: dict[int, set[int]] = {}

    def accept(self, result: _PreprocessedText | None) -> array | None:
        if result is None:
            return None
        if self.mode == "none":
            return result.tokens
        if result.digest in self.seen_exact:
            return None
        self.seen_exact.add(result.digest)
        if self.mode == "exact":
            return result.tokens

        sketch = result.sketch or ()
        candidates: set[int] = set()
        for anchor in sketch[:_SKETCH_ANCHORS]:
            candidates.update(self.anchor_index.get(anchor, ()))
        if any(
            _sketch_similarity(sketch, self.sketches[index]) >= self.threshold
            for index in candidates
        ):
            return None

        index = len(self.sketches)
        self.sketches.append(sketch)
        for anchor in sketch[:_SKETCH_ANCHORS]:
            self.anchor_index.setdefault(anchor, set()).add(index)
        return result.tokens


def _init_worker(
    tokenizer_name: str,
    tokenizer_path: str | None,
    vocab_size: int,
    dedupe_mode: DedupeMode,
) -> None:
    """Construct one tokenizer per worker (required for Windows spawn)."""
    global _WORKER_TOKENIZER, _WORKER_ARRAY_CODE, _WORKER_DEDUPE_MODE
    data_cfg = SimpleNamespace(tokenizer=tokenizer_name, tokenizer_path=tokenizer_path)
    _WORKER_TOKENIZER = build_tokenizer(data_cfg, vocab_size)
    _WORKER_ARRAY_CODE = "H" if vocab_size <= 0xFFFF else "I"
    _WORKER_DEDUPE_MODE = dedupe_mode


def _process_text_file(path_str: str) -> _PreprocessedText | None:
    """Read, filter, hash, and tokenise one file inside a worker process."""
    tokenizer = _WORKER_TOKENIZER
    if tokenizer is None:  # pragma: no cover - only possible after bad worker setup
        raise RuntimeError("preprocessing worker tokenizer was not initialised")

    try:
        text = Path(path_str).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if not quality_filter(Document(text)):
        return None

    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    sketch = _shingle_sketch(text) if _WORKER_DEDUPE_MODE == "fuzzy" else None
    tokens = tokenizer.encode(text, add_bos=True, add_eos=True)
    return _PreprocessedText(digest, array(_WORKER_ARRAY_CODE, tokens), sketch)


def _cache_plan(
    paths: list[Path], cache: _PreprocessCache | None
) -> tuple[list[_CacheEntry | None], list[tuple[int, Path]]]:
    records: list[_CacheEntry | None] = []
    misses: list[tuple[int, Path]] = []
    for index, path in enumerate(paths):
        hit = cache.lookup(path) if cache is not None else None
        records.append(hit)
        if hit is None:
            misses.append((index, path))
    return records, misses


def parallel_text_token_lists(
    text_dirs: Sequence[str | os.PathLike[str]],
    *,
    data_cfg,
    vocab_size: int,
    workers: int,
    cache_dir: str | os.PathLike[str] | None = None,
    dedupe_mode: DedupeMode = "fuzzy",
) -> Iterator[array]:
    """Yield deduplicated token arrays for all text files in ``text_dirs``.

    Results are consumed in source order.  Only a bounded number of cache
    misses is in flight, so a large corpus does not accumulate every worker's
    token output before packing starts.  Cache hits are loaded one at a time.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if dedupe_mode not in _VALID_DEDUPE_MODES:
        raise ValueError(f"unknown dedupe mode {dedupe_mode!r}")

    paths = _discover_text_files(text_dirs)
    if not paths:
        return

    cache = None
    if cache_dir is not None:
        root, key = _cache_namespace(cache_dir, data_cfg, vocab_size, dedupe_mode)
        cache = _PreprocessCache(root, key)
    records, misses = _cache_plan(paths, cache)
    miss_by_index = {index: ordinal for ordinal, (index, _) in enumerate(misses)}
    dedupe = _Dedupe(dedupe_mode)

    try:
        if workers == 1:
            _init_worker(
                data_cfg.tokenizer,
                data_cfg.tokenizer_path,
                vocab_size,
                dedupe_mode,
            )
            for index, path in enumerate(paths):
                record = records[index]
                if record is not None:
                    result = cache.load(record) if cache is not None else None
                else:
                    result = _process_text_file(str(path))
                    if cache is not None:
                        cache.store(path, result)
                tokens = dedupe.accept(result)
                if tokens is not None:
                    yield tokens
            return

        if not misses:
            for record in records:
                result = cache.load(record) if cache is not None else None
                tokens = dedupe.accept(result)
                if tokens is not None:
                    yield tokens
            return

        tokenizer_path = data_cfg.tokenizer_path
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(data_cfg.tokenizer, tokenizer_path, vocab_size, dedupe_mode),
        ) as pool:
            pending = {
                ordinal: pool.submit(_process_text_file, str(path))
                for ordinal, (_, path) in enumerate(misses[:workers])
            }
            next_to_submit = len(pending)

            for index, path in enumerate(paths):
                record = records[index]
                if record is not None:
                    result = cache.load(record) if cache is not None else None
                else:
                    ordinal = miss_by_index[index]
                    result = pending.pop(ordinal).result()
                    if cache is not None:
                        cache.store(path, result)
                    if next_to_submit < len(misses):
                        next_path = misses[next_to_submit][1]
                        pending[next_to_submit] = pool.submit(
                            _process_text_file, str(next_path)
                        )
                        next_to_submit += 1
                tokens = dedupe.accept(result)
                if tokens is not None:
                    yield tokens
    finally:
        if cache is not None:
            cache.flush()
