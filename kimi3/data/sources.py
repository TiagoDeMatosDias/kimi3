"""Document sources.

The paper's corpus spans four text domains -- Web Text, Code, Mathematics,
Knowledge -- plus a large vision corpus (section 3.1).  What is reproducible here
is the *pipeline*: a document iterator, quality filtering, deduplication, and the
long-context synthesis of section 3.4.  Two concrete sources ship: a directory
reader for real text, and a synthetic generator so every gate in the test suite
runs offline and deterministically.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol

__all__ = [
    "Document",
    "Source",
    "TextDirectorySource",
    "JsonlSource",
    "SyntheticSource",
    "iter_documents",
    "dedupe",
    "quality_filter",
]


@dataclass
class Document:
    text: str
    domain: str = "web"
    meta: dict | None = None


class Source(Protocol):
    def __iter__(self) -> Iterator[Document]: ...


class TextDirectorySource:
    """Every file under a directory matching ``patterns`` becomes one document."""

    def __init__(self, root: str | Path, patterns: tuple[str, ...] = ("*.txt", "*.md")):
        self.root = Path(root)
        self.patterns = patterns

    def __iter__(self) -> Iterator[Document]:
        for pattern in self.patterns:
            for path in sorted(self.root.rglob(pattern)):
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if text.strip():
                    yield Document(text, domain=_domain_for(path), meta={"path": str(path)})


class JsonlSource:
    """One JSON object per line, with a ``text`` field."""

    def __init__(self, path: str | Path, text_key: str = "text", domain_key: str = "domain"):
        self.path = Path(path)
        self.text_key = text_key
        self.domain_key = domain_key

    def __iter__(self) -> Iterator[Document]:
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = obj.get(self.text_key)
                if text:
                    yield Document(text, obj.get(self.domain_key, "web"), obj)


class SyntheticSource:
    """Deterministic, offline corpus with learnable structure.

    The generated text has real regularities -- a small vocabulary, recurring
    templates, arithmetic that is actually consistent -- so loss genuinely falls
    when a model learns them, which is what makes the nano training gate
    meaningful rather than a smoke test.
    """

    NOUNS = ("state", "kernel", "expert", "router", "token", "gate", "decay", "chunk")
    VERBS = ("updates", "reads", "writes", "balances", "routes", "decays", "caches")
    ADJS = ("linear", "sparse", "latent", "hybrid", "bounded", "shared", "global")

    def __init__(self, n_docs: int = 512, seed: int = 0, min_len: int = 40, max_len: int = 400):
        self.n_docs = n_docs
        self.seed = seed
        self.min_len = min_len
        self.max_len = max_len

    def __iter__(self) -> Iterator[Document]:
        rng = random.Random(self.seed)
        for i in range(self.n_docs):
            kind = i % 4
            if kind == 0:
                yield Document(self._prose(rng), "web")
            elif kind == 1:
                yield Document(self._code(rng), "code")
            elif kind == 2:
                yield Document(self._math(rng), "math")
            else:
                yield Document(self._facts(rng), "knowledge")

    def _prose(self, rng: random.Random) -> str:
        n = rng.randint(6, 20)
        out = []
        for _ in range(n):
            out.append(
                f"the {rng.choice(self.ADJS)} {rng.choice(self.NOUNS)} "
                f"{rng.choice(self.VERBS)} the {rng.choice(self.NOUNS)}."
            )
        return " ".join(out)

    def _code(self, rng: random.Random) -> str:
        name = rng.choice(self.NOUNS)
        k = rng.randint(1, 9)
        return (
            f"def {name}_step(x):\n"
            f"    total = 0\n"
            f"    for i in range({k}):\n"
            f"        total = total + i * x\n"
            f"    return total\n"
        )

    def _math(self, rng: random.Random) -> str:
        lines = []
        for _ in range(rng.randint(3, 8)):
            a, b = rng.randint(1, 20), rng.randint(1, 20)
            lines.append(f"{a} + {b} = {a + b}")
            lines.append(f"{a} * {b} = {a * b}")
        return "\n".join(lines)

    def _facts(self, rng: random.Random) -> str:
        lines = []
        for _ in range(rng.randint(3, 8)):
            n = rng.choice(self.NOUNS)
            a = rng.choice(self.ADJS)
            lines.append(f"a {n} is {a}. because it is {a}, the {n} {rng.choice(self.VERBS)}.")
        return " ".join(lines)


_CODE_SUFFIX = {".py", ".js", ".ts", ".c", ".cc", ".go", ".rs", ".java"}


def _domain_for(path: Path) -> str:
    if path.suffix in _CODE_SUFFIX:
        return "code"
    if path.suffix in {".md", ".rst"}:
        return "knowledge"
    return "web"


# ---------------------------------------------------------------------------
# Filtering and deduplication (paper sections 3.1 and 3.4)
# ---------------------------------------------------------------------------


def quality_filter(doc: Document, *, min_chars: int = 32, max_symbol_ratio: float = 0.4) -> bool:
    """Heuristic quality gate.

    Long-context sources in particular carry a lot of low-quality content --
    binary blobs, truncated files, machine-generated logs -- which is why the
    paper runs a dedicated cleaning pipeline before upsampling long documents.
    """
    text = doc.text
    if len(text) < min_chars:
        return False
    symbols = sum(1 for c in text if not c.isalnum() and not c.isspace())
    if symbols / max(1, len(text)) > max_symbol_ratio:
        return False
    if not re.search(r"[A-Za-z0-9]", text):
        return False
    return True


def _shingles(text: str, width: int = 5) -> set[int]:
    words = text.split()
    return {
        hash(" ".join(words[i : i + width]))
        for i in range(0, max(1, len(words) - width + 1))
    }


def dedupe(
    docs: Iterator[Document], *, fuzzy: bool = True, threshold: float = 0.8
) -> Iterator[Document]:
    """Exact hashing plus optional shingle-Jaccard near-duplicate removal."""
    seen_exact: set[str] = set()
    seen_shingles: list[set[int]] = []
    for doc in docs:
        digest = hashlib.sha256(doc.text.encode()).hexdigest()
        if digest in seen_exact:
            continue
        seen_exact.add(digest)
        if fuzzy:
            sh = _shingles(doc.text)
            if any(
                len(sh & other) / max(1, len(sh | other)) >= threshold
                for other in seen_shingles
            ):
                continue
            seen_shingles.append(sh)
        yield doc


def iter_documents(
    sources: list[Source], *, filter_quality: bool = True, deduplicate: bool = True
) -> Iterator[Document]:
    def chain() -> Iterator[Document]:
        for source in sources:
            for doc in source:
                if filter_quality and not quality_filter(doc):
                    continue
                yield doc

    stream = chain()
    return dedupe(stream) if deduplicate else stream
